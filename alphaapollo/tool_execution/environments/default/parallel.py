"""Explicit multi-tool turns over trusted Core OwnedWork bindings.

Bindings borrow executor/session lifetimes. Remote bindings must supply real
settlement acknowledgements; returning from a client wait is not sufficient.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from alphacore.execution.cancellation import (
    OperationCancelled,
    OperationControl,
    OperationDeadlineExceeded,
)
from alphacore.execution.concurrency import (
    CleanupFailure,
    CloseReport,
    ConflictClaim,
    ResourceOwner,
    Settlement,
)

from alphaapollo.tool_execution.control import held_role_resource
from alphaapollo.tool_execution.environments.base import EnvironmentCleanupPending
from alphaapollo.tool_execution.environments.default._environment import DefaultEnvironment
from alphaapollo.tool_execution.environments.default.bridge import (
    ToolBridgeResult,
    _extract_text_output,
)
from alphaapollo.tool_execution.environments.default.projection import (
    _as_mapping,
    _extract_message,
    _extract_tool_calls,
    normalize,
)
from alphaapollo.tool_execution.environments.default.turn import (
    ToolTurnExecutionError,
    ToolTurnResult,
    turn_continuation,
)
from alphaapollo.tool_execution.tools.base import ToolError, ToolRequest
from alphaapollo.tool_execution.tools.gateway import ExecutionPolicy
from alphaapollo.tool_execution.tools.registry import ToolCatalog


# The turn scope must expire strictly after each tool's own bounded timeout so
# a binding's model-visible timeout result (exit 124) can arrive first. Core's
# scope deadline is the hard stop for settlement, not the tool timeout itself.
def _settlement_grace(timeout_s: float | None) -> float:
    if timeout_s is None:
        return 0.0
    return max(0.5, 0.1 * timeout_s)


class _UnstartedWork:
    """The bridge checked cancellation before entering the binding factory."""

    def __init__(self, operation_id: str, error: BaseException):
        self._operation_id = operation_id
        self._error = error

    async def result(self):
        raise self._error

    async def settlement(self):
        return Settlement(self._operation_id, "cancelled", "tool never started")

    def request_cancel(self, reason: str) -> None:
        return None


@dataclass(frozen=True)
class ToolInvocationBinding:
    resource: str
    start: Callable
    claims: tuple[ConflictClaim, ...] = ()
    concurrent_safe: bool = False
    session_key: str = field(default_factory=lambda: "tool-session-" + uuid.uuid4().hex)

    def __post_init__(self):
        if not callable(self.start) or type(self.concurrent_safe) is not bool:
            raise TypeError("binding requires a start factory and boolean concurrent_safe")
        if not isinstance(self.session_key, str) or not self.session_key.strip():
            raise ValueError("binding session_key must be nonempty")
        if not isinstance(self.claims, tuple) or not all(
            isinstance(c, ConflictClaim) for c in self.claims
        ):
            raise TypeError("binding claims must be trusted ConflictClaim values")
        if len({c.key for c in self.effective_claims}) != len(self.effective_claims):
            raise ValueError("duplicate binding conflict keys")

    @property
    def effective_claims(self):
        return self.claims + (() if self.concurrent_safe else (ConflictClaim(self.session_key),))


class _ValidatedWork:
    def __init__(self, work, request, retain):
        self.work, self.request, self.retain = work, request, retain

    async def result(self):
        result = await self.work.result()
        if not isinstance(result, ToolBridgeResult) or result.request != self.request:
            raise ToolTurnExecutionError("tool binding returned a mismatched request/result")
        if result.response is not None and (
            result.response.call_id != self.request.call_id
            or result.response.tool_id != self.request.tool_id
        ):
            raise ToolTurnExecutionError("tool binding returned a mismatched response identity")
        if result.error is not None and (
            result.error.call_id not in (None, self.request.call_id)
            or result.error.tool_id not in (None, self.request.tool_id)
        ):
            raise ToolTurnExecutionError("tool binding returned a mismatched error identity")
        self.retain(result)
        return result

    async def settlement(self):
        return await self.work.settlement()

    def request_cancel(self, reason):
        self.work.request_cancel(reason)


class ParallelToolBridge:
    """One trajectory's atomic budget ledger; borrow shared owner and bindings."""

    parallel_tool_turns = True

    def __init__(
        self,
        *,
        owner: ResourceOwner,
        bindings: Mapping[str, ToolInvocationBinding],
        catalog: ToolCatalog,
        allowed_tool_ids,
        max_tool_calls: int,
        policy=None,
        control=None,
        max_observation_bytes=65536,
    ):
        if not isinstance(owner, ResourceOwner) or not isinstance(catalog, ToolCatalog):
            raise TypeError("parallel tools require Core ResourceOwner and ToolCatalog")
        if type(max_tool_calls) is not int or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive")
        if type(max_observation_bytes) is not int or max_observation_bytes < 1024:
            raise ValueError("max_observation_bytes must be at least 1024")
        self.bindings = MappingProxyType(dict(bindings))
        for binding in self.bindings.values():
            if not isinstance(binding, ToolInvocationBinding):
                raise TypeError("tools require trusted ToolInvocationBinding values")
            owner.resource_limits(binding.resource)
        self.owner, self.catalog = owner, catalog
        self.allowed = frozenset(allowed_tool_ids)
        if not self.allowed.issubset(self.bindings):
            raise ValueError("every granted tool must have a binding")
        self.policy = ExecutionPolicy() if policy is None else policy
        self.limit, self.max_observation_bytes = max_tool_calls, max_observation_bytes
        self.control = OperationControl("tool-bridge-" + uuid.uuid4().hex)
        self._parents = []
        self._subscriptions = []
        self._evidence_lock = threading.Lock()
        self._retained_results = {}
        self.handles = []
        self.requested_calls = self.charged_calls = 0
        self.last_results = ()
        self._lock = threading.Lock()
        self._closing = False
        if control is not None:
            self.bind_execution_control(control)

    def bind_execution_control(self, control):
        """Attach trusted run/trajectory cancellation before the first turn."""
        if self.requested_calls or self.handles or self._closing:
            raise ToolTurnExecutionError("execution control must be bound before tool dispatch")
        if not any(parent is control for parent in self._parents):
            self._parents.append(control)
            self._subscriptions.append(
                control.add_callback(lambda: self.control.cancel("parent execution stopped"))
            )

    def retained_results(self):
        """Completed audit facts, including late results after a failed/cancelled turn."""
        with self._evidence_lock:
            return dict(self._retained_results)

    def _retain(self, operation_id, result):
        with self._evidence_lock:
            self._retained_results[operation_id] = result

    def tool_specs(self):
        return tuple(self.catalog.get(name) for name in sorted(self.allowed))

    def cleanup_report(self):
        pending = tuple(h.operation_id for h in self.handles if not h.settlement_done)
        errors = tuple(
            CleanupFailure(h.operation_id, error)
            for h in self.handles
            if h.settlement_done
            for error in h.settlement_blocking().cleanup_errors
        )
        return CloseReport(not pending and not errors, pending, errors)

    def _stop_admission(self):
        self._closing = True
        self.control.cancel("parallel tool bridge closed")
        # dispatch may be registering its final handle as cancellation arrives.
        with self._lock:
            return tuple(handle for handle in self.handles if not handle.settlement_done)

    def close(self):
        self._stop_admission()
        report = self.cleanup_report()
        if not report.unresolved_operation_ids:
            for unsubscribe in self._subscriptions:
                unsubscribe()
            self._subscriptions.clear()
            self.control.close()
        if not report.closed:
            error = ToolTurnExecutionError("tool work remains unacknowledged")
            error.cleanup_report = report
            raise error

    def dispatch(self, action, context):
        if not self._lock.acquire(blocking=False):
            raise ToolTurnExecutionError("tool turn/session is not reentrant")
        scope = None
        try:
            if self._closing or not self.cleanup_report().closed:
                raise ToolTurnExecutionError("tool bridge is closing or has unresolved work")
            self.control.check()
            for parent in self._parents:
                parent.check()
            raw = _as_mapping(action) if not isinstance(action, str) else None
            message = _extract_message(raw) if raw is not None else None
            calls = _extract_tool_calls(message) if isinstance(message, Mapping) else []
            count = len(calls) if isinstance(calls, list) and calls else 1
            single = normalize(action) if not calls else None
            if not calls and single is None:
                return ToolBridgeResult(model_output=_extract_text_output(action))
            self.requested_calls += count
            charged = count if self.requested_calls <= self.limit else 0
            self.charged_calls += charged
            if not calls:
                raise ToolTurnExecutionError("parallel mode requires structured tool calls")
            if isinstance(message, ToolError) or isinstance(calls, ToolError):
                raise ToolTurnExecutionError("malformed tool turn")
            if calls:
                ids = [c.get("id") for c in calls]
                if any(not isinstance(i, str) or not i.strip() for i in ids) or len(
                    set(ids)
                ) != len(ids):
                    raise ToolTurnExecutionError("tool call IDs must be present and unique")
                if (
                    isinstance(message.get("content"), str)
                    and normalize(message["content"]) is not None
                ):
                    raise ToolTurnExecutionError("structured calls and python_code cannot be mixed")
                requests = [normalize({"tool_calls": [call]}) for call in calls]
            else:
                requests = [single]
            errors = []
            for request in requests:
                if isinstance(request, ToolError):
                    errors.append(request)
                elif isinstance(request, ToolRequest):
                    spec = self.catalog.resolve(request)
                    denied = (
                        spec
                        if isinstance(spec, ToolError)
                        else self.policy.authorize(request, context, spec)
                    )
                    if request.tool_id not in self.allowed or not getattr(
                        spec, "model_visible", False
                    ):
                        denied = ToolError(
                            "policy",
                            "tool_not_granted",
                            "tool is not granted",
                            request.call_id,
                            request.tool_id,
                        )
                    errors.append(denied)
                else:
                    raise ToolTurnExecutionError("invalid normalized tool turn")
            if not charged:
                errors = [
                    ToolError(
                        "policy",
                        "tool_budget_exhausted",
                        "tool budget exhausted",
                        call_id=call["id"],
                        tool_id=request.tool_id,
                    )
                    for call, request in zip(calls, requests, strict=True)
                ]
            minimum = (
                [{"call_id": c.get("id"), "error": "turn rejected"} for c in calls]
                if calls
                else [{}]
            )
            if len(json.dumps(minimum).encode()) > self.max_observation_bytes:
                raise ToolTurnExecutionError("tool response identities exceed observation budget")
            if any(e is not None for e in errors):
                results = tuple(
                    ToolBridgeResult(
                        request=r if isinstance(r, ToolRequest) else None,
                        error=e
                        or ToolError("policy", "turn_rejected", "another call failed preflight"),
                    )
                    for r, e in zip(requests, errors, strict=True)
                )
            else:
                # Check every binding before admitting any sibling. The parent
                # role cannot release its permit until this turn has finished.
                held = held_role_resource.get()
                if (
                    held is not None
                    and held[0] is self.owner
                    and any(
                        self.bindings[request.tool_id].resource == held[1] for request in requests
                    )
                ):
                    raise ToolTurnExecutionError(
                        "tool and enclosing role must use distinct resources"
                    )
                now = time.monotonic()
                grace = _settlement_grace(context.timeout_s)
                deadline = (
                    None
                    if context.timeout_s is None
                    else now + context.timeout_s + grace
                )
                deadlines = [deadline] + [getattr(p, "deadline", None) for p in self._parents]
                deadline = min((d for d in deadlines if d is not None), default=None)
                scope = self.control.child("tool-turn-" + uuid.uuid4().hex, deadline=deadline)
                handles = []
                for index, request in enumerate(requests):
                    scope.check()
                    binding = self.bindings[request.tool_id]
                    operation_id = f"{scope.scope_id}:{index}"

                    def start(child, binding=binding, request=request, operation_id=operation_id):
                        bounded_timeout = context.timeout_s
                        if bounded_timeout is not None and child.deadline is not None:
                            # Keep the turn's settlement grace ahead of Core's hard deadline so
                            # a serialized sibling's own exit-124 timeout can still arrive first.
                            bounded_timeout = min(
                                bounded_timeout, max(0.0, child.deadline - time.monotonic() - grace)
                            )
                        if child.cancelled:
                            return _UnstartedWork(operation_id, OperationCancelled(child.reason))
                        if child.deadline is not None and time.monotonic() >= child.deadline:
                            return _UnstartedWork(
                                operation_id,
                                OperationDeadlineExceeded(f"Deadline expired for {child.scope_id}"),
                            )
                        bounded = replace(context, timeout_s=bounded_timeout)
                        work = binding.start(request, bounded, child, operation_id)
                        return _ValidatedWork(
                            work,
                            request,
                            lambda result: self._retain(operation_id, result),
                        )

                    handle = self.owner.submit(
                        operation_id=operation_id,
                        resource=binding.resource,
                        control=scope,
                        conflicts=binding.effective_claims,
                        factory=start,
                    )
                    handles.append(handle)
                    self.handles.append(handle)
                results = asyncio.run(self._collect(handles, scope))
            turn = ToolTurnResult(
                invocations=results,
                requested_calls=count,
                charged_calls=charged,
                observation_limit=self.max_observation_bytes,
                stream_limit=max(16, min(1024, self.max_observation_bytes // (8 * count))),
            )
            self.last_results = results
            payload = turn.observation_payload(
                max_stream_bytes=max(16, min(1024, self.max_observation_bytes // (8 * count)))
            )
            if len(json.dumps(payload).encode()) > self.max_observation_bytes:
                raise ToolTurnExecutionError("tool results exceed aggregate observation budget")
            return turn
        except BaseException as error:
            if scope is not None:
                scope.cancel("tool turn failed")
            if isinstance(error, ToolTurnExecutionError):
                error.cleanup_report = self.cleanup_report()
                error.completed_results = self.retained_results()
                raise
            wrapped = ToolTurnExecutionError("tool turn infrastructure failure")
            wrapped.cleanup_report = self.cleanup_report()
            wrapped.completed_results = self.retained_results()
            raise wrapped from error
        finally:
            if scope is not None:
                scope.close()
            self._lock.release()

    async def _collect(self, handles, scope):
        first = []

        async def one(handle):
            try:
                result = await handle.result()
                proof = await handle.settlement()
                if proof.cleanup_errors:
                    raise ToolTurnExecutionError("tool invocation cleanup failed")
                return result
            except BaseException as error:
                if not first:
                    first.append(error)
                    scope.cancel("tool turn failed")
                return None

        loop = asyncio.get_running_loop()
        stopped = loop.create_future()

        def notify():
            if not stopped.done():
                stopped.set_result(None)

        unsubscribe = scope.add_callback(lambda: loop.call_soon_threadsafe(notify))
        timer = (
            None
            if scope.deadline is None
            else loop.call_later(max(0, scope.deadline - time.monotonic()), notify)
        )
        outcomes = asyncio.gather(*(one(h) for h in handles))
        try:
            await asyncio.wait((outcomes, stopped), return_when=asyncio.FIRST_COMPLETED)
            if first:
                raise first[0]
            scope.check()
            if stopped.done() and not outcomes.done():
                raise ToolTurnExecutionError("tool turn stopped before settlement")
            return tuple(await outcomes)
        finally:
            unsubscribe()
            if timer is not None:
                timer.cancel()
            if not outcomes.done():
                outcomes.cancel()  # Waiters only; Core retains the actual work.
            try:
                await outcomes
            except BaseException:
                pass


class ParallelToolEnvironment(DefaultEnvironment):
    """Native projector for explicit parallel-safe bindings; fresh per trajectory."""

    def __init__(self, *, tool_bridge: ParallelToolBridge, **options):
        if not isinstance(tool_bridge, ParallelToolBridge):
            raise TypeError("ParallelToolEnvironment requires ParallelToolBridge")
        super().__init__(tool_bridge=tool_bridge, **options)

    def bind_execution_control(self, control):
        self._tool_bridge.bind_execution_control(control)

    def close(self):
        pending = self._tool_bridge._stop_admission()
        if pending:
            raise EnvironmentCleanupPending(pending)
        super().close()

    def project_response(self, response):
        return {
            "role": "assistant",
            "content": response.content,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in response.tool_calls
            ],
        }

    def continuation_messages(self, response, transition):
        if transition.done:
            return ()
        return turn_continuation(self.project_response(response), transition)
