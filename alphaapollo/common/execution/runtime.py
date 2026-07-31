"""Single-call runtime for isolated Bash and v2-compatible Python execution."""

from __future__ import annotations

import logging
import time
from copy import deepcopy
from dataclasses import dataclass, field

from alphaapollo.common.execution.artifact_store import ArtifactStore
from alphaapollo.common.execution.protocols import ExecutionContext, ToolError, ToolRequest
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.profiles import PODMAN_DEFAULT
from alphaapollo.common.execution.sandbox.protocols import CancellationToken, OutputSink
from alphaapollo.common.execution.tools.bash import BashTool
from alphaapollo.common.execution.tools.catalog import ToolCatalog
from alphaapollo.common.execution.tools.policy import ExecutionPolicy
from alphaapollo.common.execution.tools.python import PythonTool
from alphaapollo.schema.models import ToolCallRecord

ToolInvocationResult = ToolCallRecord | ToolError

_M2_SANDBOX_KIND = "podman"
_WORKSPACE_ROOT = "/workspace"

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ExecutionRuntime:
    """Run one preflighted Bash or internal Python request in rootless Podman.

    M2.5 adds the v2 ``<python_code>`` compatibility adapter while keeping M2's
    per-call sandbox lifecycle. Other catalogued tools remain unavailable until
    their adapters land. Catalog and policy checks are repeated here so direct
    callers cannot bypass the M1 safety boundary.
    """

    sandbox_manager: SandboxManager = field(default_factory=SandboxManager)
    catalog: ToolCatalog = field(default_factory=ToolCatalog)
    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    bash_tool: BashTool = field(default_factory=BashTool)
    python_tool: PythonTool = field(default_factory=PythonTool)
    artifact_store: ArtifactStore | None = None
    sandbox_kind: str = _M2_SANDBOX_KIND

    def __post_init__(self) -> None:
        if self.sandbox_kind != _M2_SANDBOX_KIND:
            raise ValueError("execution runtime only permits the isolated podman backend")

    def invoke(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolInvocationResult:
        """Execute one request or return a typed error before an attempt starts."""
        if not isinstance(request, ToolRequest):
            raise TypeError("ExecutionRuntime.invoke expects ToolRequest")
        if not isinstance(context, ExecutionContext):
            raise TypeError("ExecutionRuntime.invoke expects ExecutionContext")

        spec = self.catalog.resolve(request)
        if isinstance(spec, ToolError):
            return spec
        denial = self.policy.authorize(request, context, spec)
        if denial is not None:
            return denial
        if request.tool_id == self.bash_tool.tool_id:
            tool = self.bash_tool
            command = request.arguments["command"]
            if not command.strip():
                return _runtime_error(
                    request,
                    stage="catalog",
                    code="invalid_arguments",
                    message="bash command must be a non-empty string",
                )
        elif request.tool_id == self.python_tool.tool_id:
            tool = self.python_tool
            code = request.arguments["code"]
            if not code.strip():
                return _runtime_error(
                    request,
                    stage="catalog",
                    code="invalid_arguments",
                    message="python code must be a non-empty string",
                )
        else:
            return _runtime_error(
                request,
                stage="catalog",
                code="tool_not_implemented",
                message=f"tool {request.tool_id!r} has no execution adapter",
            )

        requested_timeout = (
            request.arguments.get("timeout") if request.tool_id == self.bash_tool.tool_id else None
        )
        try:
            effective_timeout = context.effective_timeout_s(requested_timeout)
        except ValueError:
            return _runtime_error(
                request,
                stage="policy",
                code="invalid_timeout",
                message="tool timeout must be a finite positive number",
            )

        applied_timeout = (
            effective_timeout if effective_timeout is not None else PODMAN_DEFAULT.timeout_seconds
        )
        profile = PODMAN_DEFAULT.with_overrides(timeout_seconds=applied_timeout)
        try:
            backend = self.sandbox_manager.acquire(
                self.sandbox_kind,
                profile=profile,
                network=False,
                tool_id=request.tool_id,
            )
        except Exception as exc:  # noqa: BLE001 - return a typed pre-execution error
            logger.warning("sandbox acquisition failed with %s", type(exc).__name__)
            return _runtime_error(
                request,
                stage="acquire",
                code="sandbox_unavailable",
                message="unable to acquire isolated sandbox",
            )

        started_at = time.perf_counter()
        cleanup_error: Exception | None = None
        try:
            record = tool.execute(
                backend,
                request,
                artifact_store=self.artifact_store,
                on_output=on_output,
                cancellation=cancellation,
            )
        except Exception as exc:  # noqa: BLE001 - an attempted call remains a record
            logger.warning("sandbox execution failed with %s", type(exc).__name__)
            record = ToolCallRecord(
                tool_id=request.tool_id,
                exit_code=-1,
                stderr="sandbox execution failed",
            )
        finally:
            try:
                backend.release()
            except Exception as exc:  # noqa: BLE001 - preserve an attempted-call record
                logger.warning("sandbox release failed with %s", type(exc).__name__)
                cleanup_error = exc

        elapsed = time.perf_counter() - started_at
        result = _canonical_record(record, request, context, applied_timeout, elapsed)
        if cleanup_error is not None:
            result = _with_cleanup_failure(result)
        return result


def _canonical_record(
    record: ToolCallRecord,
    request: ToolRequest,
    context: ExecutionContext,
    effective_timeout: float | None,
    elapsed: float,
) -> ToolCallRecord:
    sandbox = dict(record.sandbox or {})
    sandbox.update(
        {
            "kind": _M2_SANDBOX_KIND,
            "workspace_root": _WORKSPACE_ROOT,
            "network": False,
            "effective_timeout_s": effective_timeout,
            "session_id": context.session_id,
            "branch_id": context.branch_id,
            "actor": context.actor,
            "mode": context.mode,
        }
    )
    if context.workspace_snapshot_ref is not None:
        sandbox["workspace_snapshot_ref"] = context.workspace_snapshot_ref
    cost = record.cost.model_copy(
        update={
            "tool_calls": max(1, record.cost.tool_calls),
            "sandbox_time_s": record.cost.sandbox_time_s + elapsed,
            "wall_clock_s": record.cost.wall_clock_s + elapsed,
        }
    )
    return ToolCallRecord(
        tool_id=request.tool_id,
        args=deepcopy(request.arguments),
        sandbox=sandbox,
        stdout=record.stdout,
        stderr=record.stderr,
        exit_code=record.exit_code,
        fs_diff=deepcopy(record.fs_diff),
        artifacts=list(record.artifacts),
        cost=cost,
    )


def _with_cleanup_failure(record: ToolCallRecord) -> ToolCallRecord:
    message = "sandbox cleanup failed"
    stderr = f"{record.stderr}\n{message}" if record.stderr else message
    return record.model_copy(
        update={
            "stderr": stderr,
            "exit_code": record.exit_code if record.exit_code != 0 else -1,
        }
    )


def _runtime_error(
    request: ToolRequest,
    *,
    stage: str,
    code: str,
    message: str,
) -> ToolError:
    return ToolError(
        stage=stage,
        code=code,
        message=message,
        call_id=request.call_id,
        tool_id=request.tool_id,
    )


__all__ = ["ExecutionRuntime", "ToolInvocationResult"]
