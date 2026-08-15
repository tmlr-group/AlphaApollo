# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Per-call and episode-scoped execution sessions.

The module is ordered by lifecycle: backend borrowing, execution runtime,
runtime-bound sessions, the Environment-facing gateway, and the legacy
``SandboxSession`` compatibility surface.
"""

from __future__ import annotations

import logging
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.execution.backends.base import (
    PODMAN_DEFAULT,
    CancellationToken,
    OutputSink,
    SandboxBackend,
    SandboxProfile,
    StreamingSandboxBackend,
)
from alphaapollo.common.execution.backends.manager import SandboxManager
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolError,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.builtins.files import (
    EditTool,
    FindTool,
    GrepTool,
    LsTool,
    ReadTool,
    WriteTool,
)
from alphaapollo.common.execution.tools.builtins.shell import BashTool, PythonTool
from alphaapollo.common.execution.tools.gateway import ExecutionPolicy
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.common.execution.tools.schemas import ToolCallRecord
from alphaapollo.common.execution.workspace import ArtifactStore

ToolInvocationResult = ToolCallRecord | ToolError

_ISOLATED_SANDBOX_KIND = "podman"
_WORKSPACE_ROOT = "/workspace"

logger = logging.getLogger(__name__)


# Backend borrowing ----------------------------------------------------------
class _SandboxAcquirer(Protocol):
    def acquire(
        self,
        kind: str,
        *,
        network: bool | None = None,
        **kwargs: Any,
    ) -> SandboxBackend: ...


class _ToolAdapter(Protocol):
    tool_id: str

    def validate_request(self, request: ToolRequest) -> str | None: ...

    def requested_timeout_s(self, request: ToolRequest) -> float | None: ...

    def execute(
        self,
        backend: SandboxBackend,
        request: ToolRequest,
        *,
        artifact_store: ArtifactStore | None = None,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolCallRecord: ...


class _BorrowedSandboxBackend:
    """Forward backend operations while leaving final release to the session."""

    def __init__(
        self,
        backend: SandboxBackend,
        *,
        timeout_seconds: float | None,
    ) -> None:
        self._backend = backend
        self._timeout_seconds = timeout_seconds

    def exec(self, cmd: str) -> ToolCallRecord:
        exec_with_timeout = getattr(self._backend, "exec_with_timeout", None)
        if callable(exec_with_timeout):
            return exec_with_timeout(cmd, timeout_seconds=self._timeout_seconds)
        return self._backend.exec(cmd)

    def copy_out(self, container_path: str, host_dest: str) -> None:
        self._backend.copy_out(container_path, host_dest)

    def release(self) -> None:
        """Return a per-call borrow; the session owns the real backend lifecycle."""


class _BorrowedStreamingSandboxBackend(_BorrowedSandboxBackend):
    def __init__(
        self,
        backend: StreamingSandboxBackend,
        *,
        timeout_seconds: float | None,
    ) -> None:
        self._streaming_backend = backend
        super().__init__(backend, timeout_seconds=timeout_seconds)  # type: ignore[arg-type]

    def exec_stream(
        self,
        cmd: str,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> ToolCallRecord:
        exec_stream_with_timeout = getattr(
            self._streaming_backend,
            "exec_stream_with_timeout",
            None,
        )
        if callable(exec_stream_with_timeout):
            return exec_stream_with_timeout(
                cmd,
                timeout_seconds=self._timeout_seconds,
                on_output=on_output,
                cancellation=cancellation,
                artifact_store=artifact_store,
            )
        return self._streaming_backend.exec_stream(
            cmd,
            on_output=on_output,
            cancellation=cancellation,
            artifact_store=artifact_store,
        )


class _SessionSandboxManager:
    """Lazily acquire one backend and lend it to every call in a session."""

    def __init__(
        self,
        delegate: _SandboxAcquirer,
        *,
        timeout_seconds: float | None,
    ) -> None:
        self._delegate = delegate
        self._timeout_seconds = timeout_seconds
        self._backend: SandboxBackend | None = None
        self._configuration: tuple[str, dict[str, Any]] | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def acquire(
        self,
        kind: str,
        *,
        network: bool | None = None,
        **kwargs: Any,
    ) -> SandboxBackend:
        if self._closed:
            raise RuntimeError("execution session is closed")

        requested_profile = kwargs.get("profile")
        execution_timeout = (
            requested_profile.timeout_seconds
            if isinstance(requested_profile, SandboxProfile)
            else None
        )
        stable_kwargs = dict(kwargs)
        if isinstance(requested_profile, SandboxProfile):
            stable_kwargs["profile"] = requested_profile.with_overrides(
                timeout_seconds=self._timeout_seconds
            )

        # ``tool_id`` and the per-call execution timeout do not alter the sandbox.
        # Runtime canonicalization restores the request tool id, while the borrowed
        # backend applies the effective timeout to only the current command.
        configuration = (
            kind,
            {
                "network": network,
                **{key: value for key, value in stable_kwargs.items() if key != "tool_id"},
            },
        )
        if self._backend is None:
            self._backend = self._delegate.acquire(
                kind,
                network=network,
                **stable_kwargs,
            )
            self._configuration = configuration
        elif configuration != self._configuration:
            raise RuntimeError("sandbox configuration changed within execution session")

        if isinstance(self._backend, StreamingSandboxBackend):
            return _BorrowedStreamingSandboxBackend(
                self._backend,
                timeout_seconds=execution_timeout,
            )
        return _BorrowedSandboxBackend(
            self._backend,
            timeout_seconds=execution_timeout,
        )

    def close(self) -> None:
        """Release the owned backend once; failed cleanup remains retryable."""
        if self._closed:
            return
        if self._backend is not None:
            self._backend.release()
        self._closed = True


# Execution runtime ----------------------------------------------------------
@dataclass(slots=True)
class ExecutionRuntime:
    """Run preflighted coding-agent tool requests in rootless Podman.

    The v2 ``<python_code>`` compatibility adapter and the public workspace
    tools share one execution seam. Per-call isolation is the default;
    ``open_session`` explicitly reuses one backend across an Environment episode.
    Catalog and policy checks are repeated here so direct callers cannot bypass
    the execution safety boundary.
    """

    sandbox_manager: _SandboxAcquirer = field(default_factory=SandboxManager)
    catalog: ToolCatalog = field(default_factory=ToolCatalog)
    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    bash_tool: BashTool = field(default_factory=BashTool)
    python_tool: PythonTool = field(default_factory=PythonTool)
    read_tool: ReadTool = field(default_factory=ReadTool)
    write_tool: WriteTool = field(default_factory=WriteTool)
    edit_tool: EditTool = field(default_factory=EditTool)
    grep_tool: GrepTool = field(default_factory=GrepTool)
    find_tool: FindTool = field(default_factory=FindTool)
    ls_tool: LsTool = field(default_factory=LsTool)
    artifact_store: ArtifactStore | None = None
    sandbox_kind: str = _ISOLATED_SANDBOX_KIND
    _tools_by_id: dict[str, _ToolAdapter] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sandbox_kind != _ISOLATED_SANDBOX_KIND:
            raise ValueError("execution runtime only permits the isolated podman backend")
        adapters: tuple[_ToolAdapter, ...] = (
            self.read_tool,
            self.bash_tool,
            self.edit_tool,
            self.write_tool,
            self.grep_tool,
            self.find_tool,
            self.ls_tool,
            self.python_tool,
        )
        by_id = {tool.tool_id: tool for tool in adapters}
        if len(by_id) != len(adapters):
            raise ValueError("execution runtime tool adapters must have unique ids")
        self._tools_by_id = by_id

    def open_session(self, context: ExecutionContext) -> ExecutionRuntimeSession:
        """Create a lazy, workspace-persistent execution session for one actor."""
        return ExecutionRuntimeSession(self, context)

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
        tool = self._tools_by_id.get(request.tool_id)
        if tool is None:
            return _runtime_error(
                request,
                stage="catalog",
                code="tool_not_implemented",
                message=f"tool {request.tool_id!r} has no execution adapter",
            )
        problem = tool.validate_request(request)
        if problem is not None:
            return _runtime_error(
                request,
                stage="catalog",
                code="invalid_arguments",
                message=problem,
            )

        requested_timeout = tool.requested_timeout_s(request)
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


# Runtime-bound sessions -----------------------------------------------------
class ExecutionRuntimeSession:
    """Reuse one isolated backend for calls from one immutable execution context."""

    def __init__(self, runtime: ExecutionRuntime, context: ExecutionContext) -> None:
        if not isinstance(runtime, ExecutionRuntime):
            raise TypeError("ExecutionRuntimeSession expects ExecutionRuntime")
        if not isinstance(context, ExecutionContext):
            raise TypeError("ExecutionRuntimeSession expects ExecutionContext")
        self.context = context
        self._sandbox_manager = _SessionSandboxManager(
            runtime.sandbox_manager,
            timeout_seconds=(
                context.timeout_s
                if context.timeout_s is not None
                else PODMAN_DEFAULT.timeout_seconds
            ),
        )
        self._runtime = ExecutionRuntime(
            sandbox_manager=self._sandbox_manager,
            catalog=runtime.catalog,
            policy=runtime.policy,
            bash_tool=runtime.bash_tool,
            python_tool=runtime.python_tool,
            read_tool=runtime.read_tool,
            write_tool=runtime.write_tool,
            edit_tool=runtime.edit_tool,
            grep_tool=runtime.grep_tool,
            find_tool=runtime.find_tool,
            ls_tool=runtime.ls_tool,
            artifact_store=runtime.artifact_store,
            sandbox_kind=runtime.sandbox_kind,
        )

    @property
    def closed(self) -> bool:
        return self._sandbox_manager.closed

    def invoke(
        self,
        request: ToolRequest,
        context: ExecutionContext | None = None,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolInvocationResult:
        if self.closed:
            raise RuntimeError("execution session is closed")
        if not isinstance(request, ToolRequest):
            raise TypeError("ExecutionRuntimeSession.invoke expects ToolRequest")
        active_context = self.context if context is None else context
        if not isinstance(active_context, ExecutionContext):
            raise TypeError("ExecutionRuntimeSession.invoke expects ExecutionContext")
        if active_context != self.context:
            return _runtime_error(
                request,
                stage="policy",
                code="session_context_mismatch",
                message="tool call context does not match the execution session",
            )
        return self._runtime.invoke(
            request,
            active_context,
            on_output=on_output,
            cancellation=cancellation,
        )

    def close(self) -> None:
        self._sandbox_manager.close()

    def __enter__(self) -> ExecutionRuntimeSession:
        if self.closed:
            raise RuntimeError("execution session is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@runtime_checkable
class _RuntimeSession(Protocol):
    @property
    def context(self) -> ExecutionContext: ...

    @property
    def closed(self) -> bool: ...

    def invoke(
        self,
        request: ToolRequest,
        context: ExecutionContext | None = None,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolInvocationResult: ...

    def close(self) -> None: ...


# Environment-facing gateway -------------------------------------------------
@dataclass(frozen=True, slots=True)
class ToolGatewayResult:
    """Return the model-facing outcome alongside optional audit evidence."""

    outcome: ToolResponse | ToolError
    record: ToolCallRecord | None


@dataclass(slots=True)
class ToolGateway:
    """Invoke the shared runtime and preserve both response and audit views."""

    runtime: ExecutionRuntime = field(default_factory=ExecutionRuntime)

    def open_session(self, context: ExecutionContext) -> ToolGatewaySession:
        """Bind one actor context to a persistent isolated workspace."""
        return ToolGatewaySession(self.runtime.open_session(context))

    def invoke(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolGatewayResult:
        result = self.runtime.invoke(
            request,
            context,
            on_output=on_output,
            cancellation=cancellation,
        )
        return _gateway_result(request, result)


class ToolGatewaySession:
    """Environment-facing gateway bound to one persistent execution session."""

    def __init__(self, runtime_session: _RuntimeSession) -> None:
        if not isinstance(runtime_session, _RuntimeSession):
            raise TypeError("ToolGatewaySession expects a runtime session")
        self._runtime_session = runtime_session

    @property
    def context(self) -> ExecutionContext:
        return self._runtime_session.context

    @property
    def closed(self) -> bool:
        return self._runtime_session.closed

    def invoke(
        self,
        request: ToolRequest,
        context: ExecutionContext | None = None,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolGatewayResult:
        result = self._runtime_session.invoke(
            request,
            context,
            on_output=on_output,
            cancellation=cancellation,
        )
        return _gateway_result(request, result)

    def close(self) -> None:
        self._runtime_session.close()

    def __enter__(self) -> ToolGatewaySession:
        if self.closed:
            raise RuntimeError("tool gateway session is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _gateway_result(
    request: ToolRequest,
    result: ToolInvocationResult,
) -> ToolGatewayResult:
    if isinstance(result, ToolError):
        return ToolGatewayResult(outcome=result, record=None)

    response = ToolResponse(
        call_id=request.call_id,
        tool_id=request.tool_id,
        stdout=result.stdout,
        stderr=result.stderr,
        exit_code=result.exit_code,
        artifacts=tuple(result.artifacts),
    )
    return ToolGatewayResult(outcome=response, record=result)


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
            "kind": _ISOLATED_SANDBOX_KIND,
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


# Legacy sandbox-session compatibility --------------------------------------
class SandboxSessionError(Exception):
    """Raised on an invalid session operation (fail-loud, e.g. use after close)."""


class SandboxSession:
    """A stateful session over a sandbox backend (+ optional snapshotter).

    ``backend`` must satisfy the Backend contract (``exec(cmd) -> ToolCallRecord``,
    ``release() -> None``). ``snapshotter`` (optional) must expose
    ``snapshot(workspace) -> str`` and ``restore(workspace, ref) -> None`` (the
    ``WorkspaceSnapshotter`` shape); ``workspace`` is the host path this session's
    filesystem maps to for snapshot/restore.
    """

    def __init__(
        self,
        backend: Any,
        *,
        snapshotter: Any | None = None,
        workspace: str | None = None,
    ) -> None:
        if backend is None:
            raise SandboxSessionError("SandboxSession requires a backend")
        self._backend = backend
        self._snapshotter = snapshotter
        self._workspace = workspace
        self._closed = False
        self._command_count = 0

    # ------------------------------------------------------------------
    # command execution
    # ------------------------------------------------------------------
    def run(self, cmd: str) -> ToolCallRecord:
        """Run ``cmd`` in the session's container; state persists across calls."""
        self._ensure_open()
        self._command_count += 1
        return self._backend.exec(cmd)

    @property
    def command_count(self) -> int:
        """Number of commands run in this session (state-continuity observability)."""
        return self._command_count

    @property
    def closed(self) -> bool:
        """True once ``close`` has been called."""
        return self._closed

    # ------------------------------------------------------------------
    # snapshot / restore
    # ------------------------------------------------------------------
    def snapshot(self) -> str:
        """Snapshot the session workspace → a ref. Requires a snapshotter + workspace."""
        self._ensure_open()
        self._require_snapshotter()
        return self._snapshotter.snapshot(self._workspace)

    def restore(self, ref: str) -> None:
        """Restore the session workspace to ``ref``. Requires a snapshotter + workspace."""
        self._ensure_open()
        self._require_snapshotter()
        self._snapshotter.restore(self._workspace, ref)

    # ------------------------------------------------------------------
    # fork (placeholder — real container-state clone wired later)
    # ------------------------------------------------------------------
    def fork(self, *args: Any, **kwargs: Any) -> SandboxSession:
        """PLACEHOLDER: clone this session's container state into a child session.

        A byte-for-byte container clone is a real Podman capability (checkpoint /
        commit-based) wired during the real-container step. Deferred on purpose;
        calling it now fails loud rather than silently returning a shallow copy.
        """
        raise NotImplementedError(
            "SandboxSession.fork is a placeholder; the container-state clone is wired "
            "in the real-container step (Podman checkpoint/commit)."
        )

    # ------------------------------------------------------------------
    # teardown + context manager
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Release the backend. A failed release remains retryable."""
        if self._closed:
            return
        self._backend.release()
        self._closed = True

    def __enter__(self) -> SandboxSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # internal guards
    # ------------------------------------------------------------------
    def _ensure_open(self) -> None:
        if self._closed:
            raise SandboxSessionError("session is closed")

    def _require_snapshotter(self) -> None:
        if self._snapshotter is None or self._workspace is None:
            raise SandboxSessionError(
                "snapshot/restore requires the session to be constructed with a "
                "snapshotter and a workspace path"
            )
