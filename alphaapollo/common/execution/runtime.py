"""Single-call runtime for the M2 isolated bash execution slice."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from alphaapollo.common.execution.protocols import ExecutionContext, ToolError, ToolRequest
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.profiles import PODMAN_DEFAULT
from alphaapollo.common.execution.tools.bash import BashTool
from alphaapollo.common.execution.tools.catalog import ToolCatalog
from alphaapollo.common.execution.tools.policy import ExecutionPolicy
from alphaapollo.schema.models import CostProgressRecord, ToolCallRecord

ToolInvocationResult = ToolCallRecord | ToolError

_M2_SANDBOX_KIND = "podman"
_WORKSPACE_ROOT = "/workspace"


@dataclass(slots=True)
class ExecutionRuntime:
    """Run one preflighted bash request through a rootless Podman sandbox.

    M2 deliberately supports only the public ``bash`` tool. Other catalogued tools
    are accepted by M1 preflight but remain unavailable until their M3 adapters
    land. The runtime repeats catalog and policy checks so direct callers cannot
    bypass the safety boundary established by M1.
    """

    sandbox_manager: SandboxManager = field(default_factory=SandboxManager)
    catalog: ToolCatalog = field(default_factory=ToolCatalog)
    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    bash_tool: BashTool = field(default_factory=BashTool)
    sandbox_kind: str = _M2_SANDBOX_KIND

    def __post_init__(self) -> None:
        if self.sandbox_kind != _M2_SANDBOX_KIND:
            raise ValueError("M2 runtime only permits the isolated podman backend")

    def invoke(self, request: ToolRequest, context: ExecutionContext) -> ToolInvocationResult:
        """Execute one request or return a typed error before an attempt starts."""
        spec = self.catalog.resolve(request)
        if isinstance(spec, ToolError):
            return spec
        denial = self.policy.authorize(request, context, spec)
        if denial is not None:
            return denial
        if request.tool_id != self.bash_tool.tool_id:
            return _runtime_error(
                request,
                stage="catalog",
                code="tool_not_implemented",
                message=f"tool {request.tool_id!r} has no M2 execution adapter",
            )

        requested_timeout = request.arguments.get("timeout")
        try:
            effective_timeout = context.effective_timeout_s(requested_timeout)
        except ValueError:
            return _runtime_error(
                request,
                stage="policy",
                code="invalid_timeout",
                message="tool timeout must be a finite positive number",
            )

        profile = PODMAN_DEFAULT.with_overrides(timeout_seconds=effective_timeout)
        try:
            backend = self.sandbox_manager.acquire(
                self.sandbox_kind,
                profile=profile,
                network=False,
                tool_id=request.tool_id,
            )
        except Exception:  # noqa: BLE001 - acquisition must become a typed pre-execution error
            return _runtime_error(
                request,
                stage="acquire",
                code="sandbox_unavailable",
                message="unable to acquire isolated sandbox",
            )

        started_at = time.perf_counter()
        cleanup_error: Exception | None = None
        try:
            record = self.bash_tool.execute(backend, request)
        except Exception:  # noqa: BLE001 - an attempted call must remain a ToolCallRecord
            record = ToolCallRecord(
                tool_id=request.tool_id,
                exit_code=-1,
                stderr="sandbox execution failed",
            )
        finally:
            try:
                backend.release()
            except Exception as exc:  # noqa: BLE001 - preserve an attempted-call record
                cleanup_error = exc

        elapsed = time.perf_counter() - started_at
        result = _canonical_record(record, request, effective_timeout, elapsed)
        if cleanup_error is not None:
            result = _with_cleanup_failure(result)
        return result


def _canonical_record(
    record: ToolCallRecord,
    request: ToolRequest,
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
        }
    )
    cost = record.cost + CostProgressRecord(
        tool_calls=1,
        sandbox_time_s=elapsed,
        wall_clock_s=elapsed,
    )
    return record.model_copy(
        update={
            "tool_id": request.tool_id,
            "args": request.arguments,
            "sandbox": sandbox,
            "cost": cost,
        }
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
