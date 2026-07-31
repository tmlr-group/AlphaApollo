"""Environment-facing gateway for canonical tool execution results."""

from __future__ import annotations

from dataclasses import dataclass, field

from alphaapollo.common.execution.protocols import (
    ExecutionContext,
    ToolError,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.runtime import ExecutionRuntime
from alphaapollo.common.execution.sandbox.protocols import CancellationToken, OutputSink
from alphaapollo.schema.models import ToolCallRecord


@dataclass(frozen=True, slots=True)
class ToolGatewayResult:
    """Return the model-facing outcome alongside optional audit evidence."""

    outcome: ToolResponse | ToolError
    record: ToolCallRecord | None


@dataclass(slots=True)
class ToolGateway:
    """Invoke the shared runtime and preserve both response and audit views."""

    runtime: ExecutionRuntime = field(default_factory=ExecutionRuntime)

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


__all__ = ["ToolGateway", "ToolGatewayResult"]
