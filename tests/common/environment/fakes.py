"""Test-only bridges that stand in for the downstream ToolGateway contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.environment import ToolBridgeResult, ToolExecutionError
from alphaapollo.common.execution import (
    ExecutionContext,
    ToolError,
    ToolExecutor,
    ToolResponse,
)
from alphaapollo.common.execution.tools.catalog import ToolCatalog
from alphaapollo.common.execution.tools.policy import ExecutionPolicy
from alphaapollo.common.execution.tools.preflight import prepare_tool_request


class CanonicalTestToolBridge:
    """Exercise current downstream ingress/preflight behavior without owning it."""

    def __init__(
        self,
        executor: ToolExecutor,
        *,
        catalog: ToolCatalog | None = None,
        policy: ExecutionPolicy | None = None,
    ) -> None:
        self._executor = executor
        self._catalog = catalog
        self._policy = policy

    def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult:
        prepared = prepare_tool_request(
            action,
            context,
            catalog=self._catalog,
            policy=self._policy,
        )
        if prepared is None:
            return ToolBridgeResult(model_output=_extract_text_output(action))
        if isinstance(prepared, ToolError):
            return ToolBridgeResult(error=prepared)
        try:
            response = self._executor.execute(prepared, context)
        except TimeoutError:
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="timeout",
                    code="execution_timeout",
                    message="tool execution timed out",
                    attempted=True,
                ),
                attempted=True,
            )
        except Exception:
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="execute",
                    code="execution_exception",
                    message="tool execution failed",
                    attempted=True,
                ),
                attempted=True,
            )
        if not isinstance(response, ToolResponse):
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="internal",
                    code="invalid_executor_response",
                    message="tool executor violated the response contract",
                    attempted=True,
                ),
                attempted=True,
            )
        if (
            response.call_id != prepared.call_id
            or response.tool_id != prepared.tool_id
        ):
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="internal",
                    code="response_identity_mismatch",
                    message="tool executor returned a response for a different request",
                    attempted=True,
                ),
                attempted=True,
            )
        return ToolBridgeResult(request=prepared, response=response, attempted=True)


def _extract_text_output(action: Any) -> str:
    if isinstance(action, str):
        return action
    raw: Any = action
    model_dump = getattr(action, "model_dump", None)
    if not isinstance(raw, Mapping) and callable(model_dump):
        try:
            raw = model_dump()
        except (TypeError, ValueError):
            return ""
    if not isinstance(raw, Mapping):
        return ""
    choices = raw.get("choices")
    if (
        isinstance(choices, Sequence)
        and not isinstance(choices, (str, bytes))
        and len(choices) == 1
        and isinstance(choices[0], Mapping)
    ):
        raw = choices[0].get("message", {})
    elif isinstance(raw.get("message"), Mapping):
        raw = raw["message"]
    if not isinstance(raw, Mapping):
        return ""
    content = raw.get("content")
    return content if isinstance(content, str) else ""


__all__ = ["CanonicalTestToolBridge"]
