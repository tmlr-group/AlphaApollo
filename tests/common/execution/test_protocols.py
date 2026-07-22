from __future__ import annotations

import pytest

from alphaapollo.common.execution import (
    ExecutionContext,
    ToolExecutor,
    ToolRequest,
    ToolResponse,
)


class EchoExecutor:
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=f"{context.session_id}:{request.arguments['text']}",
        )


def test_minimum_execution_protocol_is_structural_and_backend_neutral() -> None:
    executor = EchoExecutor()
    assert isinstance(executor, ToolExecutor)

    response = executor.execute(
        ToolRequest(call_id="call-1", tool_id="echo", arguments={"text": "hello"}),
        ExecutionContext(session_id="session-1"),
    )

    assert response.stdout == "session-1:hello"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ExecutionContext(session_id=""),
        lambda: ToolRequest(call_id="", tool_id="echo"),
        lambda: ToolResponse(call_id="call", tool_id="", exit_code=0),
        lambda: ToolResponse(call_id="call", tool_id="echo", exit_code=True),
    ],
)
def test_runtime_execution_records_fail_loudly_on_invalid_identity(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()
