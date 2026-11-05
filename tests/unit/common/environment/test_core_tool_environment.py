"""Application admission/budgets precede the shared atomic execution port."""

import pytest
from alphacore.environments.tools import ToolEnvironment
from alphacore.execution.tools.base import ExecutionContext, ToolError, ToolResponse

from alphaapollo.tool_execution.environments.default.bridge import ExecutorToolBridge


class Executor:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def preflight(self, request, context):
        return self.error

    def execute(self, request, context):
        self.calls.append(request)
        return ToolResponse(request.call_id, request.tool_id, stdout="observed")


def action(name="allowed"):
    return {
        "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": name, "arguments": "{}"}}
        ]
    }


@pytest.mark.parametrize(
    "first",
    [
        action("denied"),
        {"tool_calls": [{"id": "invalid", "function": {"name": "allowed", "arguments": "{"}}]},
    ],
)
def test_rejected_model_calls_still_consume_apollo_budget_before_core(first, monkeypatch):
    invoked = []
    invoke = ToolEnvironment.invoke

    def observe(self, request, context):
        invoked.append(request)
        return invoke(self, request, context)

    monkeypatch.setattr(ToolEnvironment, "invoke", observe)
    executor = Executor()
    bridge = ExecutorToolBridge(executor, max_tool_calls=1, allowed_tool_ids=("allowed",))
    context = ExecutionContext("task")
    assert bridge.dispatch(first, context).error is not None
    assert bridge.dispatch(action(), context).refusal_code == "budget_exhausted"
    assert not invoked and not executor.calls
    assert bridge.dispatch("Final answer", context).model_output == "Final answer"


def test_core_preflight_refusal_retains_request_and_no_attempt_record():
    error = ToolError("policy", "denied", "Explicitly denied", "call-1", "allowed")
    executor = Executor(error)
    bridge = ExecutorToolBridge(executor, max_tool_calls=1)
    result = bridge.dispatch(action(), ExecutionContext("task"))
    assert result.error is error and result.request.call_id == "call-1"
    assert result.record is None and not executor.calls
    assert bridge.dispatch(action(), ExecutionContext("task")).refusal_code == "budget_exhausted"


def test_shared_atomic_record_is_retained_in_application_projection(monkeypatch):
    records = []
    invoke = ToolEnvironment.invoke

    def observe(self, request, context):
        result = invoke(self, request, context)
        records.append(result.record)
        return result

    monkeypatch.setattr(ToolEnvironment, "invoke", observe)
    result = ExecutorToolBridge(Executor()).dispatch(action(), ExecutionContext("task"))
    assert result.record is records[0]
    assert result.response.call_id == "call-1" and result.record.stdout == "observed"
