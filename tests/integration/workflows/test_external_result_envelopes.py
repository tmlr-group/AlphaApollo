"""Keep application JSON separate from AlphaApollo's result protocol."""

from __future__ import annotations

import json

import pytest

from alphaapollo.common.trajectory.schemas import TrajectoryEventType
from alphaapollo.reasoning.agents.model import SamplingOptions, ToolCall
from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.reasoning.runtime.evidence import wire_generation_tool_call
from alphaapollo.reasoning.runtime.external.agents.codex import parse_exec_json
from alphaapollo.reasoning.runtime.external.agents.pi import parse_mode_json
from alphaapollo.reasoning.runtime.external_agent_runtime import project_outcome
from alphaapollo.workflows.data import TrajectoryEvidenceError, _external_tool_event_payloads


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("failed", [True, False])
@pytest.mark.parametrize(
    "application_data",
    [
        {"tool_id": "fixture"},
        {"ok": False, "message": "test fixture"},
        {"error": {"stage": "fixture", "code": "ordinary_data", "attempted": False}},
    ],
)
def test_codex_application_json_uses_native_status(native, failed, application_data):
    content = json.dumps(application_data)
    item = {"id": "call-1", "status": "failed" if failed else "completed"}
    if native:
        item.update(
            type="command_execution",
            command="cat fixture.json",
            aggregated_output=content,
            exit_code=1 if failed else 0,
        )
    else:
        item.update(
            type="mcp_tool_call",
            server="reference",
            tool="lookup",
            arguments={},
            result={"content": [{"type": "text", "text": content}]},
        )
    outcome = parse_exec_json(json.dumps({"type": "item.completed", "item": item}))
    agent = project_outcome(
        AgentTask(task_id="envelope", system="", prompt="fixture"),
        outcome,
        agent="codex",
        model="test",
        sampling=SamplingOptions(temperature=0.0, max_tokens=64),
    )
    turn = agent.turns[0]
    events = _external_tool_event_payloads(
        [wire_generation_tool_call(call) for call in turn.generation_response.tool_calls],
        turn.environment_transition.metadata,
        role="solver",
        round_index=1,
        turn_index=0,
    )
    event_type, payload = events[0]
    assert event_type == (
        TrajectoryEventType.TOOL_FAILED if failed else TrajectoryEventType.TOOL_CALLED
    )
    assert payload["response"] == {"content": content}
    assert payload.get("code") is None
    assert payload.get("stage") is None
    assert payload.get("attempted") is None


def _tool_evidence(name, response, failed=False):
    calls = [wire_generation_tool_call(ToolCall(id="one", name=name, arguments="{}"))]
    metadata = {
        "external": {
            "tool_result_events": [
                {"call_id": "one", "content": json.dumps(response), "failed": failed}
            ]
        }
    }
    return calls, metadata


@pytest.mark.parametrize("name", ["alphaapollo.python_execute", "mcp__alphaapollo__python_execute"])
def test_known_apollo_envelope_retains_failure_fields_and_id_validation(name):
    response = {
        "tool_id": "python_execute",
        "ok": False,
        "error": {"stage": "catalog", "code": "invalid_arguments", "attempted": False},
    }
    calls, metadata = _tool_evidence(name, response)
    event, payload = _external_tool_event_payloads(
        calls, metadata, role="solver", round_index=1, turn_index=0
    )[0]
    assert event == TrajectoryEventType.TOOL_FAILED
    assert payload["response"] == response
    assert (payload["stage"], payload["code"], payload["attempted"]) == (
        "catalog",
        "invalid_arguments",
        False,
    )
    with pytest.raises(TrajectoryEvidenceError, match="expected"):
        calls, metadata = _tool_evidence(name, {"tool_id": "bash"})
        _external_tool_event_payloads(calls, metadata, role="solver", round_index=1, turn_index=0)


@pytest.mark.parametrize(
    "name",
    [
        "bash",
        "python_execute",
        "reference.lookup",
        "mcp__reference__lookup",
        "alphaapollo_like.lookup",
    ],
)
def test_unqualified_or_other_server_names_do_not_establish_apollo_provenance(name):
    response = {"tool_id": "fixture", "ok": False, "error": {"code": "data"}}
    calls, metadata = _tool_evidence(name, response)
    event, payload = _external_tool_event_payloads(
        calls, metadata, role="solver", round_index=1, turn_index=0
    )[0]
    assert event == TrajectoryEventType.TOOL_CALLED
    assert payload["response"] == {"content": json.dumps(response)}


@pytest.mark.parametrize("name", ["bash", "python_execute"])
@pytest.mark.parametrize("failed", [True, False])
def test_pi_bare_tools_preserve_content_and_normalized_execution_status(name, failed):
    content = '  {"tool_id":"fixture","ok":false,"error":{"stage":"fixture","code":"data"}}\n'
    records = [
        {"type": "tool_execution_start", "toolCallId": "one", "toolName": name, "args": {}},
        {
            "type": "tool_execution_end",
            "toolCallId": "one",
            "toolName": name,
            "isError": failed,
            "result": {"content": [{"type": "text", "text": content}]},
        },
        {"type": "agent_settled"},
    ]
    outcome = parse_mode_json("\n".join(map(json.dumps, records)))
    result = project_outcome(
        AgentTask(task_id="pi-envelope", system="", prompt="fixture"),
        outcome,
        agent="pi",
        model="test",
        sampling=SamplingOptions(temperature=0, max_tokens=64),
    )
    turn = result.turns[0]
    event, payload = _external_tool_event_payloads(
        [wire_generation_tool_call(call) for call in turn.generation_response.tool_calls],
        turn.environment_transition.metadata,
        role="solver",
        round_index=1,
        turn_index=0,
    )[0]
    assert event == (TrajectoryEventType.TOOL_FAILED if failed else TrajectoryEventType.TOOL_CALLED)
    assert payload["response"] == {"content": content}
    assert payload.get("code") is None
