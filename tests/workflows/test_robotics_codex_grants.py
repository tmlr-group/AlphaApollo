"""Real Codex sessions and socket bridge enforce each Workflow role's grant.

Only the model process transport and physical backend are scripted fixtures.
"""

from copy import deepcopy

import pytest

from alphaapollo.common.execution.robotics import RobotObservation, RobotTransition
from alphaapollo.reasoning.robotics import EpisodeOutcome, EpisodeValidity
from alphaapollo.reasoning.runtime.external.agents import codex_app_server
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from alphaapollo.workflows._robotics.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from tests.reasoning.robotics.methods.test_workflow_session import _Backend
from tests.reasoning.runtime.test_codex_app_server import ScriptedTransport, completed, tool_call
from tests.workflows.test_robotics_resources import _agent_raw_config
from tests.workflows.test_robotics_workflow import _evidence, _run


def _config(tmp_path, *, shared, identical, tool_free=False):
    raw = _agent_raw_config(tmp_path, [])
    raw["deployment"] = None
    raw["driver"] = {"type": "agent", "options": {"max_turns": 8}}
    runtime = {
        "type": "external",
        "options": {
            "agent": "codex_app_server",
            "model": "gpt-6-astra",
            "tools": [],
            "workspace_root": str(tmp_path / "workspaces"),
            "post_termination_grace_s": 0,
            "session": {"model": "gpt-6-astra", "timeout_s": 10},
        },
    }
    raw["runtimes"] = {"first": runtime}
    if not shared:
        raw["runtimes"]["second"] = deepcopy(runtime)
    raw["workflow"] = {
        "version": 1,
        "name": "role-permissions",
        "roles": [
            {
                "id": "a",
                "target": "first",
                "system_prompt": "First stage",
                "tools": [] if tool_free else ["view_env_state", "finish"],
            },
            {
                "id": "b",
                "target": "first" if shared else "second",
                "system_prompt": "Second stage",
                "tools": ["view_env_state", "finish"] if identical else ["finish"],
            },
        ],
        "steps": [
            {"id": "a", "role": "a", "kind": "agent"},
            {"id": "b", "role": "b", "kind": "agent", "output": True},
        ],
        "entry_step": "a",
        "transitions": [{"source": "a", "target": "b"}],
    }
    return parse_robotics_run_config(raw)


def _execute(tmp_path, monkeypatch, *, shared=True, identical=False, attack=False, tool_free=False):
    transports = []

    def factory(*args, **kwargs):
        stage = len(transports)
        if stage == 0 and tool_free:
            transport = ScriptedTransport(
                [
                    {
                        "method": "item/completed",
                        "params": {
                            "threadId": "thread-1",
                            "turnId": "turn-1",
                            "item": {"id": "plan", "type": "agentMessage", "text": "PLAN_OK"},
                        },
                    },
                    completed(),
                ]
            )
            transports.append(transport)
            return transport
        actions = []
        if stage == 0 or identical or attack:
            call = tool_call("view", tool="view_env_state")
            call["params"]["arguments"] = {}
            actions.append(call)
        call = tool_call("finish", tool="finish")
        call["params"]["arguments"] = {"status": "failure", "summary": "Stage complete"}
        actions.append(call)
        transport = ScriptedTransport(actions)
        transports.append(transport)
        return transport

    monkeypatch.setattr(codex_app_server, "_StdioTransport", factory)
    config = _config(tmp_path, shared=shared, identical=identical, tool_free=tool_free)
    validate_composition_config(config)
    backend = _Backend(
        initial_observation=RobotObservation(state={}),
        transitions=(
            RobotTransition(
                observation=RobotObservation(state={}),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    try:
        with compose_robotics_evaluation_resources(config) as resources:
            result = _run(resources.evaluation_method, backend)
    finally:
        backend.close()
    return result, backend, transports


@pytest.mark.parametrize("shared,identical", [(True, False), (True, True), (False, False)])
def test_real_codex_sessions_use_role_grants_and_keep_one_episode(
    tmp_path, monkeypatch, shared, identical
):
    result, backend, transports = _execute(
        tmp_path, monkeypatch, shared=shared, identical=identical
    )
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.FAILURE  # A finished stage is not robot success.
    assert len(_evidence(result)["workflow"]["stages"]) == 2
    assert backend.reset_calls == backend.close_calls == 1
    assert len(transports) == 2 and all(t.closed for t in transports)
    exposed = [
        [tool["name"] for tool in dict(t.requests)["thread/start"]["dynamicTools"]]
        for t in transports
    ]
    assert exposed == [
        ["view_env_state", "finish"],
        ["view_env_state", "finish"] if identical else ["finish"],
    ]
    assert [len(t.replies) for t in transports] == [2, 2 if identical else 1]


def test_shared_codex_runtime_completes_tool_free_planner_then_executor(tmp_path, monkeypatch):
    result, backend, transports = _execute(tmp_path, monkeypatch, tool_free=True)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.FAILURE
    assert len(_evidence(result)["workflow"]["stages"]) == 2
    assert len(transports) == 2 and all(t.closed for t in transports)
    assert [t.turns for t in transports] == [1, 1]
    assert [len(t.replies) for t in transports] == [0, 1]
    assert dict(transports[0].requests)["thread/start"]["dynamicTools"] == []
    assert [t["name"] for t in dict(transports[1].requests)["thread/start"]["dynamicTools"]] == [
        "finish"
    ]
    assert backend.reset_calls == backend.close_calls == 1
    assert result.policy_steps == 0
    assert backend.steps_used == 1  # Controller-owned settling, no stage action.


def test_shared_runtime_cannot_execute_a_sibling_roles_tool(tmp_path, monkeypatch):
    result, backend, transports = _execute(tmp_path, monkeypatch, attack=True)
    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert len(transports) == 2 and all(t.closed for t in transports)
    second = transports[1]
    assert [t["name"] for t in dict(second.requests)["thread/start"]["dynamicTools"]] == ["finish"]
    assert second.replies == []  # Refused before socket dispatch, even if the process asks anyway.
    assert backend.reset_calls == backend.close_calls == 1
