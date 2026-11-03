"""Configured external/native graphs using the production socket bridge."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import alphaapollo.workflows._resources.lifecycle as lifecycle_resources
import alphaapollo.workflows._robotics.methods as robot_methods
from alphaapollo.common.execution.robotics import RobotObservation, RobotTransition
from alphaapollo.common.generation import ToolCall
from alphaapollo.reasoning.robotics import EpisodeValidity, run_robot_episode
from alphaapollo.reasoning.runtime import external as external_module
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalEvent, ExternalRunOutcome
from alphaapollo.workflows._robotics import resources as resources_module
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from tests.reasoning.robotics.methods.test_workflow_session import _Adapter, _Backend
from tests.reasoning.robotics.test_controller import _spec
from tests.workflows.test_robotics_workflow import _evidence, _run
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


def _compose(
    tmp_path,
    monkeypatch,
    *,
    all_external,
    failure=None,
    budget=12,
    parallel=False,
    success_after=None,
    finish_content="",
    usage=None,
):
    raw = _workflow_raw_config(tmp_path)
    raw["driver"]["options"].update(max_turns=budget, max_vla_actions=1)
    for name, resource in raw["runtimes"].items():
        if all_external or name == "executor":
            resource.clear()
            resource.update(
                type="external",
                options={
                    "agent": "codex",
                    "model": "scripted",
                    "tools": [],
                    "post_termination_grace_s": 0,
                    "session": {"model": "scripted", "timeout_s": 17},
                },
            )
        else:
            resource["options"].update(
                backend={"type": "fake", "options": {}}, tools=[], max_turns=2
            )
    calls = []
    sessions = []
    options_seen = []

    class Session:
        closed = False

        def __init__(self):
            sessions.append(self)

        def run(self, task, *, workspace, cancel=None):
            del cancel
            calls.append(task)
            if task.system.startswith("Execute"):
                bridge = EnvironmentSocketToolBridge(workspace / ENVIRONMENT_SOCKET_NAME)
                events = []
                actions = [("vla_act", {"instruction": "move toward cup", "max_actions": 1})]
                if failure is None:
                    actions.append(("finish", {"status": "success", "summary": "one motion"}))
                for index, (name, arguments) in enumerate(actions):
                    if name == "finish" and finish_content:
                        events.append(ExternalEvent(kind="message", content=finish_content))
                    call = ToolCall(id=f"call-{index}", name=name, arguments=json.dumps(arguments))
                    result = bridge.dispatch(
                        {"id": call.id, "function": {"name": name, "arguments": arguments}}, None
                    )
                    events.extend(
                        (
                            ExternalEvent(kind="tool_call", tool_call=call),
                            ExternalEvent(
                                kind="tool_result",
                                content=json.dumps(result.observation_payload()),
                                call_id=call.id,
                                tool_id=name,
                            ),
                        )
                    )
                if parallel:
                    events = events[::2] + events[1::2]
                return ExternalRunOutcome(
                    final_text=finish_content,
                    events=tuple(events),
                    usage=usage or {},
                    termination_reason="final" if failure in {None, "identity_error"} else failure,
                    provider_metadata={"identity_error": "wrong model"}
                    if failure == "identity_error"
                    else {},
                )
            final = (
                '{"verdict":"pass","feedback":"stop here"}'
                if task.system.startswith("Review")
                else "plan or summary"
            )
            return ExternalRunOutcome(
                final_text=final,
                events=(ExternalEvent(kind="message", content=final),),
                usage=usage or {},
            )

        def close(self):
            self.closed = True

    def session_factory(agent, options):
        assert agent == "codex"
        options_seen.append(options)
        return Session

    monkeypatch.setattr(external_module, "session_factory", session_factory)
    config = parse_run_config(raw)
    specs = resources_module._resolve_composition_config(config)[1]
    policy = _Adapter()
    infer = policy.infer

    def infer_chunk(**kwargs):
        result = infer(**kwargs)
        return replace(result, actions=result.actions * 5)

    policy.infer = infer_chunk
    policy.quarantine = lambda _error: None
    owned = []
    method, identity = robot_methods._build_robotics_workflow_method(
        config,
        spec=robot_methods._validate_robotics_workflow_options(config, specs),
        verifier_specs=specs,
        adapter=policy,
        load_artifact=lambda _ref: b"",
        owned=owned,
    )
    backend = _Backend(
        initial_observation=RobotObservation(state={"private": "not exposed"}),
        transitions=tuple(
            RobotTransition(
                observation=RobotObservation(state={}),
                steps_used=i,
                terminated=i == success_after + 1 if success_after is not None else False,
                truncated=False,
                success=True if success_after is not None and i == success_after + 1 else None,
                termination_reason="task_success"
                if success_after is not None and i == success_after + 1
                else None,
            )
            for i in range(1, success_after + 2 if success_after is not None else 12)
        ),
    )
    return method, identity, backend, calls, sessions, options_seen, owned


@pytest.mark.parametrize("all_external", [False, True])
@pytest.mark.parametrize("finish_content", ["", "I will end this phase now."])
def test_production_composer_runs_external_roles_and_agent_verifier(
    tmp_path, monkeypatch, all_external, finish_content
):
    method, identity, backend, calls, sessions, options_seen, owned = _compose(
        tmp_path, monkeypatch, all_external=all_external, finish_content=finish_content
    )
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID
    assert result.terminal_reason == "driver_stop:completed"
    evidence = _evidence(result)
    assert len(evidence["workflow"]["stages"]) == 4
    assert evidence["workflow"]["stages"][1]["final_text"] == "one motion"
    assert evidence["workflow"]["verifications"][0]["output"]["candidate"] == "one motion"
    finish_turn = evidence["trajectory"]["turns"][2]
    assert finish_turn["generation_response"]["content"] == finish_content
    assert finish_turn["generation_response"]["tool_calls"][0]["function"]["name"] == "finish"
    assert len(calls) == (4 if all_external else 1)
    assert backend.reset_calls == 1 and backend.close_calls == 0
    assert all(session.closed for session in sessions)
    assert all(options["timeout_s"] == 17 for options in options_seen)
    assert identity["turn_budget_unit"] == "environment_turns"
    external = identity["runtimes"]["executor"]
    assert external["type"] == "external" and external["identity_verified"] is False
    assert external["session_timeout_s"] == 17 and external["max_turns"] is None


def test_controller_accepts_external_interaction_budget_independent_of_generation_count(
    tmp_path, monkeypatch
):
    method, _identity, backend, calls, _sessions, _options, owned = _compose(
        tmp_path, monkeypatch, all_external=True, budget=3, parallel=True
    )
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID
    assert result.terminal_reason == "driver_stop:method_budget_exhausted"
    assert len(calls) == 2  # planner then executor; reviewer cannot start.
    decision = result.driver_attempts[0].decision
    assert decision.usage["environment_turns"] == 3
    assert decision.usage["agent_turns"] == 2
    assert _evidence(result)["method_budget"] == {
        "kind": "environment_turns",
        "limit": 3,
        "used": 3,
        "exhausted": True,
    }


@pytest.mark.parametrize("failure", ["external_error", "truncated", "timeout", "identity_error"])
def test_external_stage_failure_prevents_later_stages_and_retains_evidence(
    tmp_path, monkeypatch, failure
):
    method, _identity, backend, calls, sessions, _options, owned = _compose(
        tmp_path, monkeypatch, all_external=True, failure=failure
    )
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert len(calls) == 2
    assert all(session.closed for session in sessions)
    stages = _evidence(result)["workflow"]["stages"]
    assert len(stages) == 2 and stages[-1]["step_id"] == "execute"
    assert stages[-1]["metadata"]["external"]["agent"] == "codex"


@pytest.mark.parametrize("terminal", ["oracle", "horizon", "method_budget"])
@pytest.mark.parametrize("failure", ["timeout", "identity_error"])
def test_controller_terminal_priority_preserves_external_return_semantics(
    tmp_path, monkeypatch, terminal, failure
):
    method, _identity, backend, calls, sessions, _options, owned = _compose(
        tmp_path,
        monkeypatch,
        all_external=True,
        failure=failure,
        success_after=1 if terminal == "oracle" else None,
        budget=2 if terminal == "method_budget" else 12,
    )
    try:
        result = run_robot_episode(
            _spec(
                prediction_horizon=10,
                replan_steps=5,
                policy_horizon=1 if terminal == "horizon" else 10,
            ),
            method,
            backend,
        )
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert len(calls) == 2 and all(session.closed for session in sessions)
    if terminal == "method_budget" or failure == "identity_error":
        assert result.validity is EpisodeValidity.SYSTEM_INVALID
    else:
        assert result.validity is EpisodeValidity.VALID
        assert result.correct is (terminal == "oracle")
        assert result.terminal_reason == (
            "task_success" if terminal == "oracle" else "policy_horizon_exhausted"
        )
    assert _evidence(result)["workflow"]["stages"][-1]["metadata"]["external"]["agent"] == "codex"


@pytest.mark.parametrize("failure", [None, "external_error"])
def test_external_usage_survives_workflow_success_and_failure(tmp_path, monkeypatch, failure):
    method, _identity, backend, calls, _sessions, _options, owned = _compose(
        tmp_path,
        monkeypatch,
        all_external=True,
        failure=failure,
        usage={"input": 100, "output": 10, "cacheRead": 20, "cacheWrite": 5},
    )
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    usage = result.driver_attempts[0].decision.usage
    assert usage["input"] == len(calls) * 100
    assert usage["prompt_tokens"] == len(calls) * 125
    assert usage["completion_tokens"] == len(calls) * 10
    assert result.validity is (EpisodeValidity.SYSTEM_INVALID if failure else EpisodeValidity.VALID)
