"""Agent shorthand reaches the shared graph without changing episode semantics.

Generation and simulator responses are constructed fixtures; both native and
external cases execute the real Runtime and Robotics Environment.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import alphaapollo.workflows._resources.runtime as runtime_resources
from alphaapollo.common.generation import ToolCall
from alphaapollo.reasoning.robotics import EpisodeOutcome, EpisodeValidity, run_robot_episode
from alphaapollo.reasoning.robotics.evaluator import RoboticsEvaluator
from alphaapollo.reasoning.runtime import external as external_module
from alphaapollo.reasoning.runtime.evidence import json_value
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalEvent, ExternalRunOutcome
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from alphaapollo.workflows._robotics.resources import compose_robotics_evaluation_resources
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.memory import WORKFLOW_MEMORY_HEADER
from tests.reasoning.robotics.test_controller import _spec
from tests.workflows.memory.test_episode import _committed
from tests.workflows.test_robotics_resources import _agent_raw_config


def _raw_config(tmp_path, *, runtime="native", max_turns=4, success_after=None):
    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    raw["deployment"] = None
    raw["evaluation_profile"].update(prediction_horizon=2, replan_steps=1)
    raw["policy"] = {
        "type": "fake",
        "options": {"actions": [{"kind": "continuous", "arguments": {"values": [0.0] * 7}}] * 2},
    }
    raw["environment"]["options"]["backend"] = {
        "type": "fake",
        "options": {
            "initial_observation": {"state": {"private_state": "private-sentinel"}},
            "transitions": [
                {
                    "observation": {"state": {"step": index}},
                    "steps_used": index,
                    "terminated": index == success_after,
                    "truncated": False,
                    "success": True if index == success_after else None,
                    "termination_reason": "task_success" if index == success_after else None,
                }
                for index in range(1, (success_after or 12) + 1)
            ],
        },
    }
    raw["driver"]["options"]["max_vla_actions"] = 1
    if runtime == "external":
        raw["runtimes"]["robot_agent"] = {
            "type": "external",
            "options": {
                "agent": "codex",
                "model": "scripted",
                "tools": ["vla_act", "finish"],
                "post_termination_grace_s": 0,
                "session": {"model": "scripted", "timeout_s": 17},
            },
        }
    else:
        raw["runtimes"]["robot_agent"]["options"].update(
            backend={"type": "fake", "options": {}}, max_turns=max_turns
        )
    return raw


def _install_generation(monkeypatch, runtime, actions):
    requests = []
    sessions = []
    if runtime == "native":
        original = runtime_resources._FakeBackend._generate_one
        script = iter(actions)

        def generate(backend, request):
            requests.append(request)
            name, arguments = next(script)
            if name is None:
                return replace(
                    original(backend, request),
                    content=arguments,
                    tool_calls=(),
                    finish_reason="stop",
                )
            return replace(
                original(backend, request),
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    ToolCall(
                        id=f"call-{len(requests)}", name=name, arguments=json.dumps(arguments)
                    ),
                ),
            )

        monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    else:

        class Session:
            closed = False

            def __init__(self):
                sessions.append(self)

            def run(self, task, *, workspace, cancel=None):
                del cancel
                requests.append(task)
                bridge = EnvironmentSocketToolBridge(workspace / ENVIRONMENT_SOCKET_NAME)
                events = []
                for index, (name, arguments) in enumerate(actions):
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
                return ExternalRunOutcome(final_text="", events=tuple(events))

            def close(self):
                self.closed = True

        monkeypatch.setattr(external_module, "session_factory", lambda _agent, _options: Session)
    return requests, sessions


def _record_workflows(monkeypatch):
    workflows = []
    original = WorkflowExecutor.run

    def run(executor, workflow_input):
        workflows.append(executor.workflow)
        return original(executor, workflow_input)

    monkeypatch.setattr(WorkflowExecutor, "run", run)
    return workflows


def _run(raw, *, horizon=10):
    resources = compose_robotics_evaluation_resources(parse_robotics_run_config(raw))
    backend = resources.backend
    try:
        result = run_robot_episode(_spec(policy_horizon=horizon), resources.driver, backend)
        return result, resources.method_identity, backend
    finally:
        resources.close()


def _evidence(result):
    return result.driver_attempts[0].decision.evidence["agent"]


_ACT = ("vla_act", {"instruction": "move toward cup", "max_actions": 1})


@pytest.mark.parametrize("runtime", ["native", "external"])
@pytest.mark.parametrize("finish_status", ["success", "stuck"])
def test_agent_shorthand_executes_single_node_and_finish_stops_episode(
    tmp_path, monkeypatch, runtime, finish_status
):
    raw = _raw_config(tmp_path, runtime=runtime)
    assert raw["workflow"] is None
    requests, sessions = _install_generation(
        monkeypatch,
        runtime,
        [_ACT, ("finish", {"status": finish_status, "summary": "stop this attempt"})],
    )
    workflows = _record_workflows(monkeypatch)

    result, identity, backend = _run(raw)

    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.FAILURE  # A finish claim is not an oracle.
    assert result.terminal_reason == "driver_stop:completed"
    assert result.policy_steps == 1
    assert len(backend.actions) == 2  # One settling action and one policy action.
    assert len(workflows) == 1
    assert len(workflows[0].config.steps) == 1
    assert identity["orchestration"] == "workflow"
    assert identity["tools"] == ["vla_act", "finish"]
    evidence = _evidence(result)
    assert len(evidence["workflow"]["stages"]) == 1
    assert evidence["workflow"]["stages"][0]["termination_reason"] == "finish"
    assert len(evidence["trajectory"]["turns"]) == 2
    assert "private-sentinel" not in json.dumps(json_value(evidence))
    if runtime == "native":
        assert len(requests) == 2
        assert requests[0].messages[0]["content"] == "Control the robot."
        assert "Current stage instruction:" not in json.dumps(requests[0].messages)
    else:
        assert len(requests) == 1
        assert requests[0].system == "Control the robot."
        assert all(session.closed for session in sessions)
        assert identity["max_turns"] is None
        assert "method_budget" not in evidence


@pytest.mark.parametrize("first_turn", [_ACT, (None, "I should inspect the scene first.")])
def test_agent_shorthand_preserves_native_generation_budget(tmp_path, monkeypatch, first_turn):
    raw = _raw_config(tmp_path, max_turns=2)
    requests, _ = _install_generation(monkeypatch, "native", [first_turn, _ACT])
    workflows = _record_workflows(monkeypatch)

    result, identity, backend = _run(raw)

    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.terminal_reason == "driver_stop:method_budget_exhausted"
    assert len(workflows) == 1
    assert len(requests) == 2
    assert result.policy_steps == (2 if first_turn == _ACT else 1)
    assert len(backend.actions) == result.policy_steps + 1
    assert identity["max_turns"] == 2
    assert _evidence(result)["method_budget"] == {
        "kind": "agent_turns",
        "limit": 2,
        "used": 2,
        "exhausted": True,
    }


def test_agent_shorthand_keeps_action_evidence_when_later_generation_fails(tmp_path, monkeypatch):
    raw = _raw_config(tmp_path)
    requests, _ = _install_generation(monkeypatch, "native", [_ACT])
    generate = runtime_resources._FakeBackend._generate_one

    def fail_after_action(backend, request):
        if requests:
            raise RuntimeError("generation service failed")
        return generate(backend, request)

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", fail_after_action)
    result, _, backend = _run(raw)

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert "generation service failed" in result.error
    assert result.policy_steps == 1
    assert len(backend.actions) == 2
    evidence = _evidence(result)
    assert len(evidence["vla_inferences"]) == 1
    assert evidence["vla_inferences"][0]["status"] == "success"
    assert "trajectory" in evidence
    assert evidence["workflow"]["stages"][0]["error_type"] == "RuntimeError"
    assert evidence["robotics_execution"]["boundaries"]["occurrences"]


@pytest.mark.parametrize("runtime", ["native", "external"])
@pytest.mark.parametrize("terminal", ["oracle", "horizon"])
def test_agent_shorthand_keeps_controller_terminal_authority(
    tmp_path, monkeypatch, runtime, terminal
):
    raw = _raw_config(tmp_path, runtime=runtime, success_after=2 if terminal == "oracle" else None)
    requests, sessions = _install_generation(monkeypatch, runtime, [_ACT])
    workflows = _record_workflows(monkeypatch)

    result, _, backend = _run(raw, horizon=1 if terminal == "horizon" else 10)

    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.correct is (terminal == "oracle")
    assert result.terminal_reason == (
        "task_success" if terminal == "oracle" else "policy_horizon_exhausted"
    )
    assert len(requests) == len(workflows) == result.policy_steps == 1
    assert len(backend.actions) == 2
    assert all(session.closed for session in sessions)


@pytest.mark.parametrize("runtime", ["native", "external"])
def test_agent_shorthand_recalls_one_persisted_episode_on_next_rollout(
    tmp_path, monkeypatch, runtime
):
    raw = _raw_config(tmp_path, runtime=runtime)
    raw["memory"] = {"mode": "working", "adapter": "robotics", "profile": "full"}
    actions = [_ACT, ("finish", {"status": "stuck", "summary": "stop this attempt"})]
    requests, sessions = _install_generation(
        monkeypatch, runtime, actions * 2 if runtime == "native" else actions
    )
    workflows = _record_workflows(monkeypatch)
    resources = compose_robotics_evaluation_resources(parse_robotics_run_config(raw), root=tmp_path)
    persisted = []

    def persist(_index, _specification, result, _elapsed):
        # Memory is committed only after the evaluator's persistence boundary.
        assert len(_committed(tmp_path)) == len(persisted)
        persisted.append(result)
        return result

    evaluator = RoboticsEvaluator(
        method=resources.driver,
        activate_backend=resources.activate_backend,
        load_cached=lambda *_: None,
        persist=persist,
        fatal_error=lambda: resources.fatal_error,
        invalid_episode_retries=0,
    )
    spec = _spec(policy_horizon=10)
    try:
        results = evaluator.evaluate(
            [spec, replace(spec, episode_id="run:suite:000:001", rollout_index=1)]
        )
    finally:
        resources.close()

    assert all(result.validity is EpisodeValidity.VALID for result in results)
    assert len(workflows) == len(_committed(tmp_path)) == len(persisted) == 2
    if runtime == "native":
        first_prompt = json.dumps(requests[0].messages)
        second_prompt = json.dumps(requests[2].messages)
    else:
        first_prompt = requests[0].prompt
        second_prompt = requests[1].prompt
    assert WORKFLOW_MEMORY_HEADER not in first_prompt
    assert WORKFLOW_MEMORY_HEADER in second_prompt
    assert "robotics-controller" in second_prompt
    assert results[0].terminal_reason in second_prompt
    assert "private-sentinel" not in second_prompt
    assert all(session.closed for session in sessions)


def test_agent_shorthand_persisted_graph_evidence_and_identity_read_back(tmp_path, monkeypatch):
    from alphaapollo.workflows._robotics.records import read_episode, read_robotics_episode_plan
    from alphaapollo.workflows.robotics import run_robotics_evaluation
    from tests.workflows.test_robotics_evaluation import _input
    from tests.workflows.test_robotics_records import _load_episode_cache

    raw = _raw_config(tmp_path)
    _install_generation(
        monkeypatch,
        "native",
        [_ACT, ("finish", {"status": "stuck", "summary": "stop this attempt"})],
    )

    task = _input(0)
    task_payload = json_value(task.task_payload)
    task_payload["backend_metadata"].pop("initial_state_index")
    task_payload["backend_metadata"].update(protocol="openpi", initial_state_count=1)
    report = run_robotics_evaluation(
        parse_robotics_run_config(raw), inputs=[replace(task, task_payload=task_payload)]
    )

    root = tmp_path / "output"
    manifest, plan = read_robotics_episode_plan(root)
    [entry] = plan["entries"]
    stored = read_episode(
        root,
        entry,
        manifest_digest=entry["episode"]["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
    )
    assert stored.rejection is None
    assert manifest["method"]["orchestration"] == "workflow"
    assert manifest["method_identity"] == report["provenance"]["driver_identity"]
    trace = json.loads((root / entry["evidence"]).read_text())
    agent = trace["driver_attempts"][0]["decision"]["evidence"]["agent"]
    assert agent["workflow"]["status"] == "completed"
    assert len(agent["workflow"]["stages"]) == 1
    assert len(agent["trajectory"]["turns"]) == 2
    assert _load_episode_cache(root, manifest, entry) is not None

    # Public Agent runs remain non-resumable, but the shared saved-record reader
    # must still bind the default graph's result to its recorded method identity.
    result_path = root / entry["result"]
    result = json.loads(result_path.read_text())
    result["evaluation"]["driver_identity"] = "another-method"
    result_path.write_text(json.dumps(result))
    assert _load_episode_cache(root, manifest, entry) is None


def test_direct_policy_still_runs_without_workflow_or_agent(tmp_path, monkeypatch):
    raw = _raw_config(tmp_path)
    raw["driver"] = {"type": "direct", "options": {}}
    raw["runtimes"] = {}

    def forbidden(*_args, **_kwargs):
        pytest.fail("Direct VLA must not construct an Agent or run a Workflow")

    monkeypatch.setattr(WorkflowExecutor, "run", forbidden)
    monkeypatch.setattr(runtime_resources, "_build_runtime", forbidden)

    result, identity, backend = _run(raw, horizon=2)

    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.terminal_reason == "policy_horizon_exhausted"
    assert result.policy_steps == 2
    assert len(backend.actions) == 3
    assert identity == {"driver": "direct"}
    assert all(
        attempt.decision.evidence["driver"] == "direct" for attempt in result.driver_attempts
    )
