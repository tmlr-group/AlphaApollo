"""Recovery preset through the real Workflow, Runtime, tools, and controller.

The generation and simulator responses are constructed fixtures. These checks
establish causal wiring and accounting, not a model's ability to diagnose a scene.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import alphaapollo.workflows._resources.lifecycle as lifecycle_resources
import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.methods as robot_methods
from alphaapollo.common.execution.robotics import RobotObservation, RobotTransition
from alphaapollo.common.generation import ToolCall
from alphaapollo.reasoning.robotics import EpisodeOutcome, EpisodeValidity, run_robot_episode
from alphaapollo.reasoning.runtime.evidence import json_value
from alphaapollo.workflows._robotics import resources as resources_module
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from tests.reasoning.robotics.methods.test_workflow_session import _Adapter, _Backend
from tests.reasoning.robotics.test_controller import _spec
from tests.workflows.test_robotics_workflow import _evidence
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config

_PRESETS = Path(__file__).resolve().parents[2] / "alphaapollo/configs/robotics/preset"
_DIAGNOSIS = "The gripper may be closed too early; test opening it while lifting 2 cm."
_REVISION_MARKER = "Executable correction: "
_ACTOR_CLAIM = "The object was certainly recovered."


def _messages(request):
    return "\n".join(
        message["content"]
        if isinstance(message["content"], str)
        else "\n".join(block.get("text", "") for block in message["content"])
        for message in request.messages
    )


def _history(request):
    text = _messages(request)
    key = text.index('"execution_facts"')
    start = text.rfind("{", 0, key)
    return json.JSONDecoder().raw_decode(text[start:])[0]


def _observation():
    return RobotObservation(
        state={
            "robot0_eef_pos": [0.0, 0.0, 0.2],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
            "robot0_gripper_qpos": [0.02, -0.02],
            "private_simulator_state": "must-not-reach-the-model",
        }
    )


def _recovery_run(
    tmp_path,
    monkeypatch,
    *,
    horizon=10,
    success_after=None,
    stale=False,
    independent_verifier=True,
    finish_only=False,
    method_budget=40,
):
    raw = _workflow_raw_config(tmp_path)
    runtime = raw["runtimes"]["executor"]
    runtime["options"].update(backend={"type": "fake", "options": {}}, tools=[], max_turns=8)
    raw["runtimes"] = {"robot_agent": runtime, "judge_runtime": runtime}
    raw["verifiers"] = {
        "phase_reviewer": {
            "type": "agent",
            "options": {"runtime": "judge_runtime", "stop_review": True},
        }
    }
    raw["driver"]["options"].update(max_turns=method_budget, max_vla_actions=1)
    preset = "plan_execute_review" if independent_verifier else "plan_execute_self_revise"
    if not independent_verifier:
        raw["verifiers"] = {}
        raw["runtimes"].pop("judge_runtime")
    raw["workflow"] = yaml.safe_load((_PRESETS / f"{preset}.yaml").read_text())
    # Keep the packaged graph bound for the empty-phase budget regression.
    # Two phases suffice for the focused repair and re-verification checks.
    for edge in raw["workflow"]["transitions"]:
        if "max_iterations" in edge and not finish_only:
            edge["max_iterations"] = 1
    prompts = {role["system_prompt"]: role["id"] for role in raw["workflow"]["roles"]}
    requests = {role: [] for role in prompts.values()}
    generated_calls = []
    corrections = []
    original = runtime_resources._FakeBackend._generate_one

    def generate(backend, request):
        response = original(backend, request)
        role = prompts[request.messages[0]["content"]]
        requests[role].append(request)
        text = _messages(request)
        if role == "reviewer":
            content = json.dumps(
                {
                    "verdict": "pass" if finish_only else "fail",
                    "feedback": "Inspect the diagnosis before selecting a correction.",
                    "details": {
                        "stop_reason": "unrecoverable" if finish_only else "continue",
                        "diagnosis": _DIAGNOSIS,
                    },
                }
            )
        elif role == "reviser":
            # The diagnostic detail must survive the shared feedback template;
            # emitting a different action depends on receiving that information.
            assert (_DIAGNOSIS if independent_verifier else _ACTOR_CLAIM) in text
            correction = {
                "position": [0.0, 0.0, 0.22],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "gripper_closed": False,
                "steps": 2,
                "episode_steps_used": 0 if stale else 1,
                "reason": "Test the reviewer's gripper obstruction hypothesis.",
            }
            corrections.append(correction)
            content = _REVISION_MARKER + json.dumps(correction)
        elif role == "executor":
            turn = len(requests[role])
            if finish_only:
                tool, arguments = "finish", {"status": "failure", "summary": _ACTOR_CLAIM}
            elif turn in {1, 4}:
                tool, arguments = "vla_act", {"instruction": "do task", "max_actions": 1}
            elif turn == 3:
                # Execute what the reviser actually supplied, not a second copy
                # of the expected arguments embedded in this executor fixture.
                start = text.rindex(_REVISION_MARKER) + len(_REVISION_MARKER)
                arguments = json.JSONDecoder().raw_decode(text[start:])[0]
                tool = "control_arm"
            else:
                tool, arguments = "finish", {"status": "failure", "summary": _ACTOR_CLAIM}
            generated_calls.append((tool, arguments))
            return replace(
                response,
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    ToolCall(id=f"call-{turn}", name=tool, arguments=json.dumps(arguments)),
                ),
            )
        else:
            content = "Run one VLA phase and inspect the environment's measured state."
        return replace(response, content=content, finish_reason="stop", tool_calls=())

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    config = parse_robotics_run_config(raw)
    verifier_specs = resources_module._resolve_composition_config(config)[1]
    adapter = _Adapter()
    infer = adapter.infer

    def infer_native_chunk(**kwargs):
        result = infer(**kwargs)
        return replace(result, actions=result.actions * 5)

    adapter.infer = infer_native_chunk
    adapter.quarantine = lambda _error: None
    owned = []
    method, _ = robot_methods._build_robotics_workflow_method(
        config,
        spec=robot_methods._validate_robotics_workflow_options(config, verifier_specs),
        verifier_specs=verifier_specs,
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        root=tmp_path,
        owned=owned,
    )
    # The first native step settles the environment and is outside policy budget.
    end = success_after + 1 if success_after is not None else horizon + 1
    backend = _Backend(
        initial_observation=_observation(),
        transitions=tuple(
            RobotTransition(
                observation=_observation(),
                steps_used=index,
                terminated=success_after is not None and index == end,
                truncated=False,
                success=True if success_after is not None and index == end else None,
                termination_reason="task_success"
                if success_after is not None and index == end
                else None,
            )
            for index in range(1, end + 1)
        ),
    )
    try:
        result = run_robot_episode(
            _spec(prediction_horizon=10, replan_steps=5, policy_horizon=horizon), method, backend
        )
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID, result.error
    return result, backend, requests, generated_calls, corrections


def test_diagnosis_changes_native_actions_and_is_reverified_on_same_episode(tmp_path, monkeypatch):
    result, backend, requests, generated, corrections = _recovery_run(tmp_path, monkeypatch)
    assert backend.reset_calls == 1
    assert result.policy_steps == 4  # VLA + two correction steps + resumed VLA.
    assert result.outcome is EpisodeOutcome.FAILURE  # A model claim cannot certify success.
    assert len(requests["reviewer"]) == 2
    assert len(requests["reviser"]) == 1
    assert [tool for tool, _ in generated] == [
        "vla_act",
        "finish",
        "control_arm",
        "vla_act",
        "finish",
    ]
    assert generated[2][1] == corrections[0]
    assert [action.kind for action in backend.actions] == [
        "settle",
        "continuous",
        "eef_pose",
        "eef_pose",
        "continuous",
    ]
    assert json_value(backend.actions[2].arguments) == {
        key: corrections[0][key] for key in ("position", "quaternion_xyzw", "gripper_closed")
    }
    stages = _evidence(result)["workflow"]["stages"]
    assert [stage["step_id"] for stage in stages][:6] == [
        "plan",
        "execute",
        "review",
        "revise",
        "execute",
        "review",
    ]
    assert _DIAGNOSIS in _messages(requests["reviser"][0])
    control_schema = next(
        tool for tool in requests["executor"][0].tools if tool["function"]["name"] == "control_arm"
    )
    for role in ("planner", "reviewer", "reviser"):
        request = requests[role][0]
        assert not request.tools
        reference = _messages(request).split("Recovery tool reference for planning only;", 1)[1]
        advertised = json.JSONDecoder().raw_decode(reference.split("\n", 1)[1])[0]
        assert advertised == [control_schema]
    assert "must-not-reach-the-model" not in "".join(
        _messages(request) for role_requests in requests.values() for request in role_requests
    )

    history = _history(requests["reviewer"][1])
    facts = history["execution_facts"]
    correction = next(fact for fact in facts if fact["tool_id"] == "control_arm")
    assert correction["policy_steps_before"] == 1
    assert correction["policy_steps_after"] == 3
    assert correction["requested_arguments"]["gripper_closed"] is False
    assert "reason" not in correction["requested_arguments"]
    assert _ACTOR_CLAIM not in json.dumps(facts)
    assert any(
        report["text"] == _ACTOR_CLAIM and report["unverified"] is True
        for report in history["model_reports"]
    )


@pytest.mark.parametrize("stop", ["oracle", "policy_budget"])
def test_recovery_actions_obey_hard_episode_stop_before_vla_or_reverification(
    tmp_path, monkeypatch, stop
):
    result, backend, requests, generated, _ = _recovery_run(
        tmp_path,
        monkeypatch,
        horizon=10 if stop == "oracle" else 3,
        success_after=3 if stop == "oracle" else None,
    )
    assert result.policy_steps == 3
    assert result.outcome is (
        EpisodeOutcome.SUCCESS if stop == "oracle" else EpisodeOutcome.FAILURE
    )
    assert backend.reset_calls == 1
    assert len(requests["reviewer"]) == 1
    assert len(requests["reviser"]) == 1
    assert [tool for tool, _ in generated] == ["vla_act", "finish", "control_arm"]
    assert [stage["step_id"] for stage in _evidence(result)["workflow"]["stages"]] == [
        "plan",
        "execute",
        "review",
        "revise",
        "execute",
    ]


def test_stale_correction_is_rejected_and_history_does_not_invent_execution(tmp_path, monkeypatch):
    result, backend, requests, _, _ = _recovery_run(tmp_path, monkeypatch, stale=True)
    assert result.policy_steps == 2
    assert [action.kind for action in backend.actions] == ["settle", "continuous", "continuous"]
    history = _history(requests["reviewer"][1])
    correction = next(
        fact for fact in history["execution_facts"] if fact["tool_id"] == "control_arm"
    )
    assert correction["policy_steps_before"] == correction["policy_steps_after"] == 1
    assert "stale episode_steps_used" in json.dumps(correction["tool_result"])
    assert _ACTOR_CLAIM not in json.dumps(history["execution_facts"])
    assert any(report["text"] == _ACTOR_CLAIM for report in history["model_reports"])


def test_without_independent_verifier_preserves_recovery_tools_and_physical_budget(
    tmp_path, monkeypatch
):
    runs = []
    for enabled in (False, True):
        root = tmp_path / str(enabled)
        root.mkdir()
        with monkeypatch.context() as scoped:
            runs.append(_recovery_run(root, scoped, independent_verifier=enabled))
    off, on = runs
    assert off[0].spec.policy_horizon == on[0].spec.policy_horizon
    assert off[0].policy_steps == on[0].policy_steps == 4
    assert [action.kind for action in off[1].actions] == [action.kind for action in on[1].actions]
    assert off[3] == on[3]
    assert "reviewer" not in off[2]
    assert len(on[2]["reviewer"]) == 2
    for run in runs:
        executor = run[2]["executor"][0]
        assert {tool["function"]["name"] for tool in executor.tools} == {
            "control_arm",
            "vla_act",
            "finish",
        }
        assert not run[2]["reviser"][0].tools


@pytest.mark.parametrize("independent_verifier", [False, True])
def test_empty_phases_hit_shared_budget_before_graph_safeguard(
    tmp_path, monkeypatch, independent_verifier
):
    result, backend, requests, generated, _ = _recovery_run(
        tmp_path,
        monkeypatch,
        independent_verifier=independent_verifier,
        finish_only=True,
        method_budget=200,
    )
    assert result.terminal_reason == "driver_stop:method_budget_exhausted"
    assert result.policy_steps == 0
    assert [action.kind for action in backend.actions] == ["settle"]
    assert all(tool == "finish" for tool, _ in generated)
    assert not requests["budget_summary"]
    assert sum(map(len, requests.values())) == 200
    evidence = _evidence(result)
    assert evidence["method_budget"] == {
        "kind": "environment_turns",
        "limit": 200,
        "used": 200,
        "exhausted": True,
    }
    assert evidence["workflow"]["status"] == "incomplete"
    if independent_verifier:
        verifications = evidence["workflow"]["verifications"]
        assert len(verifications) > 1
        for verification in verifications:
            output = verification["output"]
            assert output["verdict"] == "fail"
            assert output["details"]["robotics_stop"]["raw_verdict"] == "pass"
            assert (
                output["details"]["robotics_stop"]["guard"]["reason"] == "model_only_stop_disabled"
            )
