"""RoboCasa recipe, stream planning, and controller contracts using constructed fixtures.

These CPU-only fixtures do not verify simulator assets or a live policy server.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotObservation,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.sources import VERSIONS
from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.workflows.config import ConfigError, compose_config_mapping, parse_run_config
from alphaapollo.workflows.data import InputDataError, WorkflowInput
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.robotics import build_robotics_episode_plan, run_robotics_evaluation
from tests.workflows.test_robotics_evaluation import _raw_config

_ROBOCASA_SHA = VERSIONS["robocasa"]
_ROBOSUITE_SHA = VERSIONS["robosuite"]


def _config(tmp_path):
    raw = _raw_config(tmp_path)
    raw["evaluation_profile"].update(
        profile_id="robocasa-stream-test",
        benchmark="robocasa",
        benchmark_revision=_ROBOCASA_SHA,
        simulator_seed=7,
        simulator_seed_scope="task_environment",
        settling_steps=0,
        initial_state_selection="task_stream",
        prediction_horizon=50,
        replan_steps=5,
        suites=[{"name": "atomic_seen", "task_count": 1, "policy_horizon": 150}],
    )
    raw["driver"]["options"]["actions"] = raw["driver"]["options"]["actions"][:1] * 50
    raw["execution"].update(resume=False)
    raw["execution"]["coverage"]["suites"] = ["atomic_seen"]
    options = raw["environment"]["options"]["backend"]["options"]
    options["initial_observation"]["state"]["instruction"] = "put the sampled mug away"
    for transition in options["transitions"]:
        transition["observation"]["state"]["instruction"] = "put the sampled mug away"
    return parse_run_config(raw)


def _input(**metadata):
    return WorkflowInput(
        input_id="atomic_seen:CoffeeSetupMug",
        problem="CoffeeSetupMug",
        task_payload={
            "instruction": "CoffeeSetupMug",
            "benchmark": "robocasa",
            "environment_version": f"robocasa-{_ROBOCASA_SHA}+robosuite-{_ROBOSUITE_SHA}",
            "backend_metadata": {
                "suite": "atomic_seen",
                "task_index": 0,
                "task_order_index": 0,
                "task_name": "CoffeeSetupMug",
                "protocol": "openpi",
                "split": "pretrain",
                "source_revision": _ROBOCASA_SHA,
                "robosuite_revision": _ROBOSUITE_SHA,
                "action_format": "robocasa365_12d",
                "max_episode_steps": 120,
                **metadata,
            },
        },
    )


def test_task_row_expands_to_one_seeded_stream(tmp_path):
    plan = build_robotics_episode_plan(_config(tmp_path), (_input(),), driver_identity="test")
    assert [episode.rollout_index for episode in plan] == [0, 1]
    assert [episode.initial_state_index for episode in plan] == [0, 1]
    assert [episode.reset_seed for episode in plan] == [7, 7]
    assert [episode.policy_horizon for episode in plan] == [120, 120]
    assert all(episode.replan_steps == 5 and episode.settling_steps == 0 for episode in plan)


@pytest.mark.parametrize(
    "metadata", [{"layout_id": 2}, {"scenario_index": 0}, {"simulator_seed": 42}]
)
def test_legacy_scenes_require_regeneration(tmp_path, metadata):
    with pytest.raises(InputDataError, match="regenerate legacy"):
        build_robotics_episode_plan(
            _config(tmp_path), (_input(**metadata),), driver_identity="test"
        )


def test_stream_reaches_manifest_bound_evaluation(tmp_path):
    config = _config(tmp_path)
    run_robotics_evaluation(config, inputs=(_input(),))
    payloads = [
        json.loads(path.read_text())
        for path in config.output.directory.glob("episodes/*/episode.json")
    ]
    assert len(payloads) == 2
    assert {payload["episode"]["reset_seed"] for payload in payloads} == {7}
    assert {payload["result"]["validity"] for payload in payloads} == {"VALID"}


@pytest.mark.parametrize("interactive", [False, True])
def test_controller_uses_sampled_instruction_and_stops_on_first_action_success(
    tmp_path, interactive
):
    spec = build_robotics_episode_plan(_config(tmp_path), (_input(),), driver_identity="test")[0]
    sampled = "put the sampled mug away"
    observation = RobotObservation(state={"instruction": sampled})
    backend = FakeBackend(
        initial_observation=observation,
        transitions=(
            RobotTransition(
                observation=observation,
                steps_used=1,
                terminated=True,
                truncated=False,
                success=True,
                termination_reason="task_success",
            ),
        ),
    )
    action = RobotAction(kind="continuous", arguments={"values": [0.0] * 12})
    seen = []

    class Direct:
        def decide(self, request):
            seen.append(request.instruction)
            return DriverDecision(actions=(action,) * 50)

    class Interactive:
        def run_episode(self, interaction):
            seen.append(interaction.task.instruction)
            interaction.execute_policy(action)
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    try:
        result = run_robot_episode(spec, Interactive() if interactive else Direct(), backend)
        assert result.validity is EpisodeValidity.VALID
        assert result.correct is True
        assert result.policy_steps == 1
        assert seen == [sampled]
    finally:
        backend.close()


def test_missing_sampled_instruction_is_protocol_invalid(tmp_path):
    spec = build_robotics_episode_plan(_config(tmp_path), (_input(),), driver_identity="test")[0]
    backend = FakeBackend(initial_observation=RobotObservation(state={}))
    try:
        result = run_robot_episode(spec, SimpleNamespace(decide=lambda request: None), backend)
        assert result.validity is not EpisodeValidity.VALID
        assert result.policy_steps == 0
        assert "actual public instruction" in result.error
    finally:
        backend.close()


def test_stream_disallows_resume(tmp_path):
    with pytest.raises(ConfigError, match="task_stream cannot resume"):
        run_robotics_evaluation(_config(tmp_path), inputs=(_input(),), resume=True)


def test_robocasa_v24_recipe_binds_four_tools_depth_and_native_profile(monkeypatch):
    for name in (
        "ALPHAAPOLLO_ROBOCASA_DATASET",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR",
    ):
        monkeypatch.setenv(name, "/tmp/robocasa-config-test")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_BASE_URL", "http://127.0.0.1:8101/v1")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "qwen-test")
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_CKPT_IDENTITY", "robocasa-test-checkpoint")
    monkeypatch.setenv("ALPHAAPOLLO_SAM3_ENDPOINT", "http://127.0.0.1:8503/mcp")
    path = (
        Path(__file__).parents[2]
        / "examples/robotics/configs/runs/robocasa365_openpi_pi05_v24.yaml"
    )
    raw = compose_config_mapping(path)
    validate_composition_config(parse_run_config(raw))
    backend = raw["environment"]["options"]["backend"]
    assert backend["type"] == "robocasa"
    assert backend["options"]["enable_depth"] is True
    agent = raw["runtimes"]["robot_agent"]["options"]
    assert agent["tools"] == ["vla_act", "view_env_state", "segment", "detect_objects"]
    assert agent["max_turns"] == 60
    assert agent["image_history_messages"] == 2
    assert not agent["sampling"].get("provider_options")
    assert raw["driver"]["options"]["max_vla_actions"] == 100
    assert raw["evaluation_profile"]["benchmark"] == "robocasa"
    assert raw["execution"]["coverage"] == {
        "suites": ["atomic_seen", "composite_seen", "composite_unseen"],
        "tasks": "all",
        "rollouts": "all",
    }
