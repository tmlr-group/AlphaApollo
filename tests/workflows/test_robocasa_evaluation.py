"""Constructed task rows exercise OpenPI stream planning and controller boundaries.

These CPU-only fixtures do not verify simulator assets or a live policy server.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotObservation,
    RobotTransition,
)
from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.workflows._robotics import run as run_module
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.data import InputDataError, WorkflowInput
from alphaapollo.workflows.robotics import build_robotics_episode_plan, run_robotics_evaluation
from tests.workflows.test_robotics_evaluation import _raw_config

_ROBOCASA_SHA = "b4684e6ee37d377cc392e98302a6b916d588b415"
_ROBOSUITE_SHA = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"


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


def test_task_shard_rejects_partial_stream_before_resource_acquisition(tmp_path, monkeypatch):
    config = _config(tmp_path)
    inputs = (_input(),)
    plan = build_robotics_episode_plan(config, inputs, driver_identity="pending")

    def unexpected(*args, **kwargs):
        pytest.fail("a partial task stream must fail before resource acquisition")

    monkeypatch.setattr(run_module, "compose_robotics_evaluation_resources", unexpected)
    with pytest.raises(ConfigError, match="complete task groups"):
        run_module._run_robotics_evaluation_replica(
            config,
            inputs=inputs,
            selection=(plan[1].episode_id,),
        )


def test_task_shard_keeps_parent_plan_and_global_episode_positions(tmp_path):
    config = _config(tmp_path)
    profile = config.evaluation_profile
    profile = replace(profile, suites=(replace(profile.suites[0], task_count=2),))
    config = replace(config, evaluation_profile=profile)
    second = replace(_input(task_index=1, task_name="CoffeeServeMug"), input_id="second")
    inputs = (_input(), second)
    plan = build_robotics_episode_plan(config, inputs, driver_identity="pending")
    run_module._run_robotics_evaluation_replica(
        config,
        inputs=inputs,
        selection=tuple(spec.episode_id for spec in plan[2:]),
    )
    sidecar = json.loads((config.output.directory / "plan.json").read_text())
    assert len(sidecar["episodes"]) == 4
    records = [
        json.loads(path.read_text())
        for path in config.output.directory.glob("episodes/*/result.json")
    ]
    assert {record["problem_index"] for record in records} == {2, 3}
    assert {record["problem_id"] for record in records} == {spec.episode_id for spec in plan[2:]}
