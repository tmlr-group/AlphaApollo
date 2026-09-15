"""Prepared RoboCasa scenarios enter the real planner, not a LIBERO-shaped fixture.

The snapshot is constructed; these tests run preparation, loading, planning,
native-adapter contracts and evidence persistence without a model or MuJoCo.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics.backends import FakeBackend, RoboCasaBackend
from alphaapollo.common.execution.robotics.schemas import RobotAction, RobotObservation
from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.reasoning.robotics.manifests import (
    build_episode_evidence_payload,
    project_episode_evidence,
    robot_episode_fingerprint,
)
from alphaapollo.workflows._robotics.environment import _bind_robot_episode, _resolve_robot_horizon
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.data import InputDataError, load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan, run_robotics_evaluation
from tests.data_preprocess.robotics.test_prepare_robocasa import _ROBOCASA_SHA, _prepare
from tests.workflows.test_robotics_evaluation import _raw_config


def _prepared_config(tmp_path: Path):
    prepared = _prepare(tmp_path)
    raw = _raw_config(tmp_path)
    raw["dataset"] = {
        "path": str(prepared.public_splits["train"]),
        "format": "jsonl",
        "input_key": "statement",
        "id_key": "task_uid",
        "task_payload_path": str(prepared.private_splits["train"]),
        "task_payload_key": "env_payload",
        "task_payload_envelope": "robot_task",
    }
    raw["evaluation_profile"].update(
        profile_id="robocasa-scenario-test",
        benchmark="robocasa",
        benchmark_revision=_ROBOCASA_SHA,
        simulator_seed=42,
        simulator_seed_scope="episode",
        initial_state_selection="prepared_scenario",
        suites=[{"name": "atomic_seen", "task_count": 1, "policy_horizon": 150}],
    )
    raw["execution"]["coverage"]["suites"] = ["atomic_seen"]
    return parse_run_config(raw)


def test_prepared_scenarios_keep_task_group_and_match_environment_binding(tmp_path: Path) -> None:
    config = _prepared_config(tmp_path)
    inputs = load_prepared_inputs(config)
    # A scenario's instruction is allowed to name a different sampled object.
    second = inputs[1]
    inputs = (
        inputs[0],
        replace(
            second,
            problem="another sampled instruction",
            task_payload={**second.task_payload, "instruction": "another sampled instruction"},
        ),
    )
    plan = build_robotics_episode_plan(config, tuple(reversed(inputs)), driver_identity="test")
    assert [episode.rollout_index for episode in plan] == [0, 1]
    assert {episode.task_uid for episode in plan} == {"atomic_seen:0:CoffeeSetupMug"}
    assert [episode.initial_state_index for episode in plan] == [0, 0]
    assert [episode.reset_seed for episode in plan] == [42, 43]
    assert [episode.policy_horizon for episode in plan] == [120, 120]
    assert [episode.task.backend_metadata["layout_id"] for episode in plan] == [2, 1]
    assert [episode.task.instruction for episode in plan] == [
        inputs[0].problem,
        "another sampled instruction",
    ]
    assert robot_episode_fingerprint(plan[0].to_dict()) != robot_episode_fingerprint(
        plan[1].to_dict()
    )
    for item, spec in zip(inputs, plan, strict=True):
        backend = FakeBackend(initial_observation=RobotObservation(state={}))
        bound = _bind_robot_episode(
            SimpleNamespace(
                task_id=item.input_id,
                prompt=item.problem,
                task_payload=item.task_payload,
                metadata={},
            ),
            {},
            backend,
        )
        try:
            bound.reset()
            assert backend.reset_context.simulator_seed == spec.reset_seed
            assert backend.reset_context.initial_state_index == spec.initial_state_index
            assert _resolve_robot_horizon(item.task_payload, {}) == spec.policy_horizon
        finally:
            bound.close()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("simulator_seed", True, "simulator_seed"),
        ("max_episode_steps", 151, "ceiling"),
        ("scenario_generator_seed", 7, "scenario_generator_seed"),
        ("scenario_index", 3, "contiguous"),
        ("initial_state_index", 1, "not initial_state_index"),
        ("prediction_horizon", 1, "Profile-owned"),
    ],
)
def test_bad_scenario_is_rejected_before_resources(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    config = _prepared_config(tmp_path)
    inputs = load_prepared_inputs(config)
    item = inputs[1]
    payload = {
        **item.task_payload,
        "backend_metadata": {
            **item.task_payload["backend_metadata"],
            field: value,
        },
    }
    with pytest.raises(InputDataError, match=message):
        build_robotics_episode_plan(
            config,
            (inputs[0], replace(item, task_payload=payload)),
            driver_identity="test",
        )


def test_prepared_scenarios_reach_manifest_bound_evaluation(tmp_path: Path) -> None:
    config = _prepared_config(tmp_path)
    run_robotics_evaluation(config)
    payloads = [
        json.loads(path.read_text())
        for path in config.output.directory.glob("episodes/*/episode.json")
    ]
    assert len(payloads) == 2
    assert {p["episode"]["reset_seed"] for p in payloads} == {42, 43}
    assert {p["episode"]["policy_horizon"] for p in payloads} == {120}
    assert {p["result"]["validity"] for p in payloads} == {"VALID"}
    assert len({p["episode"]["task_uid"] for p in payloads}) == 1


@pytest.mark.parametrize("interactive", [False, True])
def test_robocasa_backend_executes_scenarios_through_controller(
    tmp_path: Path,
    interactive: bool,
) -> None:
    config = _prepared_config(tmp_path)
    plan = build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="test")
    seen = []

    class Environment:
        action_dim = 7

        def __init__(self, task, seed):
            self.task = task
            self.layout_id = task.backend_metadata["layout_id"]
            self.style_id = task.backend_metadata["style_id"]
            self.steps = 0
            seen.append(seed)

        def reset(self):
            return {}

        def step(self, _action):
            self.steps += 1
            return {}, 0.0, False, {}

        def _check_success(self):
            return self.steps == 2

        def get_ep_meta(self):
            return {"lang": self.task.instruction}

        def close(self):
            pass

    action = RobotAction(kind="continuous", arguments={"values": [0.0] * 7})

    class Direct:
        def decide(self, _request):
            return DriverDecision(actions=(action, action))

    class Interactive:
        def run_episode(self, interaction):
            interaction.execute_policy(action)
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    backend = RoboCasaBackend(environment_factory=Environment)
    try:
        for spec in plan:
            result = run_robot_episode(spec, Interactive() if interactive else Direct(), backend)
            assert result.validity is EpisodeValidity.VALID
            assert result.correct is True
            assert result.policy_steps == 1
            assert result.reset.info["initial_states_available"] == 1
            assert result.reset.info["seed_lifecycle"]["environment_reused"] is False
            payload = build_episode_evidence_payload(result, evaluator_identity="test")
            assert (
                project_episode_evidence(
                    payload,
                    expected_fingerprint=robot_episode_fingerprint(spec.to_dict()),
                )
                is not None
            )
        formal = run_robot_episode(
            replace(plan[0], formal_scope=True, requested_scope="formal"), Direct(), backend
        )
        assert formal.validity is not EpisodeValidity.VALID
        assert formal.policy_steps == 0
        assert "runtime_provenance" in formal.error
    finally:
        backend.close()
    assert seen == [42, 43, 42]
