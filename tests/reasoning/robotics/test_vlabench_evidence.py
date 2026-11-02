"""Native VLABench terminations remain measurable in both controller paths."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.reasoning.robotics.manifests import (
    build_episode_evidence_payload,
    project_episode_evidence,
    project_episode_result,
    robot_episode_fingerprint,
)
from tests.common.execution.robotics.test_vlabench_harness import action, task
from tests.common.execution.robotics.test_vlabench_harness import backend as backend
from tests.reasoning.robotics.test_manifests import _spec


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize(
    "ending", ["horizon", "early_horizon", "native_last", "success", "obsolete_failure"]
)
def test_native_termination_is_scored_and_persisted(backend, monkeypatch, interactive, ending):
    value, envs, _ = backend
    spec = replace(
        _spec(),
        task=task(),
        settling_steps=0,
        settling_action=action(),
        simulator_seed_scope="episode",
        prediction_horizon=1,
        policy_horizon=4 if ending == "early_horizon" else 3,
    )

    def configure():
        envs[0].last = ending in {"native_last", "obsolete_failure"}
        envs[0].succeed = ending == "success"

    if ending == "obsolete_failure":
        execute = value.execute

        def legacy_execute(action):
            transition = execute(action)
            changes = {
                "terminated": False,
                "truncated": True,
                "success": False,
                "termination_reason": "environment_last_without_success",
            }
            value._state = replace(value._state, **changes)
            return replace(transition, info=transition.to_dict()["info"], **changes)

        monkeypatch.setattr(value, "execute", legacy_execute)

    class Direct:
        def decide(self, request):
            configure()
            return DriverDecision(actions=(action(),))

    class Interactive:
        def run_episode(self, interaction):
            configure()
            while not value.status().done:
                interaction.execute_policy(action())
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    result = run_robot_episode(spec, Interactive() if interactive else Direct(), value)
    assert result.policy_steps == (
        1 if ending in {"native_last", "success", "obsolete_failure"} else 3
    )
    if ending in {"early_horizon", "obsolete_failure"}:
        assert result.validity is EpisodeValidity.PROTOCOL_INVALID, result.error
        return
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.correct is (ending in {"success", "native_last"})
    assert (
        result.terminal_reason
        == {
            "horizon": "policy_horizon_exhausted",
            "native_last": "task_success",
            "success": "task_success",
        }[ending]
    )
    payload = build_episode_evidence_payload(result, evaluator_identity="constructed")
    for attempt in payload["driver_attempts"]:
        proprio = attempt["request"]["observation"]["proprioception"]
        assert proprio["gripper_closed"] is False
        assert "gripper_joint_positions_m" not in proprio
    assert project_episode_evidence(
        payload, expected_fingerprint=robot_episode_fingerprint(spec.to_dict())
    ) == project_episode_result(result)
