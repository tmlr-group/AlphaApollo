"""Official task streams retain sampled instructions in persisted evidence."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.tools.robotics.vla import VLAResult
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
from alphaapollo.reasoning.robotics.methods.direct import DirectEvaluationMethod
from tests.common.execution.robotics.test_robocasa_harness import (
    action,
    task,
)
from tests.common.execution.robotics.test_robocasa_harness import (
    backend as backend,
)
from tests.reasoning.robotics.test_manifests import _spec


@pytest.mark.parametrize("tamper", [False, True])
def test_official_zero_settling_evidence_binds_reset_instruction(backend, tamper, monkeypatch):
    from alphaapollo.common.execution.robotics import RobotActionCapabilities
    from alphaapollo.common.generation.vla.adapters.robocasa_openpi import (
        ROBOCASA_OPENPI_ACTION_LAYOUT,
    )

    value, wrappers, _ = backend
    # This fixture tests persistence, not a live composite controller.
    monkeypatch.setattr(
        value,
        "action_capabilities",
        lambda: RobotActionCapabilities(native_layout=ROBOCASA_OPENPI_ACTION_LAYOUT),
    )
    spec = replace(
        _spec(),
        task=task(),
        settling_steps=0,
        settling_action=action(),
        policy_horizon=4,
        prediction_horizon=1,
    )

    class Policy:
        action_layout = ROBOCASA_OPENPI_ACTION_LAYOUT

        def infer(self, *, observation, prompt):
            assert prompt == wrappers[0].observation()["annotation.human.task_description"]
            return VLAResult((action(),), provider="constructed-official-stream")

    result = run_robot_episode(spec, DirectEvaluationMethod(Policy()), value)
    assert result.correct is True, result.error
    payload = build_episode_evidence_payload(result, evaluator_identity="constructed")
    if tamper:
        payload["driver_attempts"][0]["request"]["instruction"] = spec.task.instruction
    projected = project_episode_evidence(
        payload, expected_fingerprint=robot_episode_fingerprint(spec.to_dict())
    )
    assert projected == (None if tamper else project_episode_result(result))


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("early", [False, True])
def test_native_horizon_is_scored_only_at_the_declared_budget(backend, interactive, early):
    value, wrappers, _ = backend
    spec = replace(
        _spec(),
        task=task(),
        settling_steps=0,
        settling_action=action(),
        policy_horizon=5 if early else 4,
        prediction_horizon=1,
    )

    class Direct:
        def decide(self, request):
            wrappers[0].successes = set()
            return DriverDecision(actions=(action(),))

    class Interactive:
        def run_episode(self, interaction):
            wrappers[0].successes = set()
            while not value.truncated:
                interaction.execute_policy(action())
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    result = run_robot_episode(spec, Interactive() if interactive else Direct(), value)
    assert result.policy_steps == 4
    if early:
        assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    else:
        assert result.validity is EpisodeValidity.VALID, result.error
        assert result.correct is False
        assert result.terminal_reason == "policy_horizon_exhausted"
        payload = build_episode_evidence_payload(result, evaluator_identity="constructed")
        projected = project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(spec.to_dict())
        )
        assert projected == project_episode_result(result)
