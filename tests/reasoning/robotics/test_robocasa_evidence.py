"""Official task streams retain sampled instructions in persisted evidence."""

from dataclasses import replace

import pytest

from alphaapollo.common.execution.tools.robotics.vla import VLAResult
from alphaapollo.reasoning.robotics.controller import run_robot_episode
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
def test_official_zero_settling_evidence_binds_reset_instruction(backend, tamper):
    value, wrappers, _ = backend
    spec = replace(
        _spec(),
        task=task(),
        settling_steps=0,
        settling_action=action(),
        policy_horizon=4,
        prediction_horizon=1,
    )

    class Policy:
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
