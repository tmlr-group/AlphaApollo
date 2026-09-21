"""Storage ledger validation and structured JSON parsing; constructed fixtures."""

import pytest

from alphaapollo.reasoning.robotics import episode_validation as evidence_module


def _persisted_episode() -> dict[str, object]:
    return {
        "episode_id": "episode",
        "suite": "suite",
        "task_index": 0,
        "rollout_index": 0,
        "initial_state_index": 0,
        "prediction_horizon": 10,
        "policy_horizon": 5,
        "settling_steps": 1,
        "task": {"instruction": "pick up the block"},
    }


def _persisted_request() -> dict[str, object]:
    return {
        "episode_id": "episode",
        "instruction": "pick up the block",
        "suite": "suite",
        "task_index": 0,
        "rollout_index": 0,
        "initial_state_index": 0,
        "prediction_horizon": 10,
        "observation": {"state": [0.0]},
        "remaining_policy_steps": 5,
        "call_index": 0,
    }


def _persisted_action_attempts() -> list[dict[str, object]]:
    return [
        {"phase": "settling", "phase_index": 0, "consumed": True, "error": None},
        {"phase": "policy", "phase_index": 0, "consumed": True, "error": None},
        {"phase": "policy", "phase_index": 1, "consumed": True, "error": None},
    ]


def _interactive_driver_attempt() -> dict[str, object]:
    return {
        "request": _persisted_request(),
        "decision": {
            "actions": [],
            "stop_reason": "completed",
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            "evidence": {
                "execution_mode": "interactive",
                "action_attempt_start": 1,
                "action_attempt_end": 3,
                "trajectory": [{"role": "assistant", "content": "done"}],
            },
        },
        "executed_actions": 2,
        "discarded_actions": 0,
        "error": None,
    }


def test_interactive_driver_metrics_bind_empty_decision_to_action_ledger() -> None:
    assert evidence_module._driver_attempt_metrics(
        [_interactive_driver_attempt()],
        _persisted_episode(),
        _persisted_action_attempts(),
    ) == (1, 3, 4)


@pytest.mark.parametrize(
    ("mutation", "value"),
    [
        ("discarded_actions", -2),
        ("executed_actions", 1),
    ],
)
def test_interactive_driver_metrics_reject_inconsistent_ledger_claims(
    mutation: str,
    value: int,
) -> None:
    attempt = _interactive_driver_attempt()
    attempt[mutation] = value

    assert (
        evidence_module._driver_attempt_metrics(
            [attempt],
            _persisted_episode(),
            _persisted_action_attempts(),
        )
        is None
    )


def test_interactive_failure_counts_consumed_actions_from_the_ledger() -> None:
    attempt = _interactive_driver_attempt()
    attempt["executed_actions"] = 1
    attempt["error"] = "RuntimeError: backend call failed"
    decision = attempt["decision"]
    assert isinstance(decision, dict)
    evidence = decision["evidence"]
    assert isinstance(evidence, dict)
    evidence["action_attempt_end"] = 3
    action_attempts = _persisted_action_attempts()
    action_attempts[-1]["consumed"] = False
    action_attempts[-1]["phase_index"] = 1
    action_attempts[-1]["error"] = "RuntimeError: backend call failed"

    assert evidence_module._driver_attempt_metrics(
        [attempt],
        _persisted_episode(),
        action_attempts,
    ) == (1, 3, 4)


def test_pending_driver_metrics_keep_strict_chunk_accounting() -> None:
    attempt = {
        "request": _persisted_request(),
        "decision": {
            "actions": [{"action": 0}, {"action": 1}],
            "stop_reason": None,
            "usage": {},
            "evidence": {"driver": "direct"},
        },
        "executed_actions": 2,
        "discarded_actions": 0,
        "error": None,
    }
    assert evidence_module._driver_attempt_metrics(
        [attempt],
        _persisted_episode(),
        _persisted_action_attempts(),
    ) == (1, 0, 0)

    attempt["executed_actions"] = 3
    assert (
        evidence_module._driver_attempt_metrics(
            [attempt],
            _persisted_episode(),
            _persisted_action_attempts(),
        )
        is None
    )


def test_unhashable_attempt_enums_are_rejected_as_malformed_evidence() -> None:
    assert (
        evidence_module._action_attempt_metrics([{"phase": [], "consumed": True, "error": None}])
        is None
    )
    attempt = _interactive_driver_attempt()
    decision = attempt["decision"]
    assert isinstance(decision, dict)
    decision["stop_reason"] = []
    assert (
        evidence_module._driver_attempt_metrics(
            [attempt],
            _persisted_episode(),
            _persisted_action_attempts(),
        )
        is None
    )


def test_interactive_stop_cannot_claim_success_without_backend_evidence() -> None:
    attempt = _interactive_driver_attempt()
    result = {
        "validity": "VALID",
        "outcome": "SUCCESS",
        "terminal_reason": "task_success",
        "policy_steps": 2,
    }
    action = {"phase": "policy", "transition": {"success": True}}

    assert evidence_module._driver_stop_semantics_match(
        [attempt],
        result,
        episode=_persisted_episode(),
        actions=[action],
    )
    action["transition"]["success"] = False  # type: ignore[index]
    assert not evidence_module._driver_stop_semantics_match(
        [attempt],
        result,
        episode=_persisted_episode(),
        actions=[action],
    )


def test_audited_interactive_method_budget_is_a_valid_failure() -> None:
    attempt = _interactive_driver_attempt()
    decision = attempt["decision"]
    assert isinstance(decision, dict)
    decision["stop_reason"] = "method_budget_exhausted"
    result = {
        "validity": "VALID",
        "outcome": "FAILURE",
        "failure_stage": "driver",
        "terminal_reason": "driver_stop:method_budget_exhausted",
        "policy_steps": 2,
        "error": None,
    }

    assert evidence_module._driver_stop_semantics_match(
        [attempt],
        result,
        episode=_persisted_episode(),
        actions=[],
    )


@pytest.mark.parametrize("content", ['{"incomplete":', b"\xff", "null", "[]"])
def test_parse_returns_structured_rejection_for_invalid_document(content):
    rejected = evidence_module.parse_episode_evidence(content, expected_fingerprint="a" * 64)
    assert isinstance(rejected, evidence_module.EpisodeEvidenceRejection)
    assert rejected.code in {"invalid_json", "invalid_shape"}
    assert rejected.path == "$"


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("tamper", [True, False])
def test_robocasa_zero_settling_and_sampled_instruction_survive_split(success, tamper):
    """Constructed backend tests the #550 contract without requiring its harness."""
    from dataclasses import replace

    from alphaapollo.common.execution.robotics import RobotAction, RobotObservation, RobotTransition
    from alphaapollo.common.execution.robotics.backends import FakeBackend
    from alphaapollo.reasoning.robotics.controller import DriverDecision, run_robot_episode
    from alphaapollo.reasoning.robotics.manifests import (
        build_episode_evidence_payload,
        project_episode_result,
        robot_episode_fingerprint,
    )
    from tests.reasoning.robotics.test_manifests import _spec

    original = _spec()
    spec = replace(
        original,
        task=replace(original.task, benchmark="robocasa"),
        settling_steps=0,
        policy_horizon=1,
        prediction_horizon=1,
    )
    observation = RobotObservation(state={"instruction": "sampled public task"})
    backend = FakeBackend(
        initial_observation=observation,
        transitions=(
            RobotTransition(
                observation=observation,
                steps_used=1,
                success=success,
                terminated=success,
                truncated=not success,
                termination_reason="task_success" if success else "native_horizon",
            ),
        ),
    )

    class Driver:
        def decide(self, request):
            assert request.instruction == "sampled public task"
            return DriverDecision(
                actions=(RobotAction(kind="continuous", arguments={"values": [0.1]}),)
            )

    result = run_robot_episode(spec, Driver(), backend)
    assert result.correct is success, result.error
    payload = build_episode_evidence_payload(result, evaluator_identity="constructed")
    if tamper:
        payload["driver_attempts"][0]["request"]["instruction"] = spec.task.instruction
    projection = evidence_module.validate_episode_evidence(
        payload, expected_fingerprint=robot_episode_fingerprint(spec.to_dict())
    )
    if tamper:
        assert projection == evidence_module.EpisodeEvidenceRejection(
            "invalid_driver_ledger", "$.driver_attempts"
        )
    else:
        assert projection == project_episode_result(result)
