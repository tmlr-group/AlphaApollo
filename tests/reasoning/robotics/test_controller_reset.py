from __future__ import annotations

import pytest

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.reasoning.robotics import (
    ActionPhase,
    DriverDecision,
    DriverStopReason,
    EpisodeFailureStage,
    EpisodeValidity,
    run_robot_episode,
)
from tests.reasoning.robotics._controller_fixtures import (
    _action,
    _Driver,
    _formal_reset_info,
    _observation,
    _spec,
    _transition,
)


@pytest.mark.parametrize(
    ("error_type", "validity"),
    [
        (RobotEvidenceError, EpisodeValidity.EVIDENCE_INVALID),
        (RobotProtocolError, EpisodeValidity.PROTOCOL_INVALID),
        (RuntimeError, EpisodeValidity.SYSTEM_INVALID),
    ],
)
def test_post_reset_failure_retains_reset_and_never_calls_driver(
    error_type: type[Exception], validity: EpisodeValidity
) -> None:
    class FailingObservationBackend(FakeBackend):
        def observe(self) -> RobotObservation:
            raise error_type("observation unavailable")

    driver = _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED))
    result = run_robot_episode(
        _spec(), driver, FailingObservationBackend(initial_observation=_observation())
    )

    assert result.validity is validity
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.reset is not None
    assert result.correct is None
    assert result.actions == result.action_attempts == result.driver_attempts == ()
    assert driver.calls == 0


def test_settling_failure_retains_consumed_step_without_counting_it_as_policy() -> None:
    class ConsumeThenFailBackend(FakeBackend):
        def execute(self, action: RobotAction) -> RobotTransition:
            super().execute(action)
            raise RuntimeError("settling failed after moving")

    backend = ConsumeThenFailBackend(
        initial_observation=_observation(), transitions=(_transition(1),)
    )
    driver = _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED))
    result = run_robot_episode(_spec(), driver, backend)

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.failure_stage is EpisodeFailureStage.SETTLING
    assert result.reset is not None
    assert result.actions == result.driver_attempts == ()
    assert len(result.action_attempts) == 1
    attempt = result.action_attempts[0]
    assert attempt.phase is ActionPhase.SETTLING
    assert (attempt.phase_index, attempt.steps_before, attempt.steps_after) == (0, 0, 1)
    assert attempt.consumed is True
    assert attempt.transition is None
    assert attempt.error == "RuntimeError: settling failed after moving"
    assert result.policy_steps == 0
    assert driver.calls == 0


def test_terminal_settling_is_protocol_invalid() -> None:
    backend = FakeBackend(
        initial_observation=_observation(), transitions=(_transition(1, success=True),)
    )
    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(actions=(_action("a"), _action("b")))),
        backend,
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.SETTLING
    assert result.reset is not None


def test_complete_formal_reset_evidence_is_preserved() -> None:
    spec = _spec(formal_scope=True, requested_scope="formal")
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1),),
        reset_info=_formal_reset_info(spec),
    )

    result = run_robot_episode(
        spec,
        _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED)),
        backend,
    )

    assert result.validity is EpisodeValidity.VALID
    assert result.reset is not None
    assert result.reset.info["reset_context"]["episode_id"] == spec.episode_id


def test_missing_formal_reset_provenance_is_evidence_invalid() -> None:
    spec = _spec(formal_scope=True, requested_scope="formal")
    info = _formal_reset_info(spec)
    del info["runtime_provenance"]
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1),),
        reset_info=info,
    )

    result = run_robot_episode(
        spec,
        _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED)),
        backend,
    )

    assert result.validity is EpisodeValidity.EVIDENCE_INVALID
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.correct is None
    assert result.reset is not None
    assert "runtime_provenance" in (result.error or "")


def test_mismatched_formal_reset_context_is_evidence_invalid() -> None:
    spec = _spec(formal_scope=True, requested_scope="formal")
    info = _formal_reset_info(spec)
    info["reset_context"] = {
        "episode_id": "different-episode",
        "initial_state_index": spec.initial_state_index,
        "simulator_seed": spec.reset_seed,
    }
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1),),
        reset_info=info,
    )

    result = run_robot_episode(
        spec,
        _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED)),
        backend,
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.reset is not None
    assert "reset_context" in (result.error or "")


def test_wrong_formal_seed_scope_is_protocol_invalid() -> None:
    spec = _spec(formal_scope=True, requested_scope="formal")
    info = _formal_reset_info(spec)
    lifecycle = dict(info["seed_lifecycle"])  # type: ignore[arg-type]
    lifecycle["seed_scope"] = "episode"
    info["seed_lifecycle"] = lifecycle
    environment = dict(info["environment"])  # type: ignore[arg-type]
    environment["seed_lifecycle"] = lifecycle
    info["environment"] = environment
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1),),
        reset_info=info,
    )

    result = run_robot_episode(
        spec,
        _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED)),
        backend,
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert "seed_scope" in (result.error or "")


def test_reseeding_a_later_formal_rollout_is_protocol_invalid() -> None:
    spec = _spec(
        formal_scope=True,
        requested_scope="formal",
        rollout_index=1,
        initial_state_index=1,
    )
    info = _formal_reset_info(spec)
    lifecycle = dict(info["seed_lifecycle"])  # type: ignore[arg-type]
    lifecycle.update(simulator_seed_applied=True, environment_reused=False)
    info["seed_lifecycle"] = lifecycle
    environment = dict(info["environment"])  # type: ignore[arg-type]
    environment["seed_lifecycle"] = lifecycle
    info["environment"] = environment
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1),),
        reset_info=info,
    )

    result = run_robot_episode(
        spec,
        _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED)),
        backend,
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert "rollout 0" in (result.error or "")


def test_malformed_reset_result_is_protocol_invalid() -> None:
    class _BadResetBackend:
        steps_used = 0
        terminated = False
        truncated = False
        success = None
        termination_reason = None

        def reset(self, _task: object, _context: object) -> object:
            return object()

        def observe(self) -> RobotObservation:
            return _observation()

        def execute(self, _action: object) -> RobotTransition:
            raise AssertionError("must not execute")

        def close(self) -> None:
            return None

    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(actions=(_action("a"), _action("b")))),
        _BadResetBackend(),  # type: ignore[arg-type]
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.reset is None
