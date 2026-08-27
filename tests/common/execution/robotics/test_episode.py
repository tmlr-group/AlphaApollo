from __future__ import annotations

from dataclasses import replace

from alphaapollo.common.execution.robotics import (
    DriverDecision,
    DriverStopReason,
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeSpec,
    EpisodeValidity,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
    run_robot_episode,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend


def _observation(step: int = 0) -> RobotObservation:
    return RobotObservation(state={"step": step})


def _transition(step: int, *, success: bool | None = None) -> RobotTransition:
    done = success is not None
    return RobotTransition(
        observation=_observation(step),
        steps_used=step,
        terminated=done,
        truncated=False,
        success=success,
        termination_reason="task_success" if success else "failure" if done else None,
    )


def _action(name: str = "move") -> RobotAction:
    return RobotAction(kind=name, provenance={"provider": "test"})


def _spec(**changes: object) -> EpisodeSpec:
    base = EpisodeSpec(
        episode_id="run:suite:000:000",
        profile_id="profile-v1",
        profile_digest="a" * 64,
        suite="suite",
        task_uid="suite:0:task",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=7,
        settling_action=_action("settle"),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=2,
        formal_scope=True,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id="row-0",
            benchmark="libero",
            instruction="do task",
            environment_version="libero-v1",
        ),
    )
    return replace(base, **changes)


class _Driver:
    def __init__(self, decision: DriverDecision) -> None:
        self.decision = decision
        self.calls = 0

    def decide(self, _request: object) -> DriverDecision:
        self.calls += 1
        return self.decision


def test_each_native_action_advances_once_and_settling_is_outside_policy_horizon() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2), _transition(3, success=False)),
    )
    driver = _Driver(DriverDecision(actions=(_action("a"), _action("b"))))

    result = run_robot_episode(_spec(), driver, backend)

    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.FAILURE
    assert result.failure_stage is EpisodeFailureStage.POLICY
    assert result.policy_steps == 2
    assert backend.steps_used == 3
    assert [item.steps_before for item in result.actions] == [0, 1, 2]
    assert driver.calls == 2


def test_success_is_checked_after_every_native_action() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2, success=True)),
    )
    result = run_robot_episode(
        _spec(policy_horizon=5),
        _Driver(DriverDecision(actions=(_action("a"), _action("b")))),
        backend,
    )

    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.SUCCESS
    assert result.correct is True
    assert result.policy_steps == 1


def test_typed_stop_is_a_valid_benchmark_failure() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(stop_reason=DriverStopReason.UNRECOVERABLE)),
        backend,
    )

    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.FAILURE
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.correct is False


def test_wrong_action_chunk_is_protocol_invalid() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(_spec(), _Driver(DriverDecision(actions=(_action(),))), backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.correct is None


def test_backend_exception_is_system_invalid() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(actions=(_action("a"), _action("b")))),
        backend,
    )

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.failure_stage is EpisodeFailureStage.POLICY
    assert result.correct is None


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


def test_policy_horizon_exhaustion_is_a_valid_failure() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2), _transition(3)),
    )
    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(actions=(_action("a"), _action("b")))),
        backend,
    )

    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.FAILURE
    assert result.failure_stage is EpisodeFailureStage.HORIZON
    assert result.terminal_reason == "policy_horizon_exhausted"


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
