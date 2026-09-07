from __future__ import annotations

import pytest

from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    PublicRobotProprioception,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.generation.vla import (
    LiberoOpenPIEvidenceError,
    LiberoOpenPIProtocolError,
)
from alphaapollo.reasoning.robotics import (
    AgenticRunFailure,
    AgenticRunOutcome,
    DriverDecision,
    DriverRequest,
    DriverStopReason,
    EpisodeFailureStage,
    EpisodeInteraction,
    EpisodeOutcome,
    EpisodeSpec,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.reasoning.robotics.controller import (
    EpisodeSpec as ControllerEpisodeSpec,
)
from tests.reasoning.robotics._controller_fixtures import (
    _action,
    _Driver,
    _observation,
    _spec,
    _transition,
)


class _RaisingDriver:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def decide(self, _request: object) -> DriverDecision:
        raise self.error


@pytest.mark.parametrize("signal", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("interactive", [False, True])
def test_driver_interrupt_propagates_instead_of_becoming_an_invalid_result(
    signal: type[BaseException], interactive: bool
) -> None:
    error = signal("cancel evaluation")

    class InterruptedAgent:
        def run_episode(self, interaction: EpisodeInteraction) -> object:
            interaction.execute_policy(_action())
            raise error

    backend = FakeBackend(
        initial_observation=_observation(), transitions=(_transition(1), _transition(2))
    )
    driver = InterruptedAgent() if interactive else _RaisingDriver(error)
    with pytest.raises(signal) as caught:
        run_robot_episode(_spec(), driver, backend)

    assert caught.value is error
    assert backend.steps_used == (2 if interactive else 1)
    # The evaluator owns cleanup; the controller must leave this Backend usable.
    assert backend.observe() == _observation(backend.steps_used)


class _CapturingDriver(_Driver):
    def __init__(self, decision: DriverDecision) -> None:
        super().__init__(decision)
        self.requests: list[object] = []

    def decide(self, request: object) -> DriverDecision:
        self.requests.append(request)
        return super().decide(request)


class _ConsumeThenFailBackend(FakeBackend):
    def execute(self, action: RobotAction) -> RobotTransition:
        transition = super().execute(action)
        if self.steps_used == 2:
            raise RuntimeError("failure after native step consumption")
        return transition


class _TerminalMutationBackend(FakeBackend):
    def forge_success_without_action(self) -> None:
        self._terminated = True
        self._truncated = False
        self._success = True
        self._termination_reason = "forged_success"


class _InteractiveDriver:
    def __init__(self, *actions: RobotAction, termination_reason: str = "completed") -> None:
        self.actions = actions
        self.termination_reason = termination_reason
        self.calls = 0

    def run_episode(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        self.calls += 1
        for action in self.actions:
            interaction.execute_policy(action)
        return AgenticRunOutcome(
            termination_reason=self.termination_reason,
            evidence={"trajectory": []},
        )


def test_package_facade_exports_the_non_reserved_evaluation_module() -> None:
    assert EpisodeSpec is ControllerEpisodeSpec


def test_driver_receives_only_public_episode_context_and_observation() -> None:
    private_observation = RobotObservation(
        state={
            "proprio": {"robot0_joint_pos": [0.1, 0.2]},
            "private_state_canary": "state-secret",
        },
        timestamp="private-timestamp",
        backend_metadata={"private_backend_canary": "backend-secret"},
    )
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(
            RobotTransition(
                observation=private_observation,
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    driver = _CapturingDriver(DriverDecision(stop_reason=DriverStopReason.COMPLETED))
    private_task = RobotTask(
        task_id="private-row",
        benchmark="libero",
        instruction="do task",
        environment_version="libero-v1",
        backend_metadata={"private_task_canary": "task-secret"},
    )

    result = run_robot_episode(_spec(task=private_task), driver, backend)

    assert len(driver.requests) == 1
    request = driver.requests[0]
    assert isinstance(request, DriverRequest)
    assert request.episode_id == "run:suite:000:000"
    assert request.instruction == "do task"
    assert request.suite == "suite"
    assert request.task_index == 0
    assert request.rollout_index == 0
    assert request.initial_state_index == 0
    assert not hasattr(request, "episode")
    assert not hasattr(request, "task")
    assert isinstance(request.observation, PublicRobotObservation)
    assert request.observation.proprioception == PublicRobotProprioception(
        joint_positions_rad=(0.1, 0.2)
    )
    assert not hasattr(request.observation, "state")
    assert not hasattr(request.observation, "backend_metadata")
    assert not hasattr(request.observation, "timestamp")
    assert result.spec.task.backend_metadata["private_task_canary"] == "task-secret"
    assert result.actions[0].transition.observation.state["private_state_canary"] == "state-secret"


def test_invalid_public_observation_projection_is_protocol_invalid_before_driver_call() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(
            RobotTransition(
                observation=RobotObservation(
                    state={"proprio": {"robot0_eef_pos": [0.0, 0.1]}},
                ),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    driver = _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED))

    result = run_robot_episode(_spec(), driver, backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert driver.calls == 0
    assert result.driver_attempts == ()
    assert "public Driver contract" in (result.error or "")


def test_backend_terminal_failure_is_protocol_invalid() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2), _transition(3, success=False)),
    )
    driver = _Driver(DriverDecision(actions=(_action("a"), _action("b"))))

    result = run_robot_episode(_spec(), driver, backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.outcome is None
    assert result.failure_stage is EpisodeFailureStage.POLICY
    assert result.policy_steps == 2
    assert backend.steps_used == 3
    assert [item.steps_before for item in result.actions] == [0, 1, 2]
    assert result.reset is not None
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
    assert result.reset is not None


def test_direct_driver_keeps_the_complete_chunk_while_controller_replans() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2), _transition(3)),
    )
    prediction = tuple(_action(f"predicted-{index}") for index in range(4))

    result = run_robot_episode(
        _spec(prediction_horizon=4, replan_steps=2, policy_horizon=2),
        _Driver(DriverDecision(actions=prediction)),
        backend,
    )

    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.FAILURE
    assert len(result.driver_attempts) == 1
    attempt = result.driver_attempts[0]
    assert attempt.decision is not None
    assert attempt.decision.actions == prediction
    assert attempt.executed_actions == 2
    assert tuple(item.action for item in result.actions[1:]) == prediction[:2]
    assert backend.steps_used == 3


def test_interactive_driver_runs_once_and_backend_oracle_declares_success() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2, success=True)),
    )
    driver = _InteractiveDriver(_action("agent-action"))

    result = run_robot_episode(_spec(), driver, backend)

    assert driver.calls == 1
    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.SUCCESS
    assert result.correct is True
    assert result.policy_steps == 1
    assert len(result.driver_attempts) == 1
    attempt = result.driver_attempts[0]
    assert attempt.executed_actions == 1
    assert attempt.decision is not None
    assert attempt.decision.evidence["execution_mode"] == "interactive"


@pytest.mark.parametrize("termination_reason", ["completed", "finish"])
def test_agent_stop_without_backend_success_is_a_valid_failure(
    termination_reason: str,
) -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2)),
    )
    driver = _InteractiveDriver(
        _action("agent-action"),
        termination_reason=termination_reason,
    )

    result = run_robot_episode(_spec(policy_horizon=3), driver, backend)

    assert driver.calls == 1
    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.FAILURE
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.terminal_reason == "driver_stop:completed"
    assert result.correct is False
    assert result.policy_steps == 1


def test_interactive_backend_bypass_is_protocol_invalid() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2)),
    )

    class _BypassingInteractiveDriver:
        def run_episode(self, _interaction: EpisodeInteraction) -> AgenticRunOutcome:
            backend.execute(_action("bypass"))
            return AgenticRunOutcome(
                termination_reason="completed",
                evidence={"trajectory": []},
            )

    result = run_robot_episode(_spec(), _BypassingInteractiveDriver(), backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.policy_steps == 0
    assert backend.steps_used == 2
    assert len(result.driver_attempts) == 1
    assert result.driver_attempts[0].executed_actions == 0
    assert "cumulative steps" in (result.error or "")


def test_interactive_terminal_only_bypass_is_protocol_invalid() -> None:
    backend = _TerminalMutationBackend(
        initial_observation=_observation(),
        transitions=(_transition(1),),
    )

    class _VerdictBypassingInteractiveDriver:
        def run_episode(self, _interaction: EpisodeInteraction) -> AgenticRunOutcome:
            backend.forge_success_without_action()
            return AgenticRunOutcome(
                termination_reason="completed",
                evidence={"trajectory": []},
            )

    result = run_robot_episode(_spec(), _VerdictBypassingInteractiveDriver(), backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.outcome is None
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.policy_steps == 0
    assert "terminal state changed outside EpisodeInteraction" in (result.error or "")


def test_interactive_internal_or_unknown_exit_is_system_invalid() -> None:
    for termination_reason in ("internal_error", "future_runtime_failure"):
        backend = FakeBackend(
            initial_observation=_observation(),
            transitions=(_transition(1),),
        )

        result = run_robot_episode(
            _spec(),
            _InteractiveDriver(termination_reason=termination_reason),
            backend,
        )

        assert result.validity is EpisodeValidity.SYSTEM_INVALID
        assert result.outcome is None
        assert result.failure_stage is EpisodeFailureStage.DRIVER
        assert result.terminal_reason == "system_invalid"
        assert result.driver_attempts[0].decision is not None
        assert result.driver_attempts[0].decision.stop_reason is DriverStopReason.UNRECOVERABLE


def test_interactive_failure_preserves_consumed_action_attempt() -> None:
    backend = _ConsumeThenFailBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2)),
    )
    driver = _InteractiveDriver(_action("agent-action"))

    result = run_robot_episode(_spec(), driver, backend)

    assert driver.calls == 1
    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.policy_steps == 1
    assert len(result.driver_attempts) == 1
    assert result.driver_attempts[0].executed_actions == 1
    assert "failure after native step consumption" in (result.driver_attempts[0].error or "")
    policy_attempt = result.action_attempts[-1]
    assert policy_attempt.phase.value == "policy"
    assert policy_attempt.consumed is True
    assert "failure after native step consumption" in (policy_attempt.error or "")


def test_interactive_failure_preserves_agent_and_vla_attempt_evidence() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1),),
    )

    class _FailingInteractiveDriver:
        def run_episode(self, _interaction: EpisodeInteraction) -> AgenticRunOutcome:
            raise AgenticRunFailure(
                "TimeoutError: inference timed out",
                evidence={
                    "trajectory": [{"turn": 0}],
                    "vla_inferences": [
                        {
                            "status": "failed",
                            "error": {"type": "TimeoutError"},
                        }
                    ],
                },
            )

    result = run_robot_episode(_spec(), _FailingInteractiveDriver(), backend)

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    attempt = result.driver_attempts[0]
    assert attempt.decision is not None
    agent_evidence = attempt.decision.evidence["agent"]
    assert agent_evidence["trajectory"][0]["turn"] == 0
    inference = agent_evidence["vla_inferences"][0]
    assert inference["status"] == "failed"
    assert inference["error"]["type"] == "TimeoutError"


def test_completed_stop_is_a_valid_benchmark_failure() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED)),
        backend,
    )

    assert result.validity is EpisodeValidity.VALID
    assert result.outcome is EpisodeOutcome.FAILURE
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.correct is False
    assert result.reset is not None


def test_unrecoverable_stop_is_system_invalid_with_driver_evidence() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(stop_reason=DriverStopReason.UNRECOVERABLE)),
        backend,
    )

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.outcome is None
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.terminal_reason == "driver_stop:unrecoverable"
    assert result.correct is None
    assert result.reset is not None
    assert len(result.driver_attempts) == 1
    attempt = result.driver_attempts[0]
    assert attempt.decision is not None
    assert attempt.decision.stop_reason is DriverStopReason.UNRECOVERABLE
    assert attempt.executed_actions == 0
    assert attempt.error == "driver reported UNRECOVERABLE"
    assert result.error == "driver reported UNRECOVERABLE"


def test_unverified_method_budget_stop_is_evidence_invalid() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(
        _spec(),
        _Driver(
            DriverDecision(
                stop_reason=DriverStopReason.METHOD_BUDGET_EXHAUSTED,
                usage={"reasoning_tokens": 10},
            )
        ),
        backend,
    )

    assert result.validity is EpisodeValidity.EVIDENCE_INVALID
    assert result.outcome is None
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.terminal_reason == "driver_stop:method_budget_exhausted"
    assert result.correct is None
    assert result.reset is not None
    assert len(result.driver_calls) == 1
    assert result.driver_calls[0].error == result.error
    assert "predeclared method budget" in (result.error or "")


def test_wrong_action_chunk_is_protocol_invalid() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(_spec(), _Driver(DriverDecision(actions=(_action(),))), backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.correct is None
    assert result.reset is not None
    assert len(result.driver_calls) == 1
    assert len(result.driver_attempts) == 1
    assert result.driver_attempts[0].decision is not None
    assert "ActionChunk length" in (result.driver_attempts[0].error or "")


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
    assert result.reset is not None
    assert len(result.driver_calls) == 1
    assert result.action_attempts[-1].error is not None


def test_consumed_action_and_driver_decision_survive_a_backend_exception() -> None:
    backend = _ConsumeThenFailBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2)),
    )
    result = run_robot_episode(
        _spec(),
        _Driver(DriverDecision(actions=(_action("a"), _action("b")))),
        backend,
    )

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.policy_steps == 1
    assert len(result.driver_calls) == 1
    assert result.driver_calls[0].executed_actions == 1
    assert result.action_attempts[-1].phase.value == "policy"
    assert result.action_attempts[-1].consumed is True
    assert "failure after native step consumption" in (result.action_attempts[-1].error or "")


def test_driver_exception_is_system_invalid() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(
        _spec(), _RaisingDriver(ValueError("provider decode failed")), backend
    )

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.driver_calls == ()
    assert len(result.driver_attempts) == 1
    assert result.driver_attempts[0].request.call_index == 0
    assert result.driver_attempts[0].decision is None
    assert result.driver_attempts[0].executed_actions == 0
    assert result.driver_attempts[0].error == "ValueError: provider decode failed"


def test_libero_openpi_driver_errors_preserve_episode_classification() -> None:
    cases = (
        (
            LiberoOpenPIEvidenceError("image artifact is missing"),
            EpisodeValidity.EVIDENCE_INVALID,
        ),
        (
            LiberoOpenPIProtocolError("action chunk is malformed"),
            EpisodeValidity.PROTOCOL_INVALID,
        ),
    )

    for error, expected_validity in cases:
        backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
        result = run_robot_episode(_spec(), _RaisingDriver(error), backend)

        assert result.validity is expected_validity
        assert result.failure_stage is EpisodeFailureStage.DRIVER
        assert result.terminal_reason == expected_validity.value.lower()
        assert result.error == str(error)


def test_invalid_driver_return_type_is_preserved_as_protocol_evidence() -> None:
    class _InvalidDriver:
        def decide(self, _request: object) -> object:
            return {"actions": []}

    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(_spec(), _InvalidDriver(), backend)  # type: ignore[arg-type]

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.driver_calls == ()
    assert len(result.driver_attempts) == 1
    attempt = result.driver_attempts[0]
    assert attempt.decision is None
    assert attempt.executed_actions == 0
    assert "must return DriverDecision" in (attempt.error or "")
    assert "builtins.dict" in (attempt.error or "")


def test_driver_cannot_execute_the_backend_as_a_side_effect() -> None:
    backend = FakeBackend(
        initial_observation=_observation(),
        transitions=(_transition(1), _transition(2)),
    )

    class _MutatingDriver:
        def decide(self, _request: object) -> DriverDecision:
            backend.execute(_action("bypass"))
            return DriverDecision(stop_reason=DriverStopReason.COMPLETED)

    result = run_robot_episode(_spec(), _MutatingDriver(), backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert "cumulative steps" in (result.error or "")
    assert len(result.driver_attempts) == 1
    attempt = result.driver_attempts[0]
    assert attempt.decision is not None
    assert attempt.executed_actions == 0
    assert "cumulative steps" in (attempt.error or "")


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
    assert result.reset is not None
