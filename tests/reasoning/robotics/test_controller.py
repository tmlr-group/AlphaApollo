from __future__ import annotations

from dataclasses import replace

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
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.generation.vla import (
    LiberoOpenPIEvidenceError,
    LiberoOpenPIProtocolError,
)
from alphaapollo.reasoning.robotics import (
    ActionPhase,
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
        simulator_seed_scope="task_environment",
        settling_action=_action("settle"),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=2,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="a" * 64,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id="row-0",
            benchmark="libero",
            instruction="do task",
            environment_version="libero-v1",
            backend_metadata={"source_revision": "b" * 40},
        ),
    )
    return replace(base, **changes)


def _formal_reset_info(spec: EpisodeSpec) -> dict[str, object]:
    reset_context = {
        "episode_id": spec.episode_id,
        "initial_state_index": spec.initial_state_index,
        "simulator_seed": spec.reset_seed,
    }
    seed_lifecycle = {
        "simulator_seed_applied": spec.rollout_index == 0,
        "environment_reused": spec.rollout_index > 0,
        "seed_scope": spec.simulator_seed_scope,
    }
    return {
        "reset_context": reset_context,
        "initial_success": False,
        "initial_states_available": 50,
        "seed_lifecycle": seed_lifecycle,
        "environment": {
            "benchmark": spec.task.benchmark,
            "task_id": spec.task.task_id,
            "environment_version": spec.task.environment_version,
            "reset_context": reset_context,
            "seed_lifecycle": seed_lifecycle,
        },
        "runtime_provenance": {
            "benchmark": spec.task.benchmark,
            "revision": spec.task.backend_metadata["source_revision"],
        },
    }


class _Driver:
    def __init__(self, decision: DriverDecision) -> None:
        self.decision = decision
        self.calls = 0

    def decide(self, _request: object) -> DriverDecision:
        self.calls += 1
        return self.decision


class _RaisingDriver:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def decide(self, _request: object) -> DriverDecision:
        raise self.error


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
    assert len(result.driver_attempts) == 1
    assert result.driver_attempts[0].decision is not None
    assert result.driver_attempts[0].error == result.error
    assert "predeclared method budget" in (result.error or "")


def test_wrong_action_chunk_is_protocol_invalid() -> None:
    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(_spec(), _Driver(DriverDecision(actions=(_action(),))), backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.correct is None
    assert result.reset is not None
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
    assert len(result.driver_attempts) == 1
    assert result.driver_attempts[0].decision is not None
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
    assert len(result.driver_attempts) == 1
    assert result.driver_attempts[0].decision is not None
    assert result.driver_attempts[0].executed_actions == 1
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


@pytest.mark.parametrize("consumed", [False, True])
@pytest.mark.parametrize(
    ("error_type", "validity"),
    [
        (RuntimeError, EpisodeValidity.SYSTEM_INVALID),
        (RobotProtocolError, EpisodeValidity.PROTOCOL_INVALID),
        (RobotEvidenceError, EpisodeValidity.EVIDENCE_INVALID),
    ],
)
def test_later_chunk_failure_retains_each_attempt_once(
    consumed: bool, error_type: type[Exception], validity: EpisodeValidity
) -> None:
    class FailingBackend(FakeBackend):
        def execute(self, action: RobotAction) -> RobotTransition:
            if self.steps_used == 3:
                if consumed:
                    super().execute(action)
                raise error_type("later chunk failed")
            return super().execute(action)

    backend = FailingBackend(
        initial_observation=_observation(),
        transitions=tuple(_transition(step) for step in range(1, 5)),
    )
    result = run_robot_episode(
        _spec(replan_steps=2, policy_horizon=5),
        _Driver(DriverDecision(actions=(_action("a"), _action("b")))),
        backend,
    )

    assert result.validity is validity
    assert result.failure_stage is EpisodeFailureStage.POLICY
    assert result.policy_steps == 2 + int(consumed)
    assert [item.phase for item in result.actions] == [
        ActionPhase.SETTLING,
        ActionPhase.POLICY,
        ActionPhase.POLICY,
    ]
    assert [item.phase_index for item in result.action_attempts] == [0, 0, 1, 2]
    assert [item.request.call_index for item in result.driver_attempts] == [0, 1]
    assert [item.executed_actions for item in result.driver_attempts] == [2, int(consumed)]
    assert result.driver_attempts[0].error is None
    assert result.driver_attempts[1].error == f"{error_type.__name__}: later chunk failed"
    assert result.action_attempts[-1].consumed is consumed


@pytest.mark.parametrize(
    ("stop", "budget", "horizon", "validity", "reason"),
    [
        ("max_turns", {}, 2, EpisodeValidity.EVIDENCE_INVALID, "evidence_invalid"),
        (
            "max_turns",
            {"kind": [], "limit": 3, "used": 3, "exhausted": True},
            2,
            EpisodeValidity.EVIDENCE_INVALID,
            "evidence_invalid",
        ),
        (
            "max_turns",
            {"kind": "environment_turns", "limit": 3, "used": 3, "exhausted": True},
            2,
            EpisodeValidity.VALID,
            "driver_stop:method_budget_exhausted",
        ),
        ("internal_error", {}, 2, EpisodeValidity.SYSTEM_INVALID, "system_invalid"),
        (
            "max_turns",
            {"kind": "agent_turns", "limit": 3, "used": 3, "exhausted": True},
            2,
            EpisodeValidity.VALID,
            "driver_stop:method_budget_exhausted",
        ),
        ("max_turns", {}, 1, EpisodeValidity.VALID, "policy_horizon_exhausted"),
    ],
)
def test_agent_stop_classification_records_one_complete_attempt(
    stop: str,
    budget: dict[str, object],
    horizon: int,
    validity: EpisodeValidity,
    reason: str,
) -> None:
    class Agent:
        def run_episode(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
            interaction.execute_policy(_action())
            return AgenticRunOutcome(
                termination_reason=stop,
                evidence={"method_budget": budget},
            )

    result = run_robot_episode(
        _spec(policy_horizon=horizon),
        Agent(),
        FakeBackend(
            initial_observation=_observation(), transitions=(_transition(1), _transition(2))
        ),
    )

    assert result.validity is validity
    assert result.terminal_reason == reason
    assert result.policy_steps == 1
    assert len(result.actions) == len(result.action_attempts) == 2
    assert len(result.driver_attempts) == 1
    attempt = result.driver_attempts[0]
    assert attempt.executed_actions == 1
    assert (attempt.error is None) is (validity is EpisodeValidity.VALID)
    assert attempt.decision is not None
    assert attempt.decision.evidence["action_attempt_start"] == 1
    assert attempt.decision.evidence["action_attempt_end"] == 2
    assert attempt.decision.evidence["agent_termination_reason"] == stop


def test_malformed_agent_failure_payload_keeps_actions_without_inventing_a_decision() -> None:
    class InvalidFailure(RuntimeError):
        evidence = {"not_json": object()}

    class Agent:
        def run_episode(self, interaction: EpisodeInteraction) -> object:
            interaction.execute_policy(_action())
            raise InvalidFailure("agent failed")

    result = run_robot_episode(
        _spec(),
        Agent(),
        FakeBackend(
            initial_observation=_observation(), transitions=(_transition(1), _transition(2))
        ),
    )

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.policy_steps == 1
    assert len(result.actions) == len(result.action_attempts) == 2
    assert result.driver_attempts == ()
    assert "not_json" in result.error


def test_execution_identity_exists_before_reset_and_survives_reset_failure(monkeypatch):
    from alphaapollo.reasoning.robotics import controller
    from alphaapollo.reasoning.robotics.manifests import build_episode_evidence_payload

    events = []
    ids = iter(("execution-first", "execution-retry"))

    def identity():
        value = next(ids)
        events.append(value)
        return value

    class BrokenReset(FakeBackend):
        def reset(self, task, context):
            assert events[-1].startswith("execution-")
            events.append("reset")
            raise OSError("reset disconnected")

    monkeypatch.setattr(controller, "uuid4", identity)
    spec = _spec()
    driver = _Driver(DriverDecision(stop_reason=DriverStopReason.COMPLETED))
    first = run_robot_episode(spec, driver, BrokenReset(initial_observation=_observation()))
    retry = run_robot_episode(
        spec, driver, BrokenReset(initial_observation=_observation()), retry_ordinal=1
    )
    assert events == ["execution-first", "reset", "execution-retry", "reset"]
    assert first.episode_execution_id != retry.episode_execution_id
    assert (first.retry_ordinal, retry.retry_ordinal) == (0, 1)
    assert first.spec.to_dict() == retry.spec.to_dict()
    assert first.reset is None and not first.driver_attempts
    assert driver.calls == 0
    payload = build_episode_evidence_payload(retry, evaluator_identity="test")
    assert payload["execution"]["episode_execution_id"] == "execution-retry"
    assert payload["execution"]["retry_ordinal"] == 1
    assert payload["result"]["error"] == "OSError: reset disconnected"


def test_direct_driver_failure_exports_scope_without_a_decision():
    from alphaapollo.reasoning.robotics.manifests import build_episode_evidence_payload

    backend = FakeBackend(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(_spec(), _RaisingDriver(TimeoutError("transport")), backend)
    payload = build_episode_evidence_payload(result, evaluator_identity="test")
    attempt = payload["driver_attempts"][0]
    assert attempt["decision"] is None
    assert attempt["execution"]["episode_execution_id"] == result.episode_execution_id
    assert attempt["execution"]["driver_call_id"] == f"{result.episode_execution_id}/driver/0"
    assert "episode_execution_id" not in attempt["request"]
    assert payload["action_attempts"][0]["backend_entered"] is True
    assert payload["action_attempts"][0]["action_attempt_id"].endswith("/action/0")


@pytest.mark.parametrize("phase", ["settling", "policy"])
def test_backend_entry_is_preserved_when_execute_raises(phase):
    class BrokenExecute(FakeBackend):
        def execute(self, action):
            if action.kind == "settle" and phase == "policy":
                return super().execute(action)
            raise TimeoutError("backend outcome unknown")

    backend = BrokenExecute(initial_observation=_observation(), transitions=(_transition(1),))
    result = run_robot_episode(_spec(), _Driver(DriverDecision(actions=(_action(),) * 2)), backend)
    attempt = result.action_attempts[-1]
    assert attempt.phase.value == phase
    assert attempt.backend_entered is True
    assert attempt.failure_stage == "backend_execute"
    assert attempt.error == "TimeoutError: backend outcome unknown"
    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.policy_steps == 0


@pytest.mark.parametrize("unavailable", [False, True])
def test_direct_preflight_refuses_before_inference_and_preserves_settling(unavailable):
    from alphaapollo.common.execution.robotics import RobotActionCapabilities
    from alphaapollo.common.execution.tools.robotics import PRIMITIVE_ACTION_LAYOUT
    from alphaapollo.reasoning.robotics import DirectEvaluationMethod
    from alphaapollo.reasoning.robotics.accounting import project_robotics_accounting
    from alphaapollo.reasoning.robotics.manifests import build_episode_evidence_payload
    from tests.reasoning.robotics.methods.test_direct import _Adapter

    class CapableBackend(FakeBackend):
        def action_capabilities(self):
            assert self.status().episode_steps_used == 1
            if unavailable:
                return None
            return RobotActionCapabilities(
                native_layout=replace(PRIMITIVE_ACTION_LAYOUT, control_mode="absolute")
            )

    backend = CapableBackend(initial_observation=_observation(), transitions=(_transition(1),))
    adapter = _Adapter(())
    result = run_robot_episode(_spec(), DirectEvaluationMethod(adapter), backend)
    assert adapter.calls == []
    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.policy_steps == 0
    payload = build_episode_evidence_payload(result, evaluator_identity="test")
    checks = [
        row
        for row in payload["execution"]["boundaries"]["occurrences"]
        if row["kind"] == "capability_check"
    ]
    assert len(checks) == 1
    assert checks[0]["code"] == (
        "robot_action_capabilities_unavailable"
        if unavailable
        else "robot_action_capability_mismatch"
    )
    accounting = project_robotics_accounting(payload)
    assert accounting["status"] != "rejected"
    assert accounting["metrics"]["driver_invocations"]["value"] == 0
    assert accounting["metrics"]["confirmed_settling_steps"]["value"] == 1
    checks[0]["parent_id"] = "foreign-execution"
    assert project_robotics_accounting(payload)["status"] == "rejected"


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize(
    ("error_type", "validity"),
    [
        (RuntimeError, EpisodeValidity.SYSTEM_INVALID),
        (RobotProtocolError, EpisodeValidity.PROTOCOL_INVALID),
        (RobotEvidenceError, EpisodeValidity.EVIDENCE_INVALID),
    ],
)
def test_method_failure_after_an_action_keeps_driver_attribution(
    interactive: bool, error_type: type[Exception], validity: EpisodeValidity
) -> None:
    class InteractiveMethod:
        def run_episode(self, interaction: EpisodeInteraction) -> object:
            interaction.execute_policy(_action())
            raise error_type("method failed after action")

    class DecisionMethod:
        calls = 0

        def decide(self, request: DriverRequest) -> DriverDecision:
            self.calls += 1
            if self.calls == 1:
                return DriverDecision(actions=(_action(), _action()))
            raise error_type("method failed after action")

    backend = FakeBackend(
        initial_observation=_observation(), transitions=(_transition(1), _transition(2))
    )
    method = InteractiveMethod() if interactive else DecisionMethod()
    result = run_robot_episode(_spec(policy_horizon=3), method, backend)

    assert result.validity is validity
    assert result.failure_stage is EpisodeFailureStage.DRIVER
    assert result.outcome is None
    assert result.policy_steps == 1
    assert len(result.actions) == len(result.action_attempts) == 2
    assert len(result.driver_attempts) == (1 if interactive else 2)
    attempt = result.driver_attempts[-1]
    assert attempt.executed_actions == int(interactive)
    assert attempt.error == f"{error_type.__name__}: method failed after action"
    if interactive:
        assert attempt.decision.stop_reason is DriverStopReason.UNRECOVERABLE
        assert attempt.decision.evidence["action_attempt_start"] == 1
        assert attempt.decision.evidence["action_attempt_end"] == 2
    else:
        assert attempt.request.call_index == 1
        assert attempt.decision is None
    assert backend.observe() == _observation(2)  # Cleanup remains evaluator-owned.
