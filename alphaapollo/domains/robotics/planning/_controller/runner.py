# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Single-episode orchestration, reset/settling lifecycle, and capability preflight."""

from __future__ import annotations

import time
from collections.abc import Generator
from dataclasses import dataclass, field
from uuid import uuid4

from alphacore.environments.robotics.protocol import (
    RobotActionCapabilityProvider,
    RobotBackend,
    RobotEvidenceError,
    RobotProtocolError,
    read_robot_action_capabilities,
)
from alphacore.environments.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTransition,
)

from alphaapollo.domains.robotics.planning._controller.deadline import (
    _wall_time_evidence,
    run_with_episode_deadline,
)
from alphaapollo.domains.robotics.planning._controller.phases import (
    _project_policy_evidence,
    _run_decision_phase,
    _run_interactive_phase,
)
from alphaapollo.domains.robotics.planning._controller.schemas import (
    ActionAttemptEvidence,
    ActionEvidence,
    ActionPhase,
    DriverAttemptEvidence,
    DriverDecision,
    DriverRequest,
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeResult,
    EpisodeSpec,
    EpisodeValidity,
    InteractiveRoboticsEvaluationMethod,
    RoboticsEvaluationMethod,
    _EpisodeEvidenceError,
    _EpisodeProtocolError,
    _exception_text,
    _MethodPhaseState,
    _non_negative_int,
)
from alphaapollo.domains.robotics.planning._controller.validation import (
    _backend_terminal_state,
    _instruction,
    _transition_terminal_state,
    _validate_formal_reset_evidence,
    _validate_step_count,
)
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction, _EpisodeDeadline
from alphaapollo.domains.robotics.runtime.evidence import (
    ExecutionJournal,
    execution_scope,
    occurrence,
)
from alphaapollo.reasoning.model_call_clock import ModelCallClock


def run_robot_episode(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    *,
    retry_ordinal: int = 0,
) -> EpisodeResult:
    if not isinstance(spec, EpisodeSpec):
        raise TypeError("spec must be an EpisodeSpec")
    return run_with_episode_deadline(
        spec,
        lambda deadline_started, model_calls: _run_robot_episode(
            spec,
            method,
            backend,
            retry_ordinal=retry_ordinal,
            deadline_started=deadline_started,
            model_calls=model_calls,
        ),
    )


def _run_robot_episode(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    *,
    retry_ordinal: int = 0,
    deadline_started: float | None = None,
    model_calls: ModelCallClock | None = None,
) -> EpisodeResult:
    """Drive the shared protocol under the synchronous caller's deadline owner."""

    episode = iterate_robot_episode(
        spec,
        method,
        backend,
        retry_ordinal=retry_ordinal,
        deadline_started=deadline_started,
        model_calls=model_calls,
    )
    try:
        request = next(episode)
        while True:
            try:
                decision = method.decide(request)
            except (Exception, _EpisodeDeadline) as exc:
                request = episode.throw(exc)
            else:
                request = episode.send(decision)
    except StopIteration as finished:
        return finished.value
    finally:
        episode.close()


@dataclass(slots=True)
class _EpisodeState:
    """Mutable per-episode evidence and lifecycle state owned by ``iterate_robot_episode``."""

    episode_execution_id: str
    journal: ExecutionJournal
    started: float
    settling_actions: list[ActionEvidence] = field(default_factory=list)
    settling_attempts: list[ActionAttemptEvidence] = field(default_factory=list)
    driver_attempts: list[DriverAttemptEvidence] = field(default_factory=list)
    reset: RobotResetResult | None = None
    interaction: EpisodeInteraction | None = None
    stage: EpisodeFailureStage = EpisodeFailureStage.RESET
    validity: EpisodeValidity = EpisodeValidity.VALID
    outcome: EpisodeOutcome = EpisodeOutcome.FAILURE
    failure_stage: EpisodeFailureStage | None = None
    terminal_reason: str | None = None
    error: str | None = None
    deadline_evidence: dict[str, object] | None = None


def iterate_robot_episode(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    *,
    retry_ordinal: int = 0,
    deadline_started: float | None = None,
    model_calls: ModelCallClock | None = None,
) -> Generator[DriverRequest, DriverDecision, EpisodeResult]:
    """Yield decisions to a runner while retaining reset, budgets and result ownership.

    Each yield supplies a DriverRequest; send back its DriverDecision or throw
    the prediction error. The return value is the canonical EpisodeResult.
    Interactive methods execute inside the existing interaction scope.
    """

    state = _init_episode_state(
        spec,
        method,
        retry_ordinal=retry_ordinal,
        deadline_started=deadline_started,
    )
    try:
        interaction = _prepare_episode_interaction(spec, method, backend, state)
        yield from _run_method_phase(spec, method, backend, interaction, state)
    except (_EpisodeDeadline, Exception) as exc:
        _record_episode_exception(state, exc, spec=spec, model_calls=model_calls)
    return _finalize_episode_result(
        spec,
        state,
        backend,
        retry_ordinal=retry_ordinal,
        deadline_started=deadline_started,
        model_calls=model_calls,
    )


def _init_episode_state(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    *,
    retry_ordinal: int,
    deadline_started: float | None,
) -> _EpisodeState:
    if not isinstance(spec, EpisodeSpec):
        raise TypeError("spec must be an EpisodeSpec")
    if spec.episode_timeout_s is not None and deadline_started is None:
        raise ValueError("episode_timeout_s requires the synchronous run_robot_episode owner")
    _non_negative_int(retry_ordinal, path="$.retry_ordinal")
    episode_execution_id = str(uuid4())
    journal = ExecutionJournal(
        episode_execution_id,
        metadata={
            "driver_mode": "interactive"
            if isinstance(method, InteractiveRoboticsEvaluationMethod)
            else "decision",
            "retry_ordinal": retry_ordinal,
            "episode_id": spec.episode_id,
            "rollout_index": spec.rollout_index,
            "reset_seed": spec.reset_seed,
            "profile_id": spec.profile_id,
            "profile_digest": spec.profile_digest,
        },
    )
    started = time.monotonic() if deadline_started is None else deadline_started
    return _EpisodeState(
        episode_execution_id=episode_execution_id,
        journal=journal,
        started=started,
    )


def _prepare_episode_interaction(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    state: _EpisodeState,
) -> EpisodeInteraction:
    reset_context = EpisodeResetContext(
        episode_id=spec.episode_id,
        initial_state_index=spec.initial_state_index,
        simulator_seed=spec.reset_seed,
    )
    with execution_scope(state.journal, state.episode_execution_id):
        candidate_reset = backend.reset(spec.task, reset_context)
    if not isinstance(candidate_reset, RobotResetResult):
        raise _EpisodeProtocolError(
            "backend.reset() must return RobotResetResult", stage=EpisodeFailureStage.RESET
        )
    state.reset = candidate_reset
    _validate_reset_state(spec, backend, state.reset, reset_context)
    observation = state.reset.observation

    state.stage = EpisodeFailureStage.SETTLING
    for index in range(spec.settling_steps):
        action_evidence = _execute_settling_action(
            backend,
            spec.settling_action,
            phase_index=index,
            attempts=state.settling_attempts,
            journal=state.journal,
        )
        state.settling_actions.append(action_evidence)
        transition = action_evidence.transition
        observation = transition.observation
        if transition.done or transition.success is not None:
            raise _EpisodeProtocolError(
                "settling must not terminate or decide benchmark success", stage=state.stage
            )

    validate_capabilities = getattr(method, "validate_action_capabilities", None)
    if isinstance(backend, RobotActionCapabilityProvider) and callable(validate_capabilities):
        state.stage = EpisodeFailureStage.DRIVER
        _preflight_action_capabilities(
            backend,
            validate_capabilities,
            journal=state.journal,
            episode_execution_id=state.episode_execution_id,
        )

    interaction = EpisodeInteraction(
        backend=backend,
        task=spec.task.copy(instruction=_instruction(spec.task, state.reset.observation)),
        reset_context=reset_context,
        reset=state.reset,
        observation=observation,
        policy_horizon=spec.policy_horizon,
        public_time_budget_s=spec.episode_timeout_s,
        episode_execution_id=state.episode_execution_id,
        execution_journal=state.journal,
        deadline_monotonic=(
            state.started + spec.episode_timeout_s if spec.episode_timeout_s is not None else None
        ),
    )
    state.interaction = interaction
    return interaction


def _run_method_phase(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    interaction: EpisodeInteraction,
    state: _EpisodeState,
) -> Generator[DriverRequest, DriverDecision, None]:
    phase = _MethodPhaseState()
    from alphaapollo.domains.robotics.policy.sampling import episode_sampling

    try:
        with episode_sampling(
            suite=spec.suite,
            task_uid=spec.task_uid,
            rollout_index=spec.rollout_index,
            seed=spec.reset_seed,
        ):
            if isinstance(method, InteractiveRoboticsEvaluationMethod):
                _run_interactive_phase(
                    spec,
                    method,
                    backend,
                    interaction,
                    phase=phase,
                    driver_attempts=state.driver_attempts,
                    settling_attempt_count=len(state.settling_attempts),
                    episode_execution_id=state.episode_execution_id,
                )
            else:
                yield from _run_decision_phase(
                    spec,
                    backend,
                    interaction,
                    phase=phase,
                    driver_attempts=state.driver_attempts,
                    journal=state.journal,
                    episode_execution_id=state.episode_execution_id,
                )
    finally:
        # The helper's active stage survives both ordinary errors and interrupts.
        state.stage = phase.stage
    state.validity = phase.validity
    state.outcome = phase.outcome
    state.failure_stage = phase.failure_stage
    state.terminal_reason = phase.terminal_reason
    state.error = phase.error

    if state.terminal_reason is None:
        assert interaction.horizon_exhausted
        state.failure_stage = EpisodeFailureStage.HORIZON
        state.terminal_reason = "policy_horizon_exhausted"


def _record_episode_exception(
    state: _EpisodeState,
    exc: BaseException,
    *,
    spec: EpisodeSpec,
    model_calls: ModelCallClock | None,
) -> None:
    if isinstance(exc, _EpisodeDeadline):
        state.outcome = EpisodeOutcome.FAILURE
        state.failure_stage = state.stage
        state.terminal_reason = "episode_wall_time_exhausted"
        state.deadline_evidence = _wall_time_evidence(
            spec, state.started, model_calls, exhausted=True
        )
    elif isinstance(exc, (_EpisodeEvidenceError, RobotEvidenceError)):
        state.validity = EpisodeValidity.EVIDENCE_INVALID
        state.failure_stage = exc.stage if isinstance(exc, _EpisodeEvidenceError) else state.stage
        state.terminal_reason = "evidence_invalid"
        state.error = str(exc)
    elif isinstance(exc, (_EpisodeProtocolError, RobotProtocolError)):
        state.validity = EpisodeValidity.PROTOCOL_INVALID
        state.failure_stage = exc.stage if isinstance(exc, _EpisodeProtocolError) else state.stage
        state.terminal_reason = "protocol_invalid"
        state.error = str(exc)
    else:
        state.validity = EpisodeValidity.SYSTEM_INVALID
        state.failure_stage = state.stage
        state.terminal_reason = "system_invalid"
        state.error = _exception_text(exc)


def _collect_robopaint_deadline(
    spec: EpisodeSpec, state: _EpisodeState, backend: RobotBackend
) -> dict[str, object] | None:
    """Reconcile a scored sheet after the action ledger is closed; never charge a policy step."""
    if (
        spec.task.benchmark != "robopaint"
        or state.interaction is None
        or state.validity is not EpisodeValidity.VALID
        or state.terminal_reason
        not in {
            "driver_stop:completed",
            "driver_stop:method_budget_exhausted",
            "episode_wall_time_exhausted",
        }
    ):
        return None
    collect = getattr(backend, "collect_drawing_deadline_verdict", None)
    if collect is None:  # e.g. a diagnostic fake backend
        return None
    verdict = collect()
    if verdict is None:
        return None
    success, metrics = verdict
    evidence = {
        "success": success,
        "metrics": metrics,
        "controller_stop": state.terminal_reason,
        "controller_stage": state.failure_stage.value,
    }
    state.outcome = EpisodeOutcome.SUCCESS if success else EpisodeOutcome.FAILURE
    state.terminal_reason = "task_success" if success else "graded_failure"
    state.failure_stage = None
    return evidence


def _finalize_episode_result(
    spec: EpisodeSpec,
    state: _EpisodeState,
    backend: RobotBackend,
    *,
    retry_ordinal: int,
    deadline_started: float | None,
    model_calls: ModelCallClock | None,
) -> EpisodeResult:
    # An agent's bridge thread may still be stepping (e.g. after the deadline);
    # wait for its in-flight step and refuse later ones before freezing.
    if state.interaction is not None and not state.interaction.close_action_window():
        state.validity = EpisodeValidity.EVIDENCE_INVALID
        state.failure_stage = state.stage
        state.terminal_reason = "evidence_invalid"
        state.error = "an in-flight native action did not return before the Episode closed"
    drawing_verdict = None
    try:
        drawing_verdict = _collect_robopaint_deadline(spec, state, backend)
    except (_EpisodeDeadline, Exception) as exc:
        # No authoritative result was available within the collection budget.
        state.validity = EpisodeValidity.EVIDENCE_INVALID
        state.failure_stage = EpisodeFailureStage.FINALIZATION
        state.terminal_reason = "evidence_invalid"
        state.error = _exception_text(exc)
        if isinstance(exc, _EpisodeDeadline):
            state.deadline_evidence = _wall_time_evidence(
                spec, state.started, model_calls, exhausted=True
            )
    if state.deadline_evidence is None and deadline_started is not None:
        state.deadline_evidence = _wall_time_evidence(
            spec, state.started, model_calls, exhausted=False
        )
    # Freeze only after Driver finally blocks have completed their attempt records.
    policy_actions, policy_attempts = _project_policy_evidence(state.interaction)
    return EpisodeResult(
        spec=spec,
        validity=state.validity,
        outcome=state.outcome if state.validity is EpisodeValidity.VALID else None,
        failure_stage=state.failure_stage,
        terminal_reason=state.terminal_reason,
        actions=tuple(state.settling_actions) + policy_actions,
        action_attempts=tuple(state.settling_attempts) + policy_attempts,
        driver_attempts=tuple(state.driver_attempts),
        episode_execution_id=state.episode_execution_id,
        retry_ordinal=retry_ordinal,
        execution_evidence={
            **state.journal.snapshot(),
            **({"robopaint_deadline": drawing_verdict} if drawing_verdict is not None else {}),
            **(
                {"wall_time_budget": state.deadline_evidence}
                if state.deadline_evidence is not None
                else {}
            ),
        },
        reset=state.reset,
        error=state.error,
    )


def _validate_reset_state(
    spec: EpisodeSpec,
    backend: RobotBackend,
    reset: RobotResetResult,
    reset_context: EpisodeResetContext,
) -> None:
    stage = EpisodeFailureStage.RESET
    _validate_step_count(backend, expected_steps=0, stage=stage)
    observed = backend.observe()
    if not isinstance(observed, RobotObservation) or observed != reset.observation:
        raise _EpisodeProtocolError(
            "backend.observe() must reproduce the reset observation", stage=stage
        )
    if backend.terminated or backend.truncated or backend.success is not None:
        raise _EpisodeProtocolError("reset must be non-terminal with unknown success", stage=stage)
    if spec.formal_scope:
        _validate_formal_reset_evidence(spec, reset, reset_context)


def _preflight_action_capabilities(
    backend: RobotBackend,
    validate: object,
    *,
    journal: ExecutionJournal,
    episode_execution_id: str,
) -> None:
    # Native capabilities exist only after reset/settling. The caller runs this
    # check only when both backend and method opt into the capability contract.
    assert callable(validate)
    with (
        execution_scope(journal, episode_execution_id),
        occurrence("capability_check", boundary="pre_driver", compatible=False) as check,
    ):
        try:
            capabilities = read_robot_action_capabilities(backend)
            validate(capabilities)
        except Exception as exc:
            check.journal.update(
                check.parent_id,
                code=getattr(exc, "code", "robot_action_capabilities_invalid"),
            )
            raise
        check.journal.update(check.parent_id, compatible=True, capabilities=capabilities.to_dict())


def _execute_settling_action(
    backend: RobotBackend,
    action: RobotAction,
    *,
    phase_index: int,
    attempts: list[ActionAttemptEvidence],
    journal: ExecutionJournal | None = None,
) -> ActionEvidence:
    stage = EpisodeFailureStage.SETTLING
    before = backend.steps_used
    occurrence_id = (
        None
        if journal is None
        else journal.begin(
            "native_action",
            journal.execution_id,
            phase="settling",
            phase_index=phase_index,
            steps_before=before,
            steps_after=None,
            backend_entered=True,
        )
    )
    transition: RobotTransition | None = None
    failure_stage = "backend_execute"
    try:
        candidate = backend.execute(action)
        failure_stage = "transition_validation"
        if not isinstance(candidate, RobotTransition):
            raise _EpisodeProtocolError(
                "backend.execute() must return RobotTransition", stage=stage
            )
        transition = candidate
        after = backend.steps_used
        if after != before + 1 or transition.steps_used != after:
            raise _EpisodeProtocolError(
                "each native Action must advance cumulative Backend steps exactly once",
                stage=stage,
            )
        if _transition_terminal_state(transition) != _backend_terminal_state(backend):
            raise _EpisodeProtocolError(
                "RobotTransition disagrees with authoritative Backend state", stage=stage
            )
    except Exception as exc:
        steps_after = _backend_steps_after_failure(backend)
        if journal is not None:
            journal.update(
                occurrence_id,
                status="raised",
                steps_after=steps_after,
                failure_stage=failure_stage,
            )
        attempts.append(
            ActionAttemptEvidence(
                phase=ActionPhase.SETTLING,
                phase_index=phase_index,
                action=action,
                steps_before=before,
                steps_after=steps_after,
                transition=transition,
                error=_exception_text(exc),
                backend_entered=True,
                failure_stage=failure_stage,
            )
        )
        raise

    if journal is not None:
        journal.update(occurrence_id, status="returned", steps_after=after)
    evidence = ActionEvidence(
        phase=ActionPhase.SETTLING,
        phase_index=phase_index,
        action=action,
        steps_before=before,
        transition=transition,
    )
    attempts.append(
        ActionAttemptEvidence(
            phase=ActionPhase.SETTLING,
            phase_index=phase_index,
            action=action,
            steps_before=before,
            steps_after=after,
            transition=transition,
            error=None,
            backend_entered=True,
        )
    )
    return evidence


def _backend_steps_after_failure(backend: RobotBackend) -> int | None:
    try:
        return backend.steps_used
    except Exception:  # noqa: BLE001 - preserve the original execution failure
        return None
