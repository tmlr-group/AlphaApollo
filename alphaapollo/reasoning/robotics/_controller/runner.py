# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Execute one Episode through its reset, settling, and driver phases."""

from __future__ import annotations

from collections.abc import Mapping

from alphaapollo.common.execution.robotics.protocol import (
    RobotBackend,
    RobotEvidenceError,
    RobotProtocolError,
)
from alphaapollo.common.execution.robotics.schemas import (
    RobotObservation,
    to_public_robot_observation,
)
from alphaapollo.reasoning.robotics._controller.contracts import (
    ActionAttemptEvidence,
    ActionEvidence,
    ActionPhase,
    DriverAttemptEvidence,
    DriverDecision,
    DriverRequest,
    DriverStopReason,
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeResult,
    EpisodeSpec,
    EpisodeValidity,
    InteractiveRoboticsEvaluationMethod,
    RoboticsEvaluationMethod,
    _EpisodeEvidence,
    _EpisodeEvidenceError,
    _EpisodeProtocolError,
)
from alphaapollo.reasoning.robotics._controller.reset import (
    _validate_backend_state,
    prepare_episode,
)
from alphaapollo.reasoning.robotics.interaction import EpisodeInteraction


def run_robot_episode(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
) -> EpisodeResult:
    """Run one Episode and turn all non-benchmark failures into invalid evidence."""

    if not isinstance(spec, EpisodeSpec):
        raise TypeError("spec must be an EpisodeSpec")
    evidence = _EpisodeEvidence(spec)
    try:
        interaction = prepare_episode(backend, evidence)
        if isinstance(method, InteractiveRoboticsEvaluationMethod):
            return _run_interactive_driver(method, backend, interaction, evidence)
        return _run_decision_driver(method, backend, interaction, evidence)
    except _EpisodeEvidenceError as exc:
        return evidence.result(
            validity=EpisodeValidity.EVIDENCE_INVALID,
            outcome=None,
            failure_stage=exc.stage,
            terminal_reason="evidence_invalid",
            error=str(exc),
        )
    except _EpisodeProtocolError as exc:
        return evidence.result(
            validity=EpisodeValidity.PROTOCOL_INVALID,
            outcome=None,
            failure_stage=exc.stage,
            terminal_reason="protocol_invalid",
            error=str(exc),
        )
    except RobotEvidenceError as exc:
        return evidence.result(
            validity=EpisodeValidity.EVIDENCE_INVALID,
            outcome=None,
            failure_stage=evidence.stage,
            terminal_reason="evidence_invalid",
            error=str(exc),
        )
    except RobotProtocolError as exc:
        return evidence.result(
            validity=EpisodeValidity.PROTOCOL_INVALID,
            outcome=None,
            failure_stage=evidence.stage,
            terminal_reason="protocol_invalid",
            error=str(exc),
        )
    except Exception as exc:
        return evidence.result(
            validity=EpisodeValidity.SYSTEM_INVALID,
            outcome=None,
            failure_stage=evidence.stage,
            terminal_reason="system_invalid",
            error=f"{type(exc).__name__}: {exc}",
        )


def _run_interactive_driver(
    method: InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    interaction: EpisodeInteraction,
    evidence: _EpisodeEvidence,
) -> EpisodeResult:
    """Run the Agent once and classify its stop against the authoritative Backend."""

    spec = evidence.spec
    evidence.stage = EpisodeFailureStage.DRIVER
    request = _public_driver_request(
        spec,
        interaction.observation,
        remaining_policy_steps=interaction.remaining_policy_steps,
        call_index=0,
    )
    interaction_action_start = len(interaction.actions)
    interaction_attempt_start = len(interaction.action_attempts)
    episode_attempt_start = len(evidence.action_attempts)
    decision: DriverDecision | None = None
    try:
        outcome = method.run_episode(interaction)
        _validate_interaction_matches_backend(interaction, backend)
        termination_reason, usage, outcome_evidence = _interactive_outcome(outcome)
        _append_interaction_evidence(
            interaction,
            actions=evidence.actions,
            attempts=evidence.action_attempts,
            action_start=interaction_action_start,
            attempt_start=interaction_attempt_start,
        )
        executed = sum(
            attempt.consumed for attempt in evidence.action_attempts[episode_attempt_start:]
        )
        stop_reason = _interactive_stop_reason(termination_reason)
        decision = DriverDecision(
            stop_reason=stop_reason,
            usage=usage,
            evidence={
                "execution_mode": "interactive",
                "action_attempt_start": episode_attempt_start,
                "action_attempt_end": len(evidence.action_attempts),
                "agent_termination_reason": termination_reason,
                "agent": outcome_evidence,
            },
        )
        evidence.driver_attempts.append(
            DriverAttemptEvidence(
                request=request, decision=decision, executed_actions=executed, error=None
            )
        )
        # Agent finish cannot manufacture success or outrank the Backend oracle.
        if backend.success is True:
            return evidence.result(
                validity=EpisodeValidity.VALID,
                outcome=EpisodeOutcome.SUCCESS,
                failure_stage=None,
                terminal_reason=backend.termination_reason or "task_success",
            )
        if backend.terminated or backend.truncated:
            raise _EpisodeProtocolError(
                "backend terminated without benchmark success before the "
                "evaluator-owned policy horizon",
                stage=EpisodeFailureStage.POLICY,
            )
        if interaction.horizon_exhausted:
            return evidence.failure(
                stage=EpisodeFailureStage.HORIZON, reason="policy_horizon_exhausted"
            )
        if stop_reason is DriverStopReason.METHOD_BUDGET_EXHAUSTED:
            _validate_auditable_method_budget(outcome_evidence)
            return evidence.failure(
                stage=EpisodeFailureStage.DRIVER, reason="driver_stop:method_budget_exhausted"
            )
        if stop_reason is DriverStopReason.UNRECOVERABLE:
            raise RuntimeError("Agent runtime reported an unrecoverable termination")
        return evidence.failure(
            stage=EpisodeFailureStage.DRIVER, reason=f"driver_stop:{stop_reason.value}"
        )
    except BaseException as exc:
        _append_interaction_evidence(
            interaction,
            actions=evidence.actions,
            attempts=evidence.action_attempts,
            action_start=interaction_action_start,
            attempt_start=interaction_attempt_start,
        )
        executed = sum(
            attempt.consumed for attempt in evidence.action_attempts[episode_attempt_start:]
        )
        if decision is None:
            synthesized_evidence: dict[str, object] = {
                "execution_mode": "interactive",
                "action_attempt_start": episode_attempt_start,
                "action_attempt_end": len(evidence.action_attempts),
                "controller_synthesized": True,
            }
            failure_evidence = getattr(exc, "evidence", None)
            if isinstance(failure_evidence, Mapping):
                synthesized_evidence["agent"] = dict(failure_evidence)
            decision = DriverDecision(
                stop_reason=DriverStopReason.UNRECOVERABLE, evidence=synthesized_evidence
            )
            evidence.driver_attempts.append(
                DriverAttemptEvidence(
                    request=request,
                    decision=decision,
                    executed_actions=executed,
                    error=_exception_text(exc),
                )
            )
        elif evidence.driver_attempts and evidence.driver_attempts[-1].decision is decision:
            previous = evidence.driver_attempts.pop()
            evidence.driver_attempts.append(
                DriverAttemptEvidence(
                    request=previous.request,
                    decision=previous.decision,
                    executed_actions=previous.executed_actions,
                    error=_exception_text(exc),
                )
            )
        raise


def _run_decision_driver(
    method: RoboticsEvaluationMethod,
    backend: RobotBackend,
    interaction: EpisodeInteraction,
    evidence: _EpisodeEvidence,
) -> EpisodeResult:
    """Request action chunks and execute their replanned prefixes through the interaction."""

    spec = evidence.spec
    call_index = 0
    while not interaction.horizon_exhausted:
        evidence.stage = EpisodeFailureStage.DRIVER
        request = _public_driver_request(
            spec,
            interaction.observation,
            remaining_policy_steps=interaction.remaining_policy_steps,
            call_index=call_index,
        )
        decision: DriverDecision | None = None
        executed = 0
        attempt_start = len(evidence.action_attempts)
        interaction_action_start = len(interaction.actions)
        interaction_attempt_start = len(interaction.action_attempts)
        cursor_before = interaction.policy_steps
        try:
            candidate_decision = method.decide(request)
            if isinstance(candidate_decision, DriverDecision):
                decision = candidate_decision
            _validate_driver_did_not_mutate_backend(
                backend,
                expected_steps=interaction.raw_step_origin + cursor_before,
                expected_observation=interaction.observation,
            )
            if (
                interaction.policy_steps != cursor_before
                or len(interaction.actions) != interaction_action_start
                or len(interaction.action_attempts) != interaction_attempt_start
            ):
                raise _EpisodeProtocolError(
                    "decision Driver mutated the EpisodeInteraction cursor", stage=evidence.stage
                )
            if decision is None:
                response_type = (
                    f"{type(candidate_decision).__module__}.{type(candidate_decision).__qualname__}"
                )
                raise _EpisodeProtocolError(
                    f"driver.decide() must return DriverDecision, got {response_type}",
                    stage=evidence.stage,
                )
            if decision.stop_reason is not None:
                if decision.stop_reason is DriverStopReason.METHOD_BUDGET_EXHAUSTED:
                    error = (
                        "METHOD_BUDGET_EXHAUSTED cannot be scored without a predeclared "
                        "method budget and auditable exhaustion evidence"
                    )
                    evidence.driver_attempts.append(
                        DriverAttemptEvidence(
                            request=request, decision=decision, executed_actions=0, error=error
                        )
                    )
                    return evidence.result(
                        validity=EpisodeValidity.EVIDENCE_INVALID,
                        outcome=None,
                        failure_stage=EpisodeFailureStage.DRIVER,
                        terminal_reason="driver_stop:method_budget_exhausted",
                        error=error,
                    )
                if decision.stop_reason is DriverStopReason.UNRECOVERABLE:
                    error = "driver reported UNRECOVERABLE"
                    evidence.driver_attempts.append(
                        DriverAttemptEvidence(
                            request=request, decision=decision, executed_actions=0, error=error
                        )
                    )
                    return evidence.result(
                        validity=EpisodeValidity.SYSTEM_INVALID,
                        outcome=None,
                        failure_stage=EpisodeFailureStage.DRIVER,
                        terminal_reason="driver_stop:unrecoverable",
                        error=error,
                    )
                evidence.driver_attempts.append(
                    DriverAttemptEvidence(
                        request=request, decision=decision, executed_actions=0, error=None
                    )
                )
                return evidence.failure(
                    stage=EpisodeFailureStage.DRIVER,
                    reason=f"driver_stop:{decision.stop_reason.value}",
                )
            if len(decision.actions) != spec.prediction_horizon:
                raise _EpisodeProtocolError(
                    "driver ActionChunk length must equal prediction_horizon "
                    f"({spec.prediction_horizon}), got {len(decision.actions)}",
                    stage=evidence.stage,
                )
            execute_count = min(spec.replan_steps, interaction.remaining_policy_steps)
            for action in decision.actions[:execute_count]:
                evidence.stage = EpisodeFailureStage.POLICY
                before_attempts = len(interaction.action_attempts)
                before_actions = len(interaction.actions)
                try:
                    transition = interaction.execute_policy(action)
                finally:
                    _append_interaction_evidence(
                        interaction,
                        actions=evidence.actions,
                        attempts=evidence.action_attempts,
                        action_start=before_actions,
                        attempt_start=before_attempts,
                    )
                executed += 1
                if transition.success is True:
                    evidence.driver_attempts.append(
                        DriverAttemptEvidence(
                            request=request,
                            decision=decision,
                            executed_actions=executed,
                            error=None,
                        )
                    )
                    return evidence.result(
                        validity=EpisodeValidity.VALID,
                        outcome=EpisodeOutcome.SUCCESS,
                        failure_stage=None,
                        terminal_reason=transition.termination_reason or "task_success",
                    )
                if transition.done:
                    raise _EpisodeProtocolError(
                        "backend terminated without benchmark success before the "
                        "evaluator-owned policy horizon",
                        stage=EpisodeFailureStage.POLICY,
                    )
        except BaseException as exc:
            executed = sum(attempt.consumed for attempt in evidence.action_attempts[attempt_start:])
            evidence.driver_attempts.append(
                DriverAttemptEvidence(
                    request=request,
                    decision=decision,
                    executed_actions=executed,
                    error=_exception_text(exc),
                )
            )
            raise
        evidence.driver_attempts.append(
            DriverAttemptEvidence(
                request=request, decision=decision, executed_actions=executed, error=None
            )
        )
        call_index += 1
    return evidence.failure(stage=EpisodeFailureStage.HORIZON, reason="policy_horizon_exhausted")


def _public_driver_request(
    spec: EpisodeSpec,
    observation: RobotObservation,
    *,
    remaining_policy_steps: int,
    call_index: int,
) -> DriverRequest:
    """Project private evaluator state onto the only object a Driver receives."""

    try:
        public_observation = to_public_robot_observation(observation)
    except (TypeError, ValueError) as exc:
        raise _EpisodeProtocolError(
            f"Backend observation cannot satisfy the public Driver contract: {exc}",
            stage=EpisodeFailureStage.DRIVER,
        ) from exc
    return DriverRequest(
        episode_id=spec.episode_id,
        instruction=spec.task.instruction,
        suite=spec.suite,
        task_index=spec.task_index,
        rollout_index=spec.rollout_index,
        initial_state_index=spec.initial_state_index,
        observation=public_observation,
        prediction_horizon=spec.prediction_horizon,
        remaining_policy_steps=remaining_policy_steps,
        call_index=call_index,
    )


def _append_interaction_evidence(
    interaction: EpisodeInteraction,
    *,
    actions: list[ActionEvidence],
    attempts: list[ActionAttemptEvidence],
    action_start: int,
    attempt_start: int,
) -> None:
    """Project each controller-owned ledger entry exactly once.

    The caller-provided starts state which entries belonged to this Driver
    attempt. Counting already projected policy entries makes this helper
    idempotent when terminal classification itself raises after a successful
    Agent run and the exception path asks to preserve the same ledger again.
    """

    policy_actions = sum(item.phase is ActionPhase.POLICY for item in actions)
    policy_attempts = sum(item.phase is ActionPhase.POLICY for item in attempts)
    if policy_actions < action_start or policy_attempts < attempt_start:
        raise RuntimeError("EpisodeInteraction evidence projection lost its cursor")
    interaction_actions = interaction.actions
    interaction_attempts = interaction.action_attempts
    if policy_actions > len(interaction_actions) or policy_attempts > len(interaction_attempts):
        raise RuntimeError("Episode evidence contains entries absent from EpisodeInteraction")

    attempts.extend(
        ActionAttemptEvidence(
            phase=ActionPhase.POLICY,
            phase_index=item.policy_index,
            action=item.action,
            steps_before=item.raw_steps_before,
            steps_after=item.raw_steps_after,
            transition=item.transition,
            error=item.error,
        )
        for item in interaction_attempts[policy_attempts:]
    )
    actions.extend(
        ActionEvidence(
            phase=ActionPhase.POLICY,
            phase_index=item.policy_index,
            action=item.action,
            steps_before=item.raw_steps_before,
            transition=item.transition,
        )
        for item in interaction_actions[policy_actions:]
    )


def _validate_interaction_matches_backend(
    interaction: EpisodeInteraction,
    backend: RobotBackend,
) -> None:
    """Detect raw Backend mutation that bypassed the interaction ledger."""

    interaction.raise_if_fatal()
    expected_steps = interaction.raw_step_origin + interaction.policy_steps
    _validate_backend_state(
        backend,
        expected_steps=expected_steps,
        stage=EpisodeFailureStage.DRIVER,
    )
    observed = backend.observe()
    if not isinstance(observed, RobotObservation) or observed != interaction.observation:
        raise _EpisodeProtocolError(
            "raw Backend observation changed outside EpisodeInteraction",
            stage=EpisodeFailureStage.DRIVER,
        )
    if interaction.actions:
        last_transition = interaction.actions[-1].transition
        expected_terminal = (
            last_transition.terminated,
            last_transition.truncated,
            last_transition.success,
            last_transition.termination_reason,
        )
    else:
        expected_terminal = (False, False, None, None)
    observed_terminal = (
        backend.terminated,
        backend.truncated,
        backend.success,
        backend.termination_reason,
    )
    if observed_terminal != expected_terminal:
        raise _EpisodeProtocolError(
            "raw Backend terminal state changed outside EpisodeInteraction",
            stage=EpisodeFailureStage.DRIVER,
        )


def _interactive_outcome(
    value: object,
) -> tuple[str, Mapping[str, int], Mapping[str, object]]:
    termination_reason = getattr(value, "termination_reason", None)
    usage = getattr(value, "usage", None)
    evidence = getattr(value, "evidence", None)
    if not isinstance(termination_reason, str) or not termination_reason.strip():
        raise _EpisodeProtocolError(
            "interactive Driver outcome requires a non-empty termination_reason",
            stage=EpisodeFailureStage.DRIVER,
        )
    if not isinstance(usage, Mapping) or not isinstance(evidence, Mapping):
        raise _EpisodeProtocolError(
            "interactive Driver outcome requires usage and evidence mappings",
            stage=EpisodeFailureStage.DRIVER,
        )
    return termination_reason, usage, evidence


def _interactive_stop_reason(termination_reason: str) -> DriverStopReason:
    if termination_reason in {"max_turns", "method_budget_exhausted"}:
        return DriverStopReason.METHOD_BUDGET_EXHAUSTED
    if termination_reason in {"completed", "final", "finish", "finished", "model_output"}:
        return DriverStopReason.COMPLETED
    # Infrastructure and novel Runtime/Environment exits must never become an
    # ordinary benchmark failure. The Backend oracle and policy-horizon checks
    # still take precedence in the controller before this STOP is interpreted.
    return DriverStopReason.UNRECOVERABLE


def _validate_auditable_method_budget(evidence: Mapping[str, object]) -> None:
    budget = evidence.get("method_budget")
    if not isinstance(budget, Mapping):
        raise _EpisodeEvidenceError(
            "METHOD_BUDGET_EXHAUSTED requires method_budget evidence",
            stage=EpisodeFailureStage.DRIVER,
        )
    if set(budget) != {"kind", "limit", "used", "exhausted"}:
        raise _EpisodeEvidenceError(
            "method_budget evidence must contain kind, limit, used, and exhausted",
            stage=EpisodeFailureStage.DRIVER,
        )
    limit = budget["limit"]
    used = budget["used"]
    if (
        budget["kind"] != "agent_turns"
        or isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
        or isinstance(used, bool)
        or not isinstance(used, int)
        or used != limit
        or budget["exhausted"] is not True
    ):
        raise _EpisodeEvidenceError(
            "method_budget does not prove exact exhaustion of the declared Agent turn limit",
            stage=EpisodeFailureStage.DRIVER,
        )


def _validate_driver_did_not_mutate_backend(
    backend: RobotBackend,
    *,
    expected_steps: int,
    expected_observation: RobotObservation,
) -> None:
    """Enforce that Drivers produce decisions and never execute the Backend."""

    _validate_backend_state(
        backend,
        expected_steps=expected_steps,
        stage=EpisodeFailureStage.DRIVER,
    )
    observed = backend.observe()
    if not isinstance(observed, RobotObservation) or observed != expected_observation:
        raise _EpisodeProtocolError(
            "driver.decide() mutated the authoritative Backend observation",
            stage=EpisodeFailureStage.DRIVER,
        )
    if (
        backend.terminated
        or backend.truncated
        or backend.success is not None
        or backend.termination_reason is not None
    ):
        raise _EpisodeProtocolError(
            "driver.decide() mutated authoritative Backend terminal state",
            stage=EpisodeFailureStage.DRIVER,
        )


def _exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
