# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Interactive and decision-mode execution phases and policy evidence projection."""

from __future__ import annotations

from collections.abc import Generator, Mapping

from alphacore.environments.robotics.protocol import RobotBackend

from alphaapollo.domains.robotics.planning._controller.schemas import (
    ActionAttemptEvidence,
    ActionEvidence,
    ActionPhase,
    DriverAttemptEvidence,
    DriverDecision,
    DriverRequest,
    DriverStopReason,
    EpisodeFailureStage,
    EpisodeSpec,
    EpisodeValidity,
    InteractiveRoboticsEvaluationMethod,
    _EpisodeProtocolError,
    _exception_text,
    _MethodPhaseState,
)
from alphaapollo.domains.robotics.planning._controller.validation import (
    _classify_backend_terminal,
    _public_driver_request,
    _validate_auditable_method_budget,
    _validate_driver_did_not_mutate_backend,
    _validate_interaction_matches_backend,
)
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal, execution_scope


def _run_interactive_phase(
    spec: EpisodeSpec,
    method: InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    interaction: EpisodeInteraction,
    *,
    phase: _MethodPhaseState,
    driver_attempts: list[DriverAttemptEvidence],
    settling_attempt_count: int,
    episode_execution_id: str,
) -> None:
    """Record one interactive invocation before returning control for finalization."""

    phase.stage = EpisodeFailureStage.DRIVER
    request = _public_driver_request(
        spec,
        interaction.observation,
        remaining_policy_steps=interaction.remaining_policy_steps,
        call_index=0,
        episode_execution_id=episode_execution_id,
    )
    decision: DriverDecision | None = None
    attempt_error: str | None = None
    try:
        agent_outcome = method.run_episode(interaction)
        _validate_interaction_matches_backend(interaction, backend)
        agent_stop, usage, agent_evidence = _parse_driver_outcome(agent_outcome)
        stop_reason = _interactive_stop_reason(agent_stop)
        decision = DriverDecision(
            stop_reason=stop_reason,
            usage=usage,
            evidence={
                "execution_mode": "interactive",
                "action_attempt_start": settling_attempt_count,
                "action_attempt_end": settling_attempt_count + len(interaction.action_attempts),
                "agent_termination_reason": agent_stop,
                "agent": agent_evidence,
            },
        )
        # The Backend oracle and policy horizon outrank the Agent's stop reason.
        terminal = _classify_backend_terminal(
            benchmark=spec.task.benchmark,
            success=backend.success,
            terminated=backend.terminated,
            truncated=backend.truncated,
            termination_reason=backend.termination_reason,
            horizon_exhausted=interaction.horizon_exhausted,
        )
        if terminal is not None:
            phase.outcome, phase.terminal_reason = terminal
        elif not interaction.horizon_exhausted:
            if stop_reason is DriverStopReason.METHOD_BUDGET_EXHAUSTED:
                _validate_auditable_method_budget(agent_evidence)
            elif stop_reason is DriverStopReason.UNRECOVERABLE:
                raise RuntimeError("Agent runtime reported an unrecoverable termination")
            phase.failure_stage = EpisodeFailureStage.DRIVER
            phase.terminal_reason = f"driver_stop:{stop_reason.value}"
    except BaseException as exc:
        attempt_error = _exception_text(exc)
        if decision is None:
            evidence: dict[str, object] = {
                "execution_mode": "interactive",
                "action_attempt_start": settling_attempt_count,
                "action_attempt_end": settling_attempt_count + len(interaction.action_attempts),
                "controller_synthesized": True,
            }
            agent_failure = getattr(exc, "evidence", None)
            if isinstance(agent_failure, Mapping):
                evidence["agent"] = dict(agent_failure)
            decision = DriverDecision(
                stop_reason=DriverStopReason.UNRECOVERABLE,
                usage=getattr(exc, "usage", {}),
                evidence=evidence,
            )
        raise
    finally:
        # A malformed failure payload may prevent even a synthetic decision.
        if decision is not None:
            driver_attempts.append(
                DriverAttemptEvidence(
                    request=request,
                    decision=decision,
                    executed_actions=sum(item.consumed for item in interaction.action_attempts),
                    error=attempt_error,
                )
            )


def _run_decision_phase(
    spec: EpisodeSpec,
    backend: RobotBackend,
    interaction: EpisodeInteraction,
    *,
    phase: _MethodPhaseState,
    driver_attempts: list[DriverAttemptEvidence],
    journal: ExecutionJournal,
    episode_execution_id: str,
) -> Generator[DriverRequest, DriverDecision, None]:
    """Alternate Driver decisions and policy actions, retaining the active fault stage."""

    while not interaction.horizon_exhausted:
        phase.stage = EpisodeFailureStage.DRIVER
        request = _public_driver_request(
            spec,
            interaction.observation,
            remaining_policy_steps=interaction.remaining_policy_steps,
            call_index=len(driver_attempts),
            episode_execution_id=episode_execution_id,
        )
        decision = None
        attempt_error = None
        attempt_start = len(interaction.action_attempts)
        action_start = len(interaction.actions)
        cursor_before = interaction.policy_steps
        try:
            with execution_scope(journal, f"{episode_execution_id}/driver/{request.call_index}"):
                candidate_decision = yield request
            if isinstance(candidate_decision, DriverDecision):
                decision = candidate_decision
            _validate_driver_did_not_mutate_backend(
                backend,
                expected_steps=interaction.raw_step_origin + cursor_before,
                expected_observation=interaction.observation,
            )
            if (
                interaction.policy_steps != cursor_before
                or len(interaction.actions) != action_start
                or len(interaction.action_attempts) != attempt_start
            ):
                raise _EpisodeProtocolError(
                    "decision Driver mutated the EpisodeInteraction cursor", stage=phase.stage
                )
            if decision is None:
                response_type = (
                    f"{type(candidate_decision).__module__}.{type(candidate_decision).__qualname__}"
                )
                raise _EpisodeProtocolError(
                    f"driver.decide() must return DriverDecision, got {response_type}",
                    stage=phase.stage,
                )
            if decision.stop_reason is not None:
                phase.failure_stage = EpisodeFailureStage.DRIVER
                phase.terminal_reason = f"driver_stop:{decision.stop_reason.value}"
                if decision.stop_reason is DriverStopReason.METHOD_BUDGET_EXHAUSTED:
                    phase.validity = EpisodeValidity.EVIDENCE_INVALID
                    phase.error = (
                        "METHOD_BUDGET_EXHAUSTED cannot be scored without a predeclared "
                        "method budget and auditable exhaustion evidence"
                    )
                elif decision.stop_reason is DriverStopReason.UNRECOVERABLE:
                    phase.validity = EpisodeValidity.SYSTEM_INVALID
                    phase.error = "driver reported UNRECOVERABLE"
                attempt_error = phase.error
                break
            if len(decision.actions) != spec.prediction_horizon:
                raise _EpisodeProtocolError(
                    "driver ActionChunk length must equal prediction_horizon "
                    f"({spec.prediction_horizon}), got {len(decision.actions)}",
                    stage=phase.stage,
                )
            execute_count = min(spec.replan_steps, interaction.remaining_policy_steps)
            for action in decision.actions[:execute_count]:
                phase.stage = EpisodeFailureStage.POLICY
                with execution_scope(
                    journal, f"{episode_execution_id}/driver/{request.call_index}"
                ):
                    transition = interaction.execute_policy(action)
                terminal = _classify_backend_terminal(
                    benchmark=spec.task.benchmark,
                    success=transition.success,
                    terminated=transition.terminated,
                    truncated=transition.truncated,
                    termination_reason=transition.termination_reason,
                    horizon_exhausted=interaction.horizon_exhausted,
                )
                if terminal is not None:
                    phase.outcome, phase.terminal_reason = terminal
                    break
        except BaseException as exc:
            attempt_error = _exception_text(exc)
            raise
        finally:
            driver_attempts.append(
                DriverAttemptEvidence(
                    request=request,
                    decision=decision,
                    executed_actions=sum(
                        item.consumed for item in interaction.action_attempts[attempt_start:]
                    ),
                    error=attempt_error,
                )
            )
        if phase.terminal_reason is not None:
            break


def _project_policy_evidence(
    interaction: EpisodeInteraction | None,
) -> tuple[tuple[ActionEvidence, ...], tuple[ActionAttemptEvidence, ...]]:
    """Project the policy ledger once; settling and Driver records belong to the controller."""

    if interaction is None:
        return (), ()
    actions = tuple(
        ActionEvidence(
            phase=ActionPhase.POLICY,
            phase_index=item.policy_index,
            action=item.action,
            steps_before=item.raw_steps_before,
            transition=item.transition,
        )
        for item in interaction.actions
    )
    attempts = tuple(
        ActionAttemptEvidence(
            phase=ActionPhase.POLICY,
            phase_index=item.policy_index,
            action=item.action,
            steps_before=item.raw_steps_before,
            steps_after=item.raw_steps_after,
            transition=item.transition,
            error=item.error,
            backend_entered=item.backend_entered,
            failure_stage=item.failure_stage,
        )
        for item in interaction.action_attempts
    )
    return actions, attempts


def _parse_driver_outcome(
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
    if termination_reason in {
        "max_turns",
        "method_budget_exhausted",
        "context_exhausted_after_compaction",
    }:
        return DriverStopReason.METHOD_BUDGET_EXHAUSTED
    if termination_reason in {"completed", "final", "finish", "finished", "model_output"}:
        return DriverStopReason.COMPLETED
    # Infrastructure and novel Runtime/Environment exits must never become an
    # ordinary benchmark failure. The Backend oracle and policy-horizon checks
    # still take precedence in the controller before this STOP is interpreted.
    return DriverStopReason.UNRECOVERABLE
