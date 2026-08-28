# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Execute exactly one profile-resolved robot evaluation Episode.

This module owns no YAML, Suite scheduling, persistence, or reporting. Its only
inputs are immutable values already selected by the Workflow layer plus a
Driver and Backend implementing the public robotics contracts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import require_json_value
from alphaapollo.common.execution.robotics.protocol import (
    RobotBackend,
    RobotEvidenceError,
    RobotProtocolError,
)
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    PublicRobotObservation,
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
    to_public_robot_observation,
)
from alphaapollo.reasoning.robotics.interaction import EpisodeInteraction


class EpisodeValidity(str, Enum):
    VALID = "VALID"
    EVIDENCE_INVALID = "EVIDENCE_INVALID"
    PROTOCOL_INVALID = "PROTOCOL_INVALID"
    SYSTEM_INVALID = "SYSTEM_INVALID"


class EpisodeOutcome(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


class EpisodeFailureStage(str, Enum):
    RESET = "reset"
    SETTLING = "settling"
    DRIVER = "driver"
    POLICY = "policy"
    HORIZON = "horizon"


class DriverStopReason(str, Enum):
    COMPLETED = "completed"
    METHOD_BUDGET_EXHAUSTED = "method_budget_exhausted"
    UNRECOVERABLE = "unrecoverable"


class ActionPhase(str, Enum):
    SETTLING = "settling"
    POLICY = "policy"


def _non_empty(value: object, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value


def _non_negative_int(value: object, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{path} must be a non-negative int")
    return value


def _positive_int(value: object, *, path: str) -> int:
    value = _non_negative_int(value, path=path)
    if value == 0:
        raise ValueError(f"{path} must be positive")
    return value


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _copy_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _copy_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy_json(item) for item in value]
    return value


def _json_evidence(value: Mapping[str, object], *, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = _copy_json(value)
    require_json_value(copied, path=path)
    return _freeze_json(copied)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    episode_id: str
    profile_id: str
    profile_digest: str
    suite: str
    task_uid: str
    task_index: int
    rollout_index: int
    initial_state_index: int
    reset_seed: int
    simulator_seed_scope: str
    settling_action: RobotAction
    settling_steps: int
    prediction_horizon: int
    replan_steps: int
    policy_horizon: int
    requested_scope: str
    formal_scope: bool
    run_manifest_digest: str
    driver_identity: str
    task: RobotTask

    def __post_init__(self) -> None:
        for name in (
            "episode_id",
            "profile_id",
            "profile_digest",
            "suite",
            "task_uid",
            "requested_scope",
            "run_manifest_digest",
            "driver_identity",
            "simulator_seed_scope",
        ):
            object.__setattr__(self, name, _non_empty(getattr(self, name), path=f"$.{name}"))
        for name in ("task_index", "rollout_index", "initial_state_index", "reset_seed"):
            _non_negative_int(getattr(self, name), path=f"$.{name}")
        for name in ("settling_steps", "prediction_horizon", "replan_steps", "policy_horizon"):
            _positive_int(getattr(self, name), path=f"$.{name}")
        if self.replan_steps > self.prediction_horizon:
            raise ValueError("$.replan_steps cannot exceed $.prediction_horizon")
        if self.requested_scope not in {"diagnostic", "formal"}:
            raise ValueError("$.requested_scope must be 'diagnostic' or 'formal'")
        if not isinstance(self.formal_scope, bool):
            raise TypeError("$.formal_scope must be a bool")
        if self.formal_scope and self.requested_scope != "formal":
            raise ValueError("$.formal_scope requires $.requested_scope='formal'")
        if len(self.run_manifest_digest) != 64 or any(
            character not in "0123456789abcdef" for character in self.run_manifest_digest
        ):
            raise ValueError("$.run_manifest_digest must be a lowercase SHA-256 digest")
        if not isinstance(self.settling_action, RobotAction):
            raise TypeError("$.settling_action must be a RobotAction")
        if not isinstance(self.task, RobotTask):
            raise TypeError("$.task must be a RobotTask")

    def to_dict(self) -> dict[str, object]:
        """Return the complete result-affecting Episode identity."""

        return {
            "episode_id": self.episode_id,
            "profile_id": self.profile_id,
            "profile_digest": self.profile_digest,
            "suite": self.suite,
            "task_uid": self.task_uid,
            "task_index": self.task_index,
            "rollout_index": self.rollout_index,
            "initial_state_index": self.initial_state_index,
            "reset_seed": self.reset_seed,
            "simulator_seed_scope": self.simulator_seed_scope,
            "settling_action": self.settling_action.to_dict(),
            "settling_steps": self.settling_steps,
            "prediction_horizon": self.prediction_horizon,
            "replan_steps": self.replan_steps,
            "policy_horizon": self.policy_horizon,
            "requested_scope": self.requested_scope,
            "formal_scope": self.formal_scope,
            "run_manifest_digest": self.run_manifest_digest,
            "driver_identity": self.driver_identity,
            "task": self.task.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class DriverRequest:
    """Public-by-construction input for one evaluation Driver call.

    The evaluator retains the private ``EpisodeSpec`` and raw Backend
    observation. A Driver receives only the public instruction, schedule
    identity needed for correlation, and the established public observation
    DTO from Issue #292.
    """

    episode_id: str
    instruction: str
    suite: str
    task_index: int
    rollout_index: int
    initial_state_index: int
    observation: PublicRobotObservation
    prediction_horizon: int
    remaining_policy_steps: int
    call_index: int

    def __post_init__(self) -> None:
        for name in ("episode_id", "instruction", "suite"):
            object.__setattr__(self, name, _non_empty(getattr(self, name), path=f"$.{name}"))
        for name in ("task_index", "rollout_index", "initial_state_index", "call_index"):
            _non_negative_int(getattr(self, name), path=f"$.{name}")
        for name in ("prediction_horizon", "remaining_policy_steps"):
            _positive_int(getattr(self, name), path=f"$.{name}")
        if not isinstance(self.observation, PublicRobotObservation):
            raise TypeError("$.observation must be a PublicRobotObservation")


@dataclass(frozen=True, slots=True)
class DriverDecision:
    actions: tuple[RobotAction, ...] | Sequence[RobotAction] = ()
    stop_reason: DriverStopReason | str | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    evidence: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.actions, (str, bytes)) or not isinstance(self.actions, Sequence):
            raise TypeError("driver actions must be a sequence")
        actions = tuple(self.actions)
        if any(not isinstance(action, RobotAction) for action in actions):
            raise TypeError("driver actions must contain RobotAction values")
        reason = self.stop_reason
        if reason is not None:
            try:
                reason = DriverStopReason(reason)
            except ValueError as exc:
                raise ValueError(f"unsupported driver stop reason {reason!r}") from exc
        if bool(actions) == (reason is not None):
            raise ValueError("driver decision must contain actions or a typed STOP, not both")
        usage: dict[str, int] = {}
        if not isinstance(self.usage, Mapping):
            raise TypeError("driver usage must be a mapping")
        for key, value in self.usage.items():
            _non_empty(key, path="$.usage key")
            usage[key] = _non_negative_int(value, path=f"$.usage.{key}")
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "stop_reason", reason)
        object.__setattr__(self, "usage", MappingProxyType(usage))
        object.__setattr__(self, "evidence", _json_evidence(self.evidence, path="$.evidence"))


@dataclass(frozen=True, slots=True)
class ActionEvidence:
    phase: ActionPhase
    phase_index: int
    action: RobotAction
    steps_before: int
    transition: RobotTransition


@dataclass(frozen=True, slots=True)
class ActionAttemptEvidence:
    """One Backend call, including attempts that failed after consuming a step."""

    phase: ActionPhase
    phase_index: int
    action: RobotAction
    steps_before: int
    steps_after: int | None
    transition: RobotTransition | None
    error: str | None

    @property
    def consumed(self) -> bool:
        return self.steps_after == self.steps_before + 1


@dataclass(frozen=True, slots=True)
class DriverAttemptEvidence:
    """One Driver invocation, including calls without a valid decision."""

    request: DriverRequest
    decision: DriverDecision | None
    executed_actions: int
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, DriverRequest):
            raise TypeError("$.request must be a DriverRequest")
        if self.decision is not None and not isinstance(self.decision, DriverDecision):
            raise TypeError("$.decision must be a DriverDecision or None")
        _non_negative_int(self.executed_actions, path="$.executed_actions")
        if self.decision is None and self.executed_actions:
            raise ValueError("a Driver attempt without a decision cannot execute actions")
        if self.error is not None:
            _non_empty(self.error, path="$.error")


# Backward-compatible name for consumers that only inspect valid decisions.
DriverCallEvidence = DriverAttemptEvidence


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    spec: EpisodeSpec
    validity: EpisodeValidity
    outcome: EpisodeOutcome | None
    failure_stage: EpisodeFailureStage | None
    terminal_reason: str
    actions: tuple[ActionEvidence, ...]
    action_attempts: tuple[ActionAttemptEvidence, ...]
    driver_attempts: tuple[DriverAttemptEvidence, ...]
    error: str | None = None
    reset: RobotResetResult | None = None

    def __post_init__(self) -> None:
        if self.reset is not None and not isinstance(self.reset, RobotResetResult):
            raise TypeError("$.reset must be a RobotResetResult or None")
        reset_failed = self.failure_stage is EpisodeFailureStage.RESET and self.validity in {
            EpisodeValidity.EVIDENCE_INVALID,
            EpisodeValidity.PROTOCOL_INVALID,
            EpisodeValidity.SYSTEM_INVALID,
        }
        if self.reset is None and not reset_failed:
            raise ValueError(
                "$.reset may be absent only when reset failed before returning evidence"
            )

    @property
    def correct(self) -> bool | None:
        if self.validity is not EpisodeValidity.VALID:
            return None
        return self.outcome is EpisodeOutcome.SUCCESS

    @property
    def driver_calls(self) -> tuple[DriverAttemptEvidence, ...]:
        """Return the compatibility view of attempts with a valid decision."""

        return tuple(attempt for attempt in self.driver_attempts if attempt.decision is not None)

    @property
    def policy_steps(self) -> int:
        return sum(
            attempt.phase is ActionPhase.POLICY and attempt.consumed
            for attempt in self.action_attempts
        )


@runtime_checkable
class RoboticsEvaluationMethod(Protocol):
    def decide(self, request: DriverRequest) -> DriverDecision: ...


@runtime_checkable
class InteractiveRoboticsEvaluationMethod(Protocol):
    """Method that runs one Agent episode through controller-owned interaction."""

    def run_episode(self, interaction: EpisodeInteraction) -> object: ...


class _EpisodeProtocolError(RuntimeError):
    def __init__(self, message: str, *, stage: EpisodeFailureStage) -> None:
        self.stage = stage
        super().__init__(message)


class _EpisodeEvidenceError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        stage: EpisodeFailureStage = EpisodeFailureStage.RESET,
    ) -> None:
        self.stage = stage
        super().__init__(message)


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


def run_robot_episode(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
) -> EpisodeResult:
    """Run one Episode and turn all non-benchmark failures into invalid evidence."""

    if not isinstance(spec, EpisodeSpec):
        raise TypeError("spec must be an EpisodeSpec")
    actions: list[ActionEvidence] = []
    action_attempts: list[ActionAttemptEvidence] = []
    driver_attempts: list[DriverAttemptEvidence] = []
    reset: RobotResetResult | None = None
    stage = EpisodeFailureStage.RESET
    try:
        reset_context = EpisodeResetContext(
            episode_id=spec.episode_id,
            initial_state_index=spec.initial_state_index,
            simulator_seed=spec.reset_seed,
        )
        candidate_reset = backend.reset(
            spec.task,
            reset_context,
        )
        if not isinstance(candidate_reset, RobotResetResult):
            raise _EpisodeProtocolError(
                "backend.reset() must return RobotResetResult", stage=EpisodeFailureStage.RESET
            )
        reset = candidate_reset
        _validate_backend_state(backend, expected_steps=0, stage=EpisodeFailureStage.RESET)
        observed = backend.observe()
        if not isinstance(observed, RobotObservation) or observed != reset.observation:
            raise _EpisodeProtocolError(
                "backend.observe() must reproduce the reset observation",
                stage=EpisodeFailureStage.RESET,
            )
        if backend.terminated or backend.truncated or backend.success is not None:
            raise _EpisodeProtocolError(
                "reset must be non-terminal with unknown success",
                stage=EpisodeFailureStage.RESET,
            )
        if spec.formal_scope:
            _validate_formal_reset_evidence(spec, reset, reset_context)
        observation = reset.observation

        stage = EpisodeFailureStage.SETTLING
        for index in range(spec.settling_steps):
            evidence, transition = _execute_action(
                backend,
                spec.settling_action,
                phase=ActionPhase.SETTLING,
                phase_index=index,
                stage=stage,
                attempts=action_attempts,
            )
            actions.append(evidence)
            observation = transition.observation
            if transition.done or transition.success is not None:
                raise _EpisodeProtocolError(
                    "settling must not terminate or decide benchmark success",
                    stage=EpisodeFailureStage.SETTLING,
                )

        interaction = EpisodeInteraction(
            backend=backend,
            task=spec.task,
            reset_context=reset_context,
            reset=reset,
            observation=observation,
            policy_horizon=spec.policy_horizon,
        )

        if isinstance(method, InteractiveRoboticsEvaluationMethod):
            stage = EpisodeFailureStage.DRIVER
            request = _public_driver_request(
                spec,
                interaction.observation,
                remaining_policy_steps=interaction.remaining_policy_steps,
                call_index=0,
            )
            interaction_action_start = len(interaction.actions)
            interaction_attempt_start = len(interaction.action_attempts)
            episode_attempt_start = len(action_attempts)
            decision: DriverDecision | None = None
            try:
                outcome = method.run_episode(interaction)
                _validate_interaction_matches_backend(interaction, backend)
                termination_reason, usage, outcome_evidence = _interactive_outcome(outcome)
                _append_interaction_evidence(
                    interaction,
                    actions=actions,
                    attempts=action_attempts,
                    action_start=interaction_action_start,
                    attempt_start=interaction_attempt_start,
                )
                executed = sum(
                    attempt.consumed for attempt in action_attempts[episode_attempt_start:]
                )
                stop_reason = _interactive_stop_reason(termination_reason)
                decision = DriverDecision(
                    stop_reason=stop_reason,
                    usage=usage,
                    evidence={
                        "execution_mode": "interactive",
                        "action_attempt_start": episode_attempt_start,
                        "action_attempt_end": len(action_attempts),
                        "agent_termination_reason": termination_reason,
                        "agent": outcome_evidence,
                    },
                )
                driver_attempts.append(
                    DriverAttemptEvidence(
                        request=request,
                        decision=decision,
                        executed_actions=executed,
                        error=None,
                    )
                )

                # Real Backend state is the only success oracle. Agent finish is
                # advisory and the policy horizon belongs to the controller.
                if backend.success is True:
                    return EpisodeResult(
                        spec=spec,
                        validity=EpisodeValidity.VALID,
                        outcome=EpisodeOutcome.SUCCESS,
                        failure_stage=None,
                        terminal_reason=backend.termination_reason or "task_success",
                        actions=tuple(actions),
                        action_attempts=tuple(action_attempts),
                        driver_attempts=tuple(driver_attempts),
                        reset=reset,
                    )
                if backend.terminated or backend.truncated:
                    raise _EpisodeProtocolError(
                        "backend terminated without benchmark success before the "
                        "evaluator-owned policy horizon",
                        stage=EpisodeFailureStage.POLICY,
                    )
                if interaction.horizon_exhausted:
                    return _valid_failure(
                        spec,
                        actions,
                        action_attempts,
                        driver_attempts,
                        reset,
                        stage=EpisodeFailureStage.HORIZON,
                        reason="policy_horizon_exhausted",
                    )
                if stop_reason is DriverStopReason.METHOD_BUDGET_EXHAUSTED:
                    _validate_auditable_method_budget(outcome_evidence)
                    return _valid_failure(
                        spec,
                        actions,
                        action_attempts,
                        driver_attempts,
                        reset,
                        stage=EpisodeFailureStage.DRIVER,
                        reason="driver_stop:method_budget_exhausted",
                    )
                if stop_reason is DriverStopReason.UNRECOVERABLE:
                    raise RuntimeError("Agent runtime reported an unrecoverable termination")
                return _valid_failure(
                    spec,
                    actions,
                    action_attempts,
                    driver_attempts,
                    reset,
                    stage=EpisodeFailureStage.DRIVER,
                    reason=f"driver_stop:{stop_reason.value}",
                )
            except BaseException as exc:
                _append_interaction_evidence(
                    interaction,
                    actions=actions,
                    attempts=action_attempts,
                    action_start=interaction_action_start,
                    attempt_start=interaction_attempt_start,
                )
                executed = sum(
                    attempt.consumed for attempt in action_attempts[episode_attempt_start:]
                )
                if decision is None:
                    synthesized_evidence: dict[str, object] = {
                        "execution_mode": "interactive",
                        "action_attempt_start": episode_attempt_start,
                        "action_attempt_end": len(action_attempts),
                        "controller_synthesized": True,
                    }
                    failure_evidence = getattr(exc, "evidence", None)
                    if isinstance(failure_evidence, Mapping):
                        synthesized_evidence["agent"] = dict(failure_evidence)
                    decision = DriverDecision(
                        stop_reason=DriverStopReason.UNRECOVERABLE,
                        evidence=synthesized_evidence,
                    )
                    driver_attempts.append(
                        DriverAttemptEvidence(
                            request=request,
                            decision=decision,
                            executed_actions=executed,
                            error=_exception_text(exc),
                        )
                    )
                elif driver_attempts and driver_attempts[-1].decision is decision:
                    previous = driver_attempts.pop()
                    driver_attempts.append(
                        DriverAttemptEvidence(
                            request=previous.request,
                            decision=previous.decision,
                            executed_actions=previous.executed_actions,
                            error=_exception_text(exc),
                        )
                    )
                raise

        call_index = 0
        while not interaction.horizon_exhausted:
            stage = EpisodeFailureStage.DRIVER
            request = _public_driver_request(
                spec,
                interaction.observation,
                remaining_policy_steps=interaction.remaining_policy_steps,
                call_index=call_index,
            )
            decision: DriverDecision | None = None
            executed = 0
            attempt_start = len(action_attempts)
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
                        "decision Driver mutated the EpisodeInteraction cursor",
                        stage=stage,
                    )
                if decision is None:
                    response_type = (
                        f"{type(candidate_decision).__module__}."
                        f"{type(candidate_decision).__qualname__}"
                    )
                    raise _EpisodeProtocolError(
                        f"driver.decide() must return DriverDecision, got {response_type}",
                        stage=stage,
                    )
                if decision.stop_reason is not None:
                    if decision.stop_reason is DriverStopReason.METHOD_BUDGET_EXHAUSTED:
                        error = (
                            "METHOD_BUDGET_EXHAUSTED cannot be scored without a predeclared "
                            "method budget and auditable exhaustion evidence"
                        )
                        driver_attempts.append(
                            DriverAttemptEvidence(
                                request=request,
                                decision=decision,
                                executed_actions=0,
                                error=error,
                            )
                        )
                        return EpisodeResult(
                            spec=spec,
                            validity=EpisodeValidity.EVIDENCE_INVALID,
                            outcome=None,
                            failure_stage=EpisodeFailureStage.DRIVER,
                            terminal_reason="driver_stop:method_budget_exhausted",
                            actions=tuple(actions),
                            action_attempts=tuple(action_attempts),
                            driver_attempts=tuple(driver_attempts),
                            error=error,
                            reset=reset,
                        )
                    if decision.stop_reason is DriverStopReason.UNRECOVERABLE:
                        error = "driver reported UNRECOVERABLE"
                        driver_attempts.append(
                            DriverAttemptEvidence(
                                request=request,
                                decision=decision,
                                executed_actions=0,
                                error=error,
                            )
                        )
                        return EpisodeResult(
                            spec=spec,
                            validity=EpisodeValidity.SYSTEM_INVALID,
                            outcome=None,
                            failure_stage=EpisodeFailureStage.DRIVER,
                            terminal_reason="driver_stop:unrecoverable",
                            actions=tuple(actions),
                            action_attempts=tuple(action_attempts),
                            driver_attempts=tuple(driver_attempts),
                            error=error,
                            reset=reset,
                        )
                    driver_attempts.append(
                        DriverAttemptEvidence(
                            request=request,
                            decision=decision,
                            executed_actions=0,
                            error=None,
                        )
                    )
                    return _valid_failure(
                        spec,
                        actions,
                        action_attempts,
                        driver_attempts,
                        reset,
                        stage=EpisodeFailureStage.DRIVER,
                        reason=f"driver_stop:{decision.stop_reason.value}",
                    )
                if len(decision.actions) != spec.prediction_horizon:
                    raise _EpisodeProtocolError(
                        "driver ActionChunk length must equal prediction_horizon "
                        f"({spec.prediction_horizon}), got {len(decision.actions)}",
                        stage=stage,
                    )

                execute_count = min(
                    spec.replan_steps,
                    interaction.remaining_policy_steps,
                )
                for action in decision.actions[:execute_count]:
                    stage = EpisodeFailureStage.POLICY
                    before_attempts = len(interaction.action_attempts)
                    before_actions = len(interaction.actions)
                    try:
                        transition = interaction.execute_policy(action)
                    finally:
                        _append_interaction_evidence(
                            interaction,
                            actions=actions,
                            attempts=action_attempts,
                            action_start=before_actions,
                            attempt_start=before_attempts,
                        )
                    executed += 1
                    if transition.success is True:
                        driver_attempts.append(
                            DriverAttemptEvidence(
                                request=request,
                                decision=decision,
                                executed_actions=executed,
                                error=None,
                            )
                        )
                        return EpisodeResult(
                            spec=spec,
                            validity=EpisodeValidity.VALID,
                            outcome=EpisodeOutcome.SUCCESS,
                            failure_stage=None,
                            terminal_reason=transition.termination_reason or "task_success",
                            actions=tuple(actions),
                            action_attempts=tuple(action_attempts),
                            driver_attempts=tuple(driver_attempts),
                            reset=reset,
                        )
                    if transition.done:
                        raise _EpisodeProtocolError(
                            "backend terminated without benchmark success before the "
                            "evaluator-owned policy horizon",
                            stage=EpisodeFailureStage.POLICY,
                        )
            except BaseException as exc:
                executed = sum(attempt.consumed for attempt in action_attempts[attempt_start:])
                driver_attempts.append(
                    DriverAttemptEvidence(
                        request=request,
                        decision=decision,
                        executed_actions=executed,
                        error=_exception_text(exc),
                    )
                )
                raise
            driver_attempts.append(
                DriverAttemptEvidence(
                    request=request,
                    decision=decision,
                    executed_actions=executed,
                    error=None,
                )
            )
            call_index += 1

        return _valid_failure(
            spec,
            actions,
            action_attempts,
            driver_attempts,
            reset,
            stage=EpisodeFailureStage.HORIZON,
            reason="policy_horizon_exhausted",
        )
    except _EpisodeEvidenceError as exc:
        return EpisodeResult(
            spec=spec,
            validity=EpisodeValidity.EVIDENCE_INVALID,
            outcome=None,
            failure_stage=exc.stage,
            terminal_reason="evidence_invalid",
            actions=tuple(actions),
            action_attempts=tuple(action_attempts),
            driver_attempts=tuple(driver_attempts),
            error=str(exc),
            reset=reset,
        )
    except _EpisodeProtocolError as exc:
        return EpisodeResult(
            spec=spec,
            validity=EpisodeValidity.PROTOCOL_INVALID,
            outcome=None,
            failure_stage=exc.stage,
            terminal_reason="protocol_invalid",
            actions=tuple(actions),
            action_attempts=tuple(action_attempts),
            driver_attempts=tuple(driver_attempts),
            error=str(exc),
            reset=reset,
        )
    except RobotEvidenceError as exc:
        return EpisodeResult(
            spec=spec,
            validity=EpisodeValidity.EVIDENCE_INVALID,
            outcome=None,
            failure_stage=stage,
            terminal_reason="evidence_invalid",
            actions=tuple(actions),
            action_attempts=tuple(action_attempts),
            driver_attempts=tuple(driver_attempts),
            error=str(exc),
            reset=reset,
        )
    except RobotProtocolError as exc:
        return EpisodeResult(
            spec=spec,
            validity=EpisodeValidity.PROTOCOL_INVALID,
            outcome=None,
            failure_stage=stage,
            terminal_reason="protocol_invalid",
            actions=tuple(actions),
            action_attempts=tuple(action_attempts),
            driver_attempts=tuple(driver_attempts),
            error=str(exc),
            reset=reset,
        )
    except Exception as exc:  # noqa: BLE001 - invalid Episodes must remain evidence, not scores
        return EpisodeResult(
            spec=spec,
            validity=EpisodeValidity.SYSTEM_INVALID,
            outcome=None,
            failure_stage=stage,
            terminal_reason="system_invalid",
            actions=tuple(actions),
            action_attempts=tuple(action_attempts),
            driver_attempts=tuple(driver_attempts),
            error=f"{type(exc).__name__}: {exc}",
            reset=reset,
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


def _validate_formal_reset_evidence(
    spec: EpisodeSpec,
    reset: RobotResetResult,
    context: EpisodeResetContext,
) -> None:
    """Reject formal Episodes whose reset provenance cannot be audited."""

    info = reset.info
    expected_context = context.to_dict()
    if "reset_context" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing reset_context")
    if info["reset_context"] != expected_context:
        raise _EpisodeProtocolError(
            "formal reset evidence reset_context does not match the scheduled Episode",
            stage=EpisodeFailureStage.RESET,
        )

    if "initial_success" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing initial_success")
    if info["initial_success"] is not False:
        raise _EpisodeProtocolError(
            "formal reset evidence must record initial_success=false",
            stage=EpisodeFailureStage.RESET,
        )

    if "initial_states_available" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing initial_states_available")
    available = info["initial_states_available"]
    if (
        isinstance(available, bool)
        or not isinstance(available, int)
        or available <= spec.initial_state_index
    ):
        raise _EpisodeProtocolError(
            "formal reset selected an unavailable Initial State",
            stage=EpisodeFailureStage.RESET,
        )

    if "seed_lifecycle" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing seed_lifecycle")
    lifecycle = info["seed_lifecycle"]
    if not isinstance(lifecycle, Mapping):
        raise _EpisodeProtocolError(
            "formal reset seed_lifecycle must be a mapping",
            stage=EpisodeFailureStage.RESET,
        )
    missing_lifecycle = sorted(
        {
            "simulator_seed_applied",
            "environment_reused",
            "seed_scope",
        }
        - set(lifecycle)
    )
    if missing_lifecycle:
        raise _EpisodeEvidenceError(
            f"formal reset seed_lifecycle is missing fields: {missing_lifecycle}"
        )
    applied = lifecycle["simulator_seed_applied"]
    reused = lifecycle["environment_reused"]
    seed_scope = lifecycle["seed_scope"]
    if not isinstance(applied, bool) or not isinstance(reused, bool):
        raise _EpisodeProtocolError(
            "formal reset seed_lifecycle application and reuse flags must be booleans",
            stage=EpisodeFailureStage.RESET,
        )
    if seed_scope != spec.simulator_seed_scope:
        raise _EpisodeProtocolError(
            "formal reset seed_scope does not match the evaluation Profile",
            stage=EpisodeFailureStage.RESET,
        )
    if seed_scope == "task_environment":
        expected_applied = spec.rollout_index == 0
        expected_reused = spec.rollout_index > 0
        if applied is not expected_applied or reused is not expected_reused:
            raise _EpisodeProtocolError(
                "formal task_environment seed evidence must apply the seed only for "
                "rollout 0 and reuse that Task environment for later rollouts",
                stage=EpisodeFailureStage.RESET,
            )
    if seed_scope == "episode" and not applied:
        raise _EpisodeProtocolError(
            "formal per-Episode seed evidence must apply the Simulator seed at reset",
            stage=EpisodeFailureStage.RESET,
        )

    if "environment" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing environment identity")
    environment = info["environment"]
    if not isinstance(environment, Mapping):
        raise _EpisodeProtocolError(
            "formal reset environment identity must be a mapping",
            stage=EpisodeFailureStage.RESET,
        )
    expected_environment = {
        "benchmark": spec.task.benchmark,
        "task_id": spec.task.task_id,
        "environment_version": spec.task.environment_version,
        "reset_context": expected_context,
        "seed_lifecycle": lifecycle,
    }
    for key, expected in expected_environment.items():
        if key not in environment:
            raise _EpisodeEvidenceError(f"formal reset environment evidence is missing {key!r}")
        if environment[key] != expected:
            raise _EpisodeProtocolError(
                f"formal reset environment evidence {key!r} does not match the Episode",
                stage=EpisodeFailureStage.RESET,
            )

    if "runtime_provenance" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing runtime_provenance")
    provenance = info["runtime_provenance"]
    if not isinstance(provenance, Mapping):
        raise _EpisodeProtocolError(
            "formal reset runtime_provenance must be a mapping",
            stage=EpisodeFailureStage.RESET,
        )
    source_revision = spec.task.backend_metadata.get("source_revision")
    if not isinstance(source_revision, str) or not source_revision.strip():
        raise _EpisodeEvidenceError("formal task evidence is missing a prepared source_revision")
    for key in ("benchmark", "revision"):
        if key not in provenance:
            raise _EpisodeEvidenceError(f"formal runtime_provenance is missing {key!r}")
    if provenance["benchmark"] != spec.task.benchmark:
        raise _EpisodeProtocolError(
            "formal runtime benchmark does not match the prepared task benchmark",
            stage=EpisodeFailureStage.RESET,
        )
    if provenance["revision"] != source_revision:
        raise _EpisodeProtocolError(
            "formal runtime revision does not match the prepared task source_revision",
            stage=EpisodeFailureStage.RESET,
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


def _validate_backend_state(
    backend: RobotBackend,
    *,
    expected_steps: int,
    stage: EpisodeFailureStage,
) -> None:
    if backend.steps_used != expected_steps:
        raise _EpisodeProtocolError(
            f"backend cumulative steps must be {expected_steps}, got {backend.steps_used}",
            stage=stage,
        )


def _execute_action(
    backend: RobotBackend,
    action: RobotAction,
    *,
    phase: ActionPhase,
    phase_index: int,
    stage: EpisodeFailureStage,
    attempts: list[ActionAttemptEvidence],
) -> tuple[ActionEvidence, RobotTransition]:
    before = backend.steps_used
    transition: RobotTransition | None = None
    try:
        candidate = backend.execute(action)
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
        if (
            transition.terminated != backend.terminated
            or transition.truncated != backend.truncated
            or transition.success != backend.success
            or transition.termination_reason != backend.termination_reason
        ):
            raise _EpisodeProtocolError(
                "RobotTransition disagrees with authoritative Backend state", stage=stage
            )
    except Exception as exc:
        attempts.append(
            ActionAttemptEvidence(
                phase=phase,
                phase_index=phase_index,
                action=action,
                steps_before=before,
                steps_after=_backend_steps_after_failure(backend),
                transition=transition,
                error=f"{type(exc).__name__}: {exc}",
            )
        )
        raise

    evidence = ActionEvidence(
        phase=phase,
        phase_index=phase_index,
        action=action,
        steps_before=before,
        transition=transition,
    )
    attempts.append(
        ActionAttemptEvidence(
            phase=phase,
            phase_index=phase_index,
            action=action,
            steps_before=before,
            steps_after=after,
            transition=transition,
            error=None,
        )
    )
    return evidence, transition


def _backend_steps_after_failure(backend: RobotBackend) -> int | None:
    try:
        return backend.steps_used
    except Exception:  # noqa: BLE001 - preserve the original execution failure
        return None


def _exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _valid_failure(
    spec: EpisodeSpec,
    actions: Sequence[ActionEvidence],
    action_attempts: Sequence[ActionAttemptEvidence],
    driver_attempts: Sequence[DriverAttemptEvidence],
    reset: RobotResetResult,
    *,
    stage: EpisodeFailureStage,
    reason: str,
) -> EpisodeResult:
    return EpisodeResult(
        spec=spec,
        validity=EpisodeValidity.VALID,
        outcome=EpisodeOutcome.FAILURE,
        failure_stage=stage,
        terminal_reason=reason,
        actions=tuple(actions),
        action_attempts=tuple(action_attempts),
        driver_attempts=tuple(driver_attempts),
        reset=reset,
    )


__all__ = [
    "ActionEvidence",
    "ActionAttemptEvidence",
    "ActionPhase",
    "DriverCallEvidence",
    "DriverAttemptEvidence",
    "DriverDecision",
    "DriverRequest",
    "DriverStopReason",
    "EpisodeFailureStage",
    "EpisodeOutcome",
    "EpisodeResult",
    "EpisodeSpec",
    "EpisodeValidity",
    "InteractiveRoboticsEvaluationMethod",
    "RoboticsEvaluationMethod",
    "run_robot_episode",
]
