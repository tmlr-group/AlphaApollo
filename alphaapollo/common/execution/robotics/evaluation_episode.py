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
    formal_scope: bool
    driver_identity: str
    task: RobotTask

    def __post_init__(self) -> None:
        for name in (
            "episode_id",
            "profile_id",
            "profile_digest",
            "suite",
            "task_uid",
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
        if not isinstance(self.formal_scope, bool):
            raise TypeError("$.formal_scope must be a bool")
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
            "formal_scope": self.formal_scope,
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
class RobotEvaluationDriver(Protocol):
    def decide(self, request: DriverRequest) -> DriverDecision: ...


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
    driver: RobotEvaluationDriver,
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

        policy_steps = 0
        call_index = 0
        while policy_steps < spec.policy_horizon:
            stage = EpisodeFailureStage.DRIVER
            request = _public_driver_request(
                spec,
                observation,
                remaining_policy_steps=spec.policy_horizon - policy_steps,
                call_index=call_index,
            )
            decision: DriverDecision | None = None
            executed = 0
            attempt_start = len(action_attempts)
            try:
                candidate_decision = driver.decide(request)
                if isinstance(candidate_decision, DriverDecision):
                    decision = candidate_decision
                _validate_driver_did_not_mutate_backend(
                    backend,
                    expected_steps=len(actions),
                    expected_observation=observation,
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
                    spec.policy_horizon - policy_steps,
                )
                for action in decision.actions[:execute_count]:
                    stage = EpisodeFailureStage.POLICY
                    evidence, transition = _execute_action(
                        backend,
                        action,
                        phase=ActionPhase.POLICY,
                        phase_index=policy_steps,
                        stage=stage,
                        attempts=action_attempts,
                    )
                    actions.append(evidence)
                    executed += 1
                    policy_steps += 1
                    observation = transition.observation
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
    "RobotEvaluationDriver",
    "run_robot_episode",
]
