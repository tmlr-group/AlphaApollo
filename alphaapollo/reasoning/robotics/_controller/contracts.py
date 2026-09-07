# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Episode specifications, driver contracts, and execution evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import require_json_value
from alphaapollo.common.execution.robotics.schemas import (
    PublicRobotObservation,
    RobotAction,
    RobotResetResult,
    RobotTask,
    RobotTransition,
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


# Compatibility view for callers inspecting valid decisions.
DriverCallEvidence = DriverAttemptEvidence


@dataclass(slots=True)
class _EpisodeEvidence:
    """Accumulate one Episode's evidence, including partially completed phases.

    ``stage`` identifies a failure's location; policy progress and Backend
    ownership remain exclusively with EpisodeInteraction.
    """

    spec: EpisodeSpec
    actions: list[ActionEvidence] = field(default_factory=list)
    action_attempts: list[ActionAttemptEvidence] = field(default_factory=list)
    driver_attempts: list[DriverAttemptEvidence] = field(default_factory=list)
    reset: RobotResetResult | None = None
    stage: EpisodeFailureStage = EpisodeFailureStage.RESET

    def result(
        self,
        *,
        validity: EpisodeValidity,
        outcome: EpisodeOutcome | None,
        failure_stage: EpisodeFailureStage | None,
        terminal_reason: str,
        error: str | None = None,
    ) -> EpisodeResult:
        """Freeze all evidence at the same boundary for every result exit."""

        return EpisodeResult(
            spec=self.spec,
            validity=validity,
            outcome=outcome,
            failure_stage=failure_stage,
            terminal_reason=terminal_reason,
            actions=tuple(self.actions),
            action_attempts=tuple(self.action_attempts),
            driver_attempts=tuple(self.driver_attempts),
            reset=self.reset,
            error=error,
        )

    def failure(self, *, stage: EpisodeFailureStage, reason: str) -> EpisodeResult:
        return self.result(
            validity=EpisodeValidity.VALID,
            outcome=EpisodeOutcome.FAILURE,
            failure_stage=stage,
            terminal_reason=reason,
        )
