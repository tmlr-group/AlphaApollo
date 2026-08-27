# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Execute exactly one profile-resolved robot Episode.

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

from alphaapollo.common.execution.robotics.protocol import RobotBackend
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)


class EpisodeValidity(str, Enum):
    VALID = "VALID"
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


@dataclass(frozen=True, slots=True)
class DriverRequest:
    episode: EpisodeSpec
    observation: RobotObservation
    prediction_horizon: int
    remaining_policy_steps: int
    call_index: int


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
class DriverCallEvidence:
    request: DriverRequest
    decision: DriverDecision
    executed_actions: int


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    spec: EpisodeSpec
    validity: EpisodeValidity
    outcome: EpisodeOutcome | None
    failure_stage: EpisodeFailureStage | None
    terminal_reason: str
    actions: tuple[ActionEvidence, ...]
    driver_calls: tuple[DriverCallEvidence, ...]
    error: str | None = None

    @property
    def correct(self) -> bool | None:
        if self.validity is not EpisodeValidity.VALID:
            return None
        return self.outcome is EpisodeOutcome.SUCCESS

    @property
    def policy_steps(self) -> int:
        return sum(action.phase is ActionPhase.POLICY for action in self.actions)


@runtime_checkable
class RobotEvaluationDriver(Protocol):
    def decide(self, request: DriverRequest) -> DriverDecision: ...


class _EpisodeProtocolError(RuntimeError):
    def __init__(self, message: str, *, stage: EpisodeFailureStage) -> None:
        self.stage = stage
        super().__init__(message)


def run_robot_episode(
    spec: EpisodeSpec,
    driver: RobotEvaluationDriver,
    backend: RobotBackend,
) -> EpisodeResult:
    """Run one Episode and turn all non-benchmark failures into invalid evidence."""

    if not isinstance(spec, EpisodeSpec):
        raise TypeError("spec must be an EpisodeSpec")
    actions: list[ActionEvidence] = []
    calls: list[DriverCallEvidence] = []
    stage = EpisodeFailureStage.RESET
    try:
        reset = backend.reset(
            spec.task,
            EpisodeResetContext(
                episode_id=spec.episode_id,
                initial_state_index=spec.initial_state_index,
                simulator_seed=spec.reset_seed,
            ),
        )
        if not isinstance(reset, RobotResetResult):
            raise _EpisodeProtocolError(
                "backend.reset() must return RobotResetResult", stage=EpisodeFailureStage.RESET
            )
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
        observation = reset.observation

        stage = EpisodeFailureStage.SETTLING
        for index in range(spec.settling_steps):
            evidence, transition = _execute_action(
                backend,
                spec.settling_action,
                phase=ActionPhase.SETTLING,
                phase_index=index,
                stage=stage,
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
            request = DriverRequest(
                episode=spec,
                observation=observation,
                prediction_horizon=spec.prediction_horizon,
                remaining_policy_steps=spec.policy_horizon - policy_steps,
                call_index=call_index,
            )
            try:
                decision = driver.decide(request)
            except (TypeError, ValueError) as exc:
                raise _EpisodeProtocolError(str(exc), stage=stage) from exc
            if not isinstance(decision, DriverDecision):
                raise _EpisodeProtocolError(
                    "driver.decide() must return DriverDecision", stage=stage
                )
            if decision.stop_reason is not None:
                calls.append(
                    DriverCallEvidence(request=request, decision=decision, executed_actions=0)
                )
                return _valid_failure(
                    spec,
                    actions,
                    calls,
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
            executed = 0
            for action in decision.actions[:execute_count]:
                stage = EpisodeFailureStage.POLICY
                evidence, transition = _execute_action(
                    backend,
                    action,
                    phase=ActionPhase.POLICY,
                    phase_index=policy_steps,
                    stage=stage,
                )
                actions.append(evidence)
                executed += 1
                policy_steps += 1
                observation = transition.observation
                if transition.success is True:
                    calls.append(
                        DriverCallEvidence(
                            request=request,
                            decision=decision,
                            executed_actions=executed,
                        )
                    )
                    return EpisodeResult(
                        spec=spec,
                        validity=EpisodeValidity.VALID,
                        outcome=EpisodeOutcome.SUCCESS,
                        failure_stage=None,
                        terminal_reason=transition.termination_reason or "task_success",
                        actions=tuple(actions),
                        driver_calls=tuple(calls),
                    )
                if transition.done:
                    calls.append(
                        DriverCallEvidence(
                            request=request,
                            decision=decision,
                            executed_actions=executed,
                        )
                    )
                    return _valid_failure(
                        spec,
                        actions,
                        calls,
                        stage=EpisodeFailureStage.POLICY,
                        reason=transition.termination_reason or "backend_terminal",
                    )
            calls.append(
                DriverCallEvidence(request=request, decision=decision, executed_actions=executed)
            )
            call_index += 1

        return _valid_failure(
            spec,
            actions,
            calls,
            stage=EpisodeFailureStage.HORIZON,
            reason="policy_horizon_exhausted",
        )
    except _EpisodeProtocolError as exc:
        return EpisodeResult(
            spec=spec,
            validity=EpisodeValidity.PROTOCOL_INVALID,
            outcome=None,
            failure_stage=exc.stage,
            terminal_reason="protocol_invalid",
            actions=tuple(actions),
            driver_calls=tuple(calls),
            error=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - invalid Episodes must remain evidence, not scores
        return EpisodeResult(
            spec=spec,
            validity=EpisodeValidity.SYSTEM_INVALID,
            outcome=None,
            failure_stage=stage,
            terminal_reason="system_invalid",
            actions=tuple(actions),
            driver_calls=tuple(calls),
            error=f"{type(exc).__name__}: {exc}",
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
) -> tuple[ActionEvidence, RobotTransition]:
    before = backend.steps_used
    transition = backend.execute(action)
    if not isinstance(transition, RobotTransition):
        raise _EpisodeProtocolError("backend.execute() must return RobotTransition", stage=stage)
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
    return (
        ActionEvidence(
            phase=phase,
            phase_index=phase_index,
            action=action,
            steps_before=before,
            transition=transition,
        ),
        transition,
    )


def _valid_failure(
    spec: EpisodeSpec,
    actions: Sequence[ActionEvidence],
    calls: Sequence[DriverCallEvidence],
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
        driver_calls=tuple(calls),
    )


__all__ = [
    "ActionEvidence",
    "ActionPhase",
    "DriverCallEvidence",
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
