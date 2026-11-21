# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Execute exactly one profile-resolved robot evaluation Episode.

This module owns no YAML, Suite scheduling, persistence, or reporting. Its only
inputs are immutable values already selected by the Workflow layer plus a
Driver and Backend implementing the public robotics contracts. Policy records
stay in EpisodeInteraction until result construction; this module records
settling and completes each Driver attempt before assembling the result.
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Protocol, runtime_checkable
from uuid import uuid4

from alphacore.artifacts.schemas import require_json_value
from alphacore.environments.robotics.protocol import (
    RobotActionCapabilityProvider,
    RobotBackend,
    RobotEvidenceError,
    RobotProtocolError,
    read_robot_action_capabilities,
)
from alphacore.environments.robotics.schemas import (
    EpisodeResetContext,
    PublicRobotObservation,
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
    to_public_robot_observation,
)

from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction, _EpisodeDeadline
from alphaapollo.domains.robotics.runtime.evidence import (
    ExecutionJournal,
    execution_scope,
    occurrence,
)
from alphaapollo.reasoning.model_call_clock import ModelCallClock, activate_model_call_clock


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
    FINALIZATION = "finalization"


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
    episode_timeout_s: int | None = None
    #: Pause the Episode deadline while a reporting agent waits on a model call.
    episode_timeout_excludes_model_calls: bool = False

    def __post_init__(self) -> None:
        if self.episode_timeout_s is not None:
            _positive_int(self.episode_timeout_s, path="$.episode_timeout_s")
        if not isinstance(self.episode_timeout_excludes_model_calls, bool):
            raise TypeError("$.episode_timeout_excludes_model_calls must be a bool")
        if self.episode_timeout_excludes_model_calls and self.episode_timeout_s is None:
            raise ValueError("$.episode_timeout_excludes_model_calls requires $.episode_timeout_s")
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
        for name in ("prediction_horizon", "replan_steps", "policy_horizon"):
            _positive_int(getattr(self, name), path=f"$.{name}")
        if isinstance(self.task, RobotTask) and self.task.benchmark in {
            "robocasa",
            "robodojo",
            "vlabench",
        }:
            if type(self.settling_steps) is not int or self.settling_steps != 0:
                raise ValueError(f"{self.task.benchmark} requires settling_steps=0")
        else:
            _positive_int(self.settling_steps, path="$.settling_steps")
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
            **(
                {"episode_timeout_s": self.episode_timeout_s}
                if self.episode_timeout_s is not None
                else {}
            ),
            # Present only when enabled, so existing Episode identities are unchanged.
            **(
                {"episode_timeout_excludes_model_calls": True}
                if self.episode_timeout_excludes_model_calls
                else {}
            ),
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
    episode_execution_id: str | None = None

    def __post_init__(self) -> None:
        if self.episode_execution_id is not None:
            _non_empty(self.episode_execution_id, path="$.episode_execution_id")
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
    """One action attempt; entry may be refused before the Backend call."""

    phase: ActionPhase
    phase_index: int
    action: RobotAction
    steps_before: int
    steps_after: int | None
    transition: RobotTransition | None
    error: str | None
    backend_entered: bool | None = None
    failure_stage: str | None = None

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
    episode_execution_id: str | None = None
    retry_ordinal: int | None = None
    execution_evidence: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "execution_evidence",
            _json_evidence(self.execution_evidence, path="$.execution_evidence"),
        )
        if self.episode_execution_id is not None:
            _non_empty(self.episode_execution_id, path="$.episode_execution_id")
        if self.retry_ordinal is not None:
            _non_negative_int(self.retry_ordinal, path="$.retry_ordinal")
        if self.reset is not None and not isinstance(self.reset, RobotResetResult):
            raise TypeError("$.reset must be a RobotResetResult or None")
        reset_failed = self.failure_stage is EpisodeFailureStage.RESET and self.validity in {
            EpisodeValidity.EVIDENCE_INVALID,
            EpisodeValidity.PROTOCOL_INVALID,
            EpisodeValidity.SYSTEM_INVALID,
        }
        reset_timed_out = (
            self.failure_stage is EpisodeFailureStage.RESET
            and self.terminal_reason == "episode_wall_time_exhausted"
            and self.spec.episode_timeout_s is not None
            and self.validity is EpisodeValidity.VALID
            and self.outcome is EpisodeOutcome.FAILURE
        )
        if self.reset is None and not (reset_failed or reset_timed_out):
            raise ValueError(
                "$.reset may be absent only when reset failed before returning evidence"
            )

    @property
    def correct(self) -> bool | None:
        if self.validity is not EpisodeValidity.VALID:
            return None
        return self.outcome is EpisodeOutcome.SUCCESS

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


@dataclass(slots=True)
class _MethodPhaseState:
    """Method-phase summary and the failure stage that must survive an exception.

    Action and attempt evidence keep their existing owners. This record carries
    only the active phase and terminal classification back to the Controller.
    """

    stage: EpisodeFailureStage = EpisodeFailureStage.DRIVER
    validity: EpisodeValidity = EpisodeValidity.VALID
    outcome: EpisodeOutcome = EpisodeOutcome.FAILURE
    failure_stage: EpisodeFailureStage | None = None
    terminal_reason: str | None = None
    error: str | None = None


def _classify_backend_terminal(
    *,
    benchmark: str,
    success: bool | None,
    terminated: bool,
    truncated: bool,
    termination_reason: str | None,
    horizon_exhausted: bool,
) -> tuple[EpisodeOutcome, str] | None:
    """Classify the Backend oracle without depending on a Driver execution mode."""

    if success is True:
        return EpisodeOutcome.SUCCESS, termination_reason or "task_success"
    if benchmark == "robodojo" and (terminated or truncated):
        # Native completion can be a measured failure; the episode owner
        # verifies the flushed native result during finalization.
        return EpisodeOutcome.FAILURE, termination_reason or "native_terminal"
    if not (terminated or truncated):
        return None
    if (
        benchmark in {"robocasa", "vlabench"}
        and horizon_exhausted
        and truncated
        and success is False
        and termination_reason == "native_horizon"
    ):
        return None
    raise _EpisodeProtocolError(
        "backend terminated without benchmark success before the evaluator-owned policy horizon",
        stage=EpisodeFailureStage.POLICY,
    )


def _instruction(task: RobotTask, observation: RobotObservation) -> str:
    if task.benchmark not in {"robocasa", "robodojo", "vlabench"}:
        return task.instruction
    state = observation.state
    instruction = state.get("instruction") if isinstance(state, Mapping) else None
    if not isinstance(instruction, str) or not instruction.strip():
        raise _EpisodeProtocolError(
            f"{task.benchmark} reset requires its actual public instruction",
            stage=EpisodeFailureStage.RESET,
        )
    return instruction


def _public_driver_request(
    spec: EpisodeSpec,
    observation: RobotObservation,
    *,
    remaining_policy_steps: int,
    call_index: int,
    episode_execution_id: str,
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
        instruction=_instruction(spec.task, observation),
        suite=spec.suite,
        task_index=spec.task_index,
        rollout_index=spec.rollout_index,
        initial_state_index=spec.initial_state_index,
        observation=public_observation,
        prediction_horizon=spec.prediction_horizon,
        remaining_policy_steps=remaining_policy_steps,
        call_index=call_index,
        episode_execution_id=episode_execution_id,
    )


def run_robot_episode(
    spec: EpisodeSpec,
    method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
    backend: RobotBackend,
    *,
    retry_ordinal: int = 0,
) -> EpisodeResult:
    if not isinstance(spec, EpisodeSpec):
        raise TypeError("spec must be an EpisodeSpec")
    if spec.episode_timeout_s is None:
        return _run_robot_episode(spec, method, backend, retry_ordinal=retry_ordinal)
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "setitimer"
    ):
        raise ValueError("episode_timeout_s requires a POSIX main-thread worker")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("episode_timeout_s cannot share an existing real-time alarm")
    previous = signal.getsignal(signal.SIGALRM)

    def expire(signum, frame):
        raise _EpisodeDeadline("episode wall-clock budget exhausted")

    signal.signal(signal.SIGALRM, expire)
    started = time.monotonic()
    try:
        signal.setitimer(signal.ITIMER_REAL, spec.episode_timeout_s)
        if not spec.episode_timeout_excludes_model_calls:
            return _run_robot_episode(
                spec, method, backend, retry_ordinal=retry_ordinal, deadline_started=started
            )
        # Leaving the activation resumes any open call before the finally below disarms.
        with activate_model_call_clock(_pausing_model_call_clock()) as model_calls:
            return _run_robot_episode(
                spec,
                method,
                backend,
                retry_ordinal=retry_ordinal,
                deadline_started=started,
                model_calls=model_calls,
            )
    except _EpisodeDeadline as exc:
        # Native-phase expiry is handled inside the controller with a complete
        # action ledger. An interrupt during setup or evidence construction has
        # no complete EpisodeResult and must not manufacture a scored failure.
        raise RobotEvidenceError(
            "episode wall-clock budget expired outside the tracked native phases; "
            "episode evidence is incomplete"
        ) from exc
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _pausing_model_call_clock() -> ModelCallClock:
    """Suspend the armed Episode alarm for the duration of each model call."""

    remaining_s = 0.0

    def pause() -> None:
        nonlocal remaining_s
        remaining_s, _interval = signal.getitimer(signal.ITIMER_REAL)
        if remaining_s > 0:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def resume() -> None:
        # Zero means the alarm had already fired; its exception is in flight.
        if remaining_s > 0:
            signal.setitimer(signal.ITIMER_REAL, remaining_s)

    return ModelCallClock(on_pause=pause, on_resume=resume)


def _wall_time_evidence(
    spec: EpisodeSpec,
    started: float,
    model_calls: ModelCallClock | None,
    *,
    exhausted: bool,
) -> dict[str, object]:
    elapsed = time.monotonic() - started
    evidence: dict[str, object] = {
        "limit_s": spec.episode_timeout_s,
        "elapsed_s": elapsed,
        "exhausted": exhausted,
    }
    if model_calls is not None:
        excluded = model_calls.excluded_s()
        evidence.update(
            excluded_model_call_s=excluded,
            charged_s=max(0.0, elapsed - excluded),
            model_calls=model_calls.calls,
        )
    return evidence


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
    settling_actions: list[ActionEvidence] = []
    settling_attempts: list[ActionAttemptEvidence] = []
    driver_attempts: list[DriverAttemptEvidence] = []
    reset: RobotResetResult | None = None
    interaction: EpisodeInteraction | None = None
    stage = EpisodeFailureStage.RESET
    validity = EpisodeValidity.VALID
    outcome = EpisodeOutcome.FAILURE
    failure_stage: EpisodeFailureStage | None = None
    terminal_reason: str | None = None
    error: str | None = None
    started = time.monotonic() if deadline_started is None else deadline_started
    deadline_evidence = None

    try:
        reset_context = EpisodeResetContext(
            episode_id=spec.episode_id,
            initial_state_index=spec.initial_state_index,
            simulator_seed=spec.reset_seed,
        )
        with execution_scope(journal, episode_execution_id):
            candidate_reset = backend.reset(spec.task, reset_context)
        if not isinstance(candidate_reset, RobotResetResult):
            raise _EpisodeProtocolError(
                "backend.reset() must return RobotResetResult", stage=EpisodeFailureStage.RESET
            )
        reset = candidate_reset
        _validate_step_count(backend, expected_steps=0, stage=stage)
        observed = backend.observe()
        if not isinstance(observed, RobotObservation) or observed != reset.observation:
            raise _EpisodeProtocolError(
                "backend.observe() must reproduce the reset observation", stage=stage
            )
        if backend.terminated or backend.truncated or backend.success is not None:
            raise _EpisodeProtocolError(
                "reset must be non-terminal with unknown success", stage=stage
            )
        if spec.formal_scope:
            _validate_formal_reset_evidence(spec, reset, reset_context)
        observation = reset.observation

        stage = EpisodeFailureStage.SETTLING
        for index in range(spec.settling_steps):
            action_evidence = _execute_settling_action(
                backend,
                spec.settling_action,
                phase_index=index,
                attempts=settling_attempts,
                journal=journal,
            )
            settling_actions.append(action_evidence)
            transition = action_evidence.transition
            observation = transition.observation
            if transition.done or transition.success is not None:
                raise _EpisodeProtocolError(
                    "settling must not terminate or decide benchmark success", stage=stage
                )

        # Native capabilities exist only after reset/settling. Legacy third-party
        # backends without this optional contract retain their existing behavior.
        validate = getattr(method, "validate_action_capabilities", None)
        if isinstance(backend, RobotActionCapabilityProvider) and callable(validate):
            stage = EpisodeFailureStage.DRIVER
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
                check.journal.update(
                    check.parent_id, compatible=True, capabilities=capabilities.to_dict()
                )

        interaction = EpisodeInteraction(
            backend=backend,
            task=spec.task.copy(instruction=_instruction(spec.task, reset.observation)),
            reset_context=reset_context,
            reset=reset,
            observation=observation,
            policy_horizon=spec.policy_horizon,
            public_time_budget_s=spec.episode_timeout_s,
            episode_execution_id=episode_execution_id,
            execution_journal=journal,
            deadline_monotonic=(
                started + spec.episode_timeout_s if spec.episode_timeout_s is not None else None
            ),
        )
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
                        driver_attempts=driver_attempts,
                        settling_attempt_count=len(settling_attempts),
                        episode_execution_id=episode_execution_id,
                    )
                else:
                    yield from _run_decision_phase(
                        spec,
                        backend,
                        interaction,
                        phase=phase,
                        driver_attempts=driver_attempts,
                        journal=journal,
                        episode_execution_id=episode_execution_id,
                    )
        finally:
            # The helper's active stage survives both ordinary errors and interrupts.
            stage = phase.stage
        validity = phase.validity
        outcome = phase.outcome
        failure_stage = phase.failure_stage
        terminal_reason = phase.terminal_reason
        error = phase.error

        if terminal_reason is None:
            assert interaction.horizon_exhausted
            failure_stage = EpisodeFailureStage.HORIZON
            terminal_reason = "policy_horizon_exhausted"
    except _EpisodeDeadline:
        outcome = EpisodeOutcome.FAILURE
        failure_stage = stage
        terminal_reason = "episode_wall_time_exhausted"
        deadline_evidence = _wall_time_evidence(spec, started, model_calls, exhausted=True)
    except (_EpisodeEvidenceError, RobotEvidenceError) as exc:
        validity = EpisodeValidity.EVIDENCE_INVALID
        failure_stage = exc.stage if isinstance(exc, _EpisodeEvidenceError) else stage
        terminal_reason = "evidence_invalid"
        error = str(exc)
    except (_EpisodeProtocolError, RobotProtocolError) as exc:
        validity = EpisodeValidity.PROTOCOL_INVALID
        failure_stage = exc.stage if isinstance(exc, _EpisodeProtocolError) else stage
        terminal_reason = "protocol_invalid"
        error = str(exc)
    except Exception as exc:
        validity = EpisodeValidity.SYSTEM_INVALID
        failure_stage = stage
        terminal_reason = "system_invalid"
        error = _exception_text(exc)

    # An agent's bridge thread may still be stepping (e.g. after the deadline);
    # wait for its in-flight step and refuse later ones before freezing.
    if interaction is not None and not interaction.close_action_window():
        validity = EpisodeValidity.EVIDENCE_INVALID
        failure_stage = stage
        terminal_reason = "evidence_invalid"
        error = "an in-flight native action did not return before the Episode closed"
    if deadline_evidence is None and model_calls is not None:
        # Record the excluded time for every Episode, not only exhausted ones.
        deadline_evidence = _wall_time_evidence(spec, started, model_calls, exhausted=False)
    # Freeze only after Driver finally blocks have completed their attempt records.
    policy_actions, policy_attempts = _project_policy_evidence(interaction)
    return EpisodeResult(
        spec=spec,
        validity=validity,
        outcome=outcome if validity is EpisodeValidity.VALID else None,
        failure_stage=failure_stage,
        terminal_reason=terminal_reason,
        actions=tuple(settling_actions) + policy_actions,
        action_attempts=tuple(settling_attempts) + policy_attempts,
        driver_attempts=tuple(driver_attempts),
        episode_execution_id=episode_execution_id,
        retry_ordinal=retry_ordinal,
        execution_evidence={
            **journal.snapshot(),
            **({"wall_time_budget": deadline_evidence} if deadline_evidence is not None else {}),
        },
        reset=reset,
        error=error,
    )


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
) -> None:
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


def _validate_interaction_matches_backend(
    interaction: EpisodeInteraction,
    backend: RobotBackend,
) -> None:
    """Detect raw Backend mutation that bypassed the interaction ledger."""

    interaction.raise_if_fatal()
    expected_steps = interaction.raw_step_origin + interaction.policy_steps
    _validate_step_count(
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
    # A turn budget stops exactly at its limit; a context budget is exhausted once
    # the counted prompt no longer fits the declared context window.
    if (
        budget["kind"] not in ("agent_turns", "environment_turns", "context_tokens")
        or isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
        or isinstance(used, bool)
        or not isinstance(used, int)
        or (used < limit if budget["kind"] == "context_tokens" else used != limit)
        or budget["exhausted"] is not True
    ):
        raise _EpisodeEvidenceError(
            "method_budget does not prove exhaustion of the declared method budget",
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

    # OpenPI samples a stream and checks success only after policy actions.
    if spec.task.benchmark != "robocasa":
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

    _validate_step_count(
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


def _validate_step_count(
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
        if journal is not None:
            journal.update(
                occurrence_id,
                status="raised",
                steps_after=_backend_steps_after_failure(backend),
                failure_stage=failure_stage,
            )
        attempts.append(
            ActionAttemptEvidence(
                phase=ActionPhase.SETTLING,
                phase_index=phase_index,
                action=action,
                steps_before=before,
                steps_after=_backend_steps_after_failure(backend),
                transition=transition,
                error=f"{type(exc).__name__}: {exc}",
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


def _exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


__all__ = [
    "ActionEvidence",
    "ActionAttemptEvidence",
    "ActionPhase",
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
