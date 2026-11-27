# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Controller-owned access to one already-reset robotics evaluation Episode.

The evaluator constructs :class:`EpisodeInteraction` only after reset and
settling.  From that point on the interaction is the sole owner of the raw
Backend reference. Decision Drivers ask the controller to execute actions;
Agent composition wraps a one-shot :class:`ControllerBackendProxy` in Common's
``BackendRobotEpisode`` public projection. The proxy can attach to, but never
reset or close, the raw Backend.

This module deliberately does not import ``EpisodeSpec`` or evaluator evidence
records.  The evaluator is allowed to import and project this policy ledger;
the reverse dependency would create a cycle at the composition boundary.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from inspect import getattr_static
from typing import Any

from alphacore.environments.robotics.protocol import (
    RobotBackend,
    RobotGeometryBackend,
    RobotProtocolError,
    implements_robot_backend,
    read_robot_action_capabilities,
)
from alphacore.environments.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)

from alphaapollo.domains.robotics.runtime.episode import (
    ActionDispatchExpired,
    execute_with_dispatch_guard,
)
from alphaapollo.domains.robotics.runtime.evidence import (
    ExecutionJournal,
    current_execution_parent,
)
from alphaapollo.reasoning._immutable import _thaw_json

__all__ = [
    "ControllerBackendProxy",
    "EpisodeInteraction",
    "PolicyActionAttempt",
    "PolicyActionEvidence",
]


_MISSING = object()
_HORIZON_REASON = "policy_horizon_exhausted"
# Bounds how long the controller waits for an in-flight native step at close.
_ACTION_WINDOW_DRAIN_S = 120.0


class _EpisodeDeadline(BaseException):
    """Only the controller scores wall time. An agent may attach its partial evidence."""

    evidence: dict[str, object] | None = None


def _non_negative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: object, *, name: str) -> int:
    normalized = _non_negative_int(value, name=name)
    if normalized == 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def _exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True, slots=True)
class PolicyActionEvidence:
    """One policy action whose Backend transition passed every contract check."""

    policy_index: int
    action: RobotAction
    raw_steps_before: int
    transition: RobotTransition

    def __post_init__(self) -> None:
        _non_negative_int(self.policy_index, name="policy_index")
        _non_negative_int(self.raw_steps_before, name="raw_steps_before")
        if not isinstance(self.action, RobotAction):
            raise TypeError("action must be a RobotAction")
        if not isinstance(self.transition, RobotTransition):
            raise TypeError("transition must be a RobotTransition")


@dataclass(frozen=True, slots=True)
class PolicyActionAttempt:
    """One policy attempt, including refusal before dispatch or failure after motion."""

    policy_index: int
    action: RobotAction
    raw_steps_before: int
    raw_steps_after: int | None
    transition: RobotTransition | None
    error: str | None
    backend_entered: bool | None = None
    failure_stage: str | None = None

    def __post_init__(self) -> None:
        _non_negative_int(self.policy_index, name="policy_index")
        _non_negative_int(self.raw_steps_before, name="raw_steps_before")
        if self.raw_steps_after is not None:
            _non_negative_int(self.raw_steps_after, name="raw_steps_after")
        if not isinstance(self.action, RobotAction):
            raise TypeError("action must be a RobotAction")
        if self.transition is not None and not isinstance(self.transition, RobotTransition):
            raise TypeError("transition must be a RobotTransition or None")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise ValueError("error must be a non-empty string when provided")

    @property
    def consumed(self) -> bool:
        return self.raw_steps_after == self.raw_steps_before + 1


class EpisodeInteraction:
    """Execute and audit policy actions for one post-settling Episode.

    ``reset`` is the evidence returned by the controller's one raw reset.
    ``observation`` is the later post-settling observation from which policy
    execution starts.  The raw step count at construction becomes the origin
    for the policy-relative view exposed to Agent tooling.
    """

    def __init__(
        self,
        *,
        backend: RobotBackend,
        task: RobotTask,
        reset_context: EpisodeResetContext,
        reset: RobotResetResult,
        observation: RobotObservation,
        policy_horizon: int,
        episode_execution_id: str | None = None,
        execution_journal: ExecutionJournal | None = None,
        deadline_monotonic: float | None = None,
        public_time_budget_s: int | None = None,
    ) -> None:
        if not implements_robot_backend(backend):
            raise TypeError("backend must implement RobotBackend")
        if not isinstance(task, RobotTask):
            raise TypeError("task must be a RobotTask")
        if not isinstance(reset_context, EpisodeResetContext):
            raise TypeError("reset_context must be an EpisodeResetContext")
        if not isinstance(reset, RobotResetResult):
            raise TypeError("reset must be a RobotResetResult")
        if not isinstance(observation, RobotObservation):
            raise TypeError("observation must be a RobotObservation")

        raw_step_origin = _non_negative_int(backend.steps_used, name="backend.steps_used")
        observed = backend.observe()
        if not isinstance(observed, RobotObservation) or observed != observation:
            raise RobotProtocolError(
                "post-settling observation does not match the authoritative Backend"
            )
        if backend.terminated or backend.truncated or backend.success is not None:
            raise RobotProtocolError("post-settling Backend must be active with unknown success")
        if backend.termination_reason is not None:
            raise RobotProtocolError("active post-settling Backend cannot have a terminal reason")

        self.public_time_budget_s = public_time_budget_s
        self._execution_journal = execution_journal
        self._episode_execution_id = episode_execution_id
        self._backend = backend
        self._task = task
        self._reset_context = reset_context
        self._reset = reset
        self._observation = observation
        self.deadline_monotonic = deadline_monotonic
        self._policy_horizon = _positive_int(policy_horizon, name="policy_horizon")
        self._raw_step_origin = raw_step_origin
        self._policy_steps = 0
        self._actions: list[PolicyActionEvidence] = []
        self._attempts: list[PolicyActionAttempt] = []
        self._fatal: BaseException | None = None
        self._proxy_claimed = False
        self._proxy: ControllerBackendProxy | None = None
        # A tool-loop or served agent steps from its bridge thread while the
        # controller's thread waits; the controller must not freeze or finish
        # the Episode while a native step is in flight.
        self._dispatch_lock = threading.RLock()
        self._action_window_closed = False

    @property
    def supports_action_capabilities(self) -> bool:
        """Detect the optional contract without invoking backend code."""
        return getattr_static(self._backend, "action_capabilities", _MISSING) is not _MISSING

    def action_capabilities(self):
        self.raise_if_fatal()
        return read_robot_action_capabilities(self._backend)

    @property
    def episode_execution_id(self) -> str | None:
        return self._episode_execution_id

    @property
    def task(self) -> RobotTask:
        return self._task

    @property
    def reset_context(self) -> EpisodeResetContext:
        return self._reset_context

    @property
    def reset(self) -> RobotResetResult:
        return self._reset

    @property
    def observation(self) -> RobotObservation:
        """Return the last confirmed raw observation, even after a fatal error."""

        return self._observation

    @property
    def policy_horizon(self) -> int:
        return self._policy_horizon

    @property
    def policy_steps(self) -> int:
        return self._policy_steps

    @property
    def remaining_policy_steps(self) -> int:
        return max(0, self._policy_horizon - self._policy_steps)

    @property
    def raw_step_origin(self) -> int:
        return self._raw_step_origin

    @property
    def actions(self) -> tuple[PolicyActionEvidence, ...]:
        return tuple(self._actions)

    @property
    def action_attempts(self) -> tuple[PolicyActionAttempt, ...]:
        return tuple(self._attempts)

    @property
    def fatal_error(self) -> BaseException | None:
        return self._fatal

    @property
    def horizon_exhausted(self) -> bool:
        return self._policy_steps >= self._policy_horizon

    @property
    def terminal(self) -> bool:
        return bool(self._backend.terminated or self._backend.truncated) or self.horizon_exhausted

    @property
    def success(self) -> bool | None:
        if self._backend.terminated or self._backend.truncated:
            return self._backend.success
        if self.horizon_exhausted:
            return False
        return None

    @property
    def termination_reason(self) -> str | None:
        if self._backend.terminated or self._backend.truncated:
            return self._backend.termination_reason
        if self.horizon_exhausted:
            return _HORIZON_REASON
        return None

    def latch_fatal(self, error: BaseException) -> None:
        """Retain the first fatal error; later failures cannot hide its cause."""

        if not isinstance(error, BaseException):
            raise TypeError("fatal error must derive from BaseException")
        if self._fatal is None:
            self._fatal = error

    def raise_if_fatal(self) -> None:
        if self._fatal is not None:
            raise self._fatal

    def attach_backend(self) -> ControllerBackendProxy:
        """Claim the Episode's sole non-owning Backend attachment."""

        self.raise_if_fatal()
        if self.terminal:
            raise RuntimeError("cannot attach to a terminal Episode interaction")
        if self._proxy_claimed:
            raise RuntimeError("Episode interaction permits exactly one Backend attachment")
        proxy = ControllerBackendProxy(self)
        self._proxy_claimed = True
        self._proxy = proxy
        return proxy

    def close_action_window(self) -> bool:
        """Refuse later actions once any in-flight one returns; False if it never does."""

        if not self._dispatch_lock.acquire(timeout=_ACTION_WINDOW_DRAIN_S):
            return False
        try:
            self._action_window_closed = True
        finally:
            self._dispatch_lock.release()
        return True

    def execute_policy(
        self, action: RobotAction, *, before_dispatch: Callable[[], None] | None = None
    ) -> RobotTransition:
        """Execute one raw action and append a complete policy ledger entry."""

        with self._dispatch_lock:
            if self._action_window_closed:
                raise ActionDispatchExpired("the controller has closed this Episode's actions")
            return self._execute_policy_locked(action, before_dispatch=before_dispatch)

    def _execute_policy_locked(
        self, action: RobotAction, *, before_dispatch: Callable[[], None] | None
    ) -> RobotTransition:
        policy_index, before, occurrence_id = self._prepare_policy_dispatch(action)
        journal = self._execution_journal
        transition: RobotTransition | None = None
        after: int | None = None
        consumed = False
        failure_stage = "backend_execute"
        try:
            if journal is not None:
                journal.update(occurrence_id, backend_entered=True)
            candidate = execute_with_dispatch_guard(self._backend, action, before_dispatch)
            failure_stage = "transition_validation"
            if isinstance(candidate, RobotTransition):
                transition = candidate
            after = self._read_raw_steps()
            if after == before + 1:
                consumed = True
                self._policy_steps += 1
            if transition is None:
                raise RobotProtocolError("backend.execute() must return RobotTransition")
            if after != before + 1 or transition.steps_used != after:
                raise RobotProtocolError(
                    "each policy action must advance raw Backend steps exactly once"
                )
            failure_stage = "backend_observe"
            observed = self._backend.observe()
            failure_stage = "observation_validation"
            self._validate_policy_observation(transition, observed)
            self._observation = observed
        except Exception as exc:
            self._record_policy_failure(
                exc,
                action=action,
                policy_index=policy_index,
                before=before,
                after=after,
                transition=transition,
                consumed=consumed,
                failure_stage=failure_stage,
                before_dispatch=before_dispatch,
                occurrence_id=occurrence_id,
            )
            raise

        assert transition is not None and after is not None
        self._record_policy_success(
            action=action,
            policy_index=policy_index,
            before=before,
            after=after,
            transition=transition,
            occurrence_id=occurrence_id,
        )
        return transition

    def _prepare_policy_dispatch(self, action: RobotAction) -> tuple[int, int, str | None]:
        self.raise_if_fatal()
        if not isinstance(action, RobotAction):
            raise TypeError("action must be a RobotAction")
        if self.terminal:
            raise RuntimeError("cannot execute an action after the policy Episode is terminal")

        policy_index = self._policy_steps
        before = self._read_raw_steps()
        journal = self._execution_journal
        parent = current_execution_parent()
        occurrence_id = (
            None
            if journal is None
            else journal.begin(
                "native_action",
                parent.get("occurrence_id", self._episode_execution_id),
                phase="policy",
                phase_index=policy_index,
                steps_before=before,
                backend_entered=False,
                steps_after=None,
                inference=action.to_dict()["provenance"].get("inference_execution"),
                chunk_index=action.provenance.get("chunk_index"),
            )
        )
        expected_before = self._raw_step_origin + self._policy_steps
        if before != expected_before:
            error = RobotProtocolError(
                "raw Backend steps changed outside EpisodeInteraction: "
                f"expected {expected_before}, got {before}"
            )
            self._attempts.append(
                PolicyActionAttempt(
                    policy_index=policy_index,
                    action=action,
                    raw_steps_before=before,
                    raw_steps_after=before,
                    transition=None,
                    error=_exception_text(error),
                    backend_entered=False,
                    failure_stage="pre_dispatch",
                )
            )
            if journal is not None:
                journal.update(
                    occurrence_id, status="raised", failure_stage="pre_dispatch", steps_after=before
                )
            self.latch_fatal(error)
            raise error
        return policy_index, before, occurrence_id

    def _validate_policy_observation(self, transition: RobotTransition, observed: object) -> None:
        if not isinstance(observed, RobotObservation) or observed != transition.observation:
            raise RobotProtocolError(
                "RobotTransition observation disagrees with authoritative Backend state"
            )
        if (
            transition.terminated != self._backend.terminated
            or transition.truncated != self._backend.truncated
            or transition.success != self._backend.success
            or transition.termination_reason != self._backend.termination_reason
        ):
            raise RobotProtocolError(
                "RobotTransition terminal state disagrees with authoritative Backend state"
            )

    def _record_policy_failure(
        self,
        exc: Exception,
        *,
        action: RobotAction,
        policy_index: int,
        before: int,
        after: int | None,
        transition: RobotTransition | None,
        consumed: bool,
        failure_stage: str,
        before_dispatch: Callable[[], None] | None,
        occurrence_id: str | None,
    ) -> None:
        journal = self._execution_journal
        if after is None:
            after = self._safe_raw_steps()
        if (
            isinstance(exc, ActionDispatchExpired)
            and before_dispatch is not None
            and failure_stage == "backend_execute"
            and after == before
        ):
            # Native preparation can run before the guard. No command was sent,
            # so the action ledger and the usable interaction stay unchanged.
            if journal is not None:
                journal.update(
                    occurrence_id,
                    kind="native_dispatch_refusal",
                    status="raised",
                    failure_stage="pre_dispatch",
                    steps_after=after,
                )
            return
        if not consumed and after == before + 1:
            consumed = True
            self._policy_steps += 1
        if consumed:
            observed = self._safe_observation()
            if observed is not None:
                self._observation = observed
        self._attempts.append(
            PolicyActionAttempt(
                policy_index=policy_index,
                action=action,
                raw_steps_before=before,
                raw_steps_after=after,
                transition=transition,
                error=_exception_text(exc),
                backend_entered=True,
                failure_stage=failure_stage,
            )
        )
        if journal is not None:
            journal.update(
                occurrence_id, status="raised", steps_after=after, failure_stage=failure_stage
            )
        self.latch_fatal(exc)

    def _record_policy_success(
        self,
        *,
        action: RobotAction,
        policy_index: int,
        before: int,
        after: int,
        transition: RobotTransition,
        occurrence_id: str | None,
    ) -> None:
        self._actions.append(
            PolicyActionEvidence(
                policy_index=policy_index,
                action=action,
                raw_steps_before=before,
                transition=transition,
            )
        )
        self._attempts.append(
            PolicyActionAttempt(
                policy_index=policy_index,
                action=action,
                raw_steps_before=before,
                raw_steps_after=after,
                transition=transition,
                error=None,
                backend_entered=True,
            )
        )
        if self._execution_journal is not None:
            self._execution_journal.update(occurrence_id, status="returned", steps_after=after)

    def _proxy_transition(self, transition: RobotTransition) -> RobotTransition:
        """Translate a raw transition to the Agent's policy-relative view."""

        if self.horizon_exhausted and not transition.done:
            terminated = False
            truncated = True
            success: bool | None = False
            reason = _HORIZON_REASON
        else:
            terminated = transition.terminated
            truncated = transition.truncated
            success = transition.success
            reason = transition.termination_reason
        info = _thaw_json(transition.info)
        info["episode_interaction"] = {
            "raw_steps_used": transition.steps_used,
            "policy_steps_used": self._policy_steps,
            "policy_horizon": self._policy_horizon,
        }
        return RobotTransition(
            observation=transition.observation,
            steps_used=self._policy_steps,
            terminated=terminated,
            truncated=truncated,
            success=success,
            termination_reason=reason,
            info=info,
        )

    def _read_raw_steps(self) -> int:
        return _non_negative_int(self._backend.steps_used, name="backend.steps_used")

    def _safe_raw_steps(self) -> int | None:
        try:
            return self._read_raw_steps()
        except Exception:
            return None

    def _safe_observation(self) -> RobotObservation | None:
        try:
            observation = self._backend.observe()
        except Exception:
            return None
        return observation if isinstance(observation, RobotObservation) else None

    def _detach(self, proxy: ControllerBackendProxy) -> None:
        if self._proxy is proxy:
            self._proxy = None


class ControllerBackendProxy:
    """One-shot, attach-only policy view over an :class:`EpisodeInteraction`."""

    def __init__(self, interaction: EpisodeInteraction) -> None:
        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        self._interaction = interaction
        self._initialized = False
        self._closed = False

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        self._require_open()
        if self._initialized:
            raise RuntimeError("attached Backend proxy may be initialized only once")
        if task != self._interaction.task:
            raise RobotProtocolError("attached Backend task does not match the controller task")
        if context != self._interaction.reset_context:
            raise RobotProtocolError(
                "attached Backend reset context does not match the controller context"
            )
        self._interaction.raise_if_fatal()
        self._initialized = True
        return self._interaction.reset.copy(observation=self._interaction.observation)

    def action_capabilities(self):
        self._require_initialized()
        self._interaction.raise_if_fatal()
        return self._interaction.action_capabilities()

    def observe(self) -> RobotObservation:
        self._require_initialized()
        self._interaction.raise_if_fatal()
        return self._interaction.observation

    def execute(self, action: RobotAction) -> RobotTransition:
        return self.execute_guarded(action, before_dispatch=None)

    def execute_guarded(
        self, action: RobotAction, *, before_dispatch: Callable[[], None] | None
    ) -> RobotTransition:
        self._require_initialized()
        transition = self._interaction.execute_policy(action, before_dispatch=before_dispatch)
        return self._interaction._proxy_transition(transition)

    def gripper_command_specs(self):
        """Forward declared native command units without unrecorded robot steps."""
        self._require_initialized()
        self._interaction.raise_if_fatal()
        before = self.status()
        read = getattr(self._interaction._backend, "gripper_command_specs", None)
        result = tuple(read()) if callable(read) else ()
        if self.status() != before:
            raise RuntimeError("gripper capability discovery changed episode state")
        return result

    def grasp_geometry(self):
        """Read optional robot facts without permitting unrecorded physical steps."""
        self._require_initialized()
        self._interaction.raise_if_fatal()
        self.status()
        read = getattr(self._interaction._backend, "grasp_geometry", None)
        result = read() if callable(read) else None
        self.status()
        return result

    def preview_actions(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        """Forward optional controller geometry without spending policy steps."""
        self._require_initialized()
        self._interaction.raise_if_fatal()
        preview = getattr(self._interaction._backend, "preview_actions", None)
        if not callable(preview):
            raise RuntimeError("this backend does not support nominal controller-target preview")
        return preview(actions)

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        """Forward stored-pixel geometry with the attachment's policy step clock.

        BackendRobotEpisode owns camera aliases and visible-to-stored pixel
        conversion. This boundary only validates the raw observation and removes
        controller settling from the returned step count; it never steps or
        resets the simulator.
        """

        self._require_initialized()
        self._interaction.raise_if_fatal()
        backend = self._interaction._backend
        if not isinstance(backend, RobotGeometryBackend):
            raise RuntimeError("this episode does not expose live metric depth")
        self.status()  # Refuse raw steps taken outside the controller before reading depth.
        point = backend.back_project(camera=camera, pixel_x=pixel_x, pixel_y=pixel_y)
        status = self.status()
        if not isinstance(point, RobotGroundedPoint):
            raise RobotProtocolError("backend.back_project() must return RobotGroundedPoint")
        if point.steps_used != self._interaction.raw_step_origin + status.episode_steps_used:
            raise RobotProtocolError("grounded point step count disagrees with raw backend status")
        if point.observation_timestamp != self._interaction.observation.timestamp:
            raise RobotProtocolError("grounded point timestamp disagrees with current observation")
        return replace(point, steps_used=status.episode_steps_used)

    def surface_objects(self, *, camera: str) -> dict:
        """Forward the read-only surface map of the current frame; never steps the simulator."""

        self._require_initialized()
        self._interaction.raise_if_fatal()
        measure = getattr(self._interaction._backend, "surface_objects", None)
        if not callable(measure):
            raise RuntimeError("this episode does not expose a metric surface map")
        before = self.status()
        result = measure(camera=camera)
        if self.status().episode_steps_used != before.episode_steps_used:
            raise RobotProtocolError("surface map changed the episode step count")
        return {**result, "episode_steps_used": before.episode_steps_used}

    def reach_check(self, *, arm: str, waypoints: Sequence[Mapping[str, Any]]) -> list[dict]:
        """Forward the robot-only reach prediction; never steps the simulator."""

        self._require_initialized()
        self._interaction.raise_if_fatal()
        check = getattr(self._interaction._backend, "reach_check", None)
        if not callable(check):
            raise RuntimeError("this episode does not expose a reach check")
        before = self.status()
        result = check(arm=arm, waypoints=waypoints)
        if self.status().episode_steps_used != before.episode_steps_used:
            raise RobotProtocolError("reach check changed the episode step count")
        return result

    def status(self) -> RobotEpisodeStatus:
        """Return the atomic policy-relative state for ``BackendRobotEpisode``.

        Controller settling happened before this attached view began. Preserve
        those native steps as reset-settling audit evidence while exposing only
        policy actions through the public Episode action budget.
        """

        self._require_initialized()
        raw_status = self._interaction._backend.status()
        if not isinstance(raw_status, RobotEpisodeStatus):
            error = RobotProtocolError("backend.status() must return RobotEpisodeStatus")
            self._interaction.latch_fatal(error)
            raise error
        expected_raw_steps = self._interaction.raw_step_origin + self._interaction.policy_steps
        if raw_status.episode_steps_used != expected_raw_steps:
            error = RobotProtocolError(
                "raw Backend steps changed outside EpisodeInteraction: "
                f"expected {expected_raw_steps}, got {raw_status.episode_steps_used}"
            )
            self._interaction.latch_fatal(error)
            raise error
        if raw_status.done:
            terminated = raw_status.terminated
            truncated = raw_status.truncated
            success = raw_status.success
            reason = raw_status.termination_reason
        elif self._interaction.horizon_exhausted:
            terminated = False
            truncated = True
            success = False
            reason = _HORIZON_REASON
        else:
            terminated = False
            truncated = False
            success = None
            reason = None
        return RobotEpisodeStatus(
            terminated=terminated,
            truncated=truncated,
            success=success,
            termination_reason=reason,
            episode_steps_used=self._interaction.policy_steps,
            reset_settle_steps=(raw_status.reset_settle_steps + self._interaction.raw_step_origin),
        )

    @property
    def terminated(self) -> bool:
        return bool(self._interaction._backend.terminated)

    @property
    def truncated(self) -> bool:
        if self._interaction._backend.terminated or self._interaction._backend.truncated:
            return bool(self._interaction._backend.truncated)
        return self._interaction.horizon_exhausted

    @property
    def success(self) -> bool | None:
        return self._interaction.success

    @property
    def termination_reason(self) -> str | None:
        return self._interaction.termination_reason

    @property
    def steps_used(self) -> int:
        return self._interaction.policy_steps

    def close(self) -> None:
        """Detach this view without closing the controller-owned raw Backend."""

        if self._closed:
            return
        self._closed = True
        self._interaction._detach(self)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("attached Backend proxy is closed")

    def _require_initialized(self) -> None:
        self._require_open()
        if not self._initialized:
            raise RuntimeError("attached Backend proxy must be initialized before use")
