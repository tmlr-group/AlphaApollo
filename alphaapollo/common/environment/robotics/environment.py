# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The agent-facing robotic environment for one manipulation episode.

One planner action is one tool call, mirroring the coding environment's turn
shape. The environment is backend-agnostic: a simulator (LIBERO, ...)
or a physical robot is injected as an episode-bound :class:`RobotEpisode`, and the semantic
robotics tools (``vla_act``, ``segment``, ``finish``, ...) are executed through
the shared ``ToolBridge``.

The backend decides task completion and success. The environment also stops an
episode on explicit budgets or internal failures. Planner prose and
``finish(...)`` are recorded as agent claims but never scored.
"""

from __future__ import annotations

import json
import logging
import math
import traceback
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentLifecycleError,
    EnvironmentSession,
    EnvironmentState,
    EnvironmentTransition,
)
from alphaapollo.common.environment.default.bridge import ToolBridge, ToolBridgeResult
from alphaapollo.common.environment.default.projection import FEEDBACK_MODES, FeedbackMode
from alphaapollo.common.environment.robotics.projection import (
    format_observation,
    load_observation_image_blocks,
    observation_payload,
    project_model_action,
    robot_continuation_messages,
    tool_call_payload,
)
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    RobotEpisode,
    is_robot_episode,
)
from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.robotics import (
    FINISH_SPEC,
    ROBOTICS_EXECUTABLE_SPECS,
)
from alphaapollo.common.trajectory.recorder import (
    EnvironmentCapture,
    EnvironmentCaptureKind,
    EnvironmentEventKind,
    EnvironmentEventSink,
    NullEnvironmentEventSink,
    ensure_safe_environment_input,
)

__all__ = ["RobotEnvironment"]

ArtifactLoader = Callable[[Any], bytes]
logger = logging.getLogger(__name__)

_TERMINATION_ENVIRONMENT = "environment_terminated"
_TERMINATION_TURNS = "max_turns_exhausted"
_TERMINATION_STEPS = "max_episode_steps_exhausted"
_TERMINATION_INTERNAL = "internal_error"


def _positive_int_or_none(value: object, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer when provided")
    return value


def _require_non_empty_string(value: object, *, name: str) -> str:
    if value is None:
        raise ValueError(f"{name} must be non-empty")
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value


def _tool_result_validity(result: ToolResponse | ToolError | None) -> tuple[bool, bool]:
    """Return (response format valid, tool action allowed), not task success."""

    if not isinstance(result, ToolError):
        return True, True
    if result.stage == "parse":
        return False, False
    if result.stage in {"catalog", "policy"}:
        return True, False
    return True, True


def _bridge_action_for_request(request: ToolRequest) -> dict[str, Any]:
    """Return the one structured call shape shared bridges can normalize."""

    return {
        "tool_calls": [
            {
                "id": request.call_id,
                "type": "function",
                "function": {
                    "name": request.tool_id,
                    "arguments": json.dumps(request.arguments, sort_keys=True),
                },
            }
        ]
    }


class RobotEnvironment(BaseEnvironment[str, Any]):
    """One public episode capability between an agent runtime and robotics tools.

    Two budgets are enforced because one tool call can span many simulator
    steps. ``max_turns`` counts structured Agent decisions, including rejected
    requests; planner prose does not consume it. ``max_episode_steps`` is the
    Episode's authoritative count of low-level simulator actions.
    """

    def __init__(
        self,
        *,
        episode: RobotEpisode,
        instruction: str,
        task_id: str,
        benchmark: str,
        tool_bridge: ToolBridge,
        event_sink: EnvironmentEventSink | None = None,
        max_turns: int | None = None,
        max_episode_steps: int | None = None,
        tool_timeout_s: float | None = None,
        feedback_mode: FeedbackMode = "differentiated",
        finish_tool_id: str = "finish",
        load_artifact: ArtifactLoader | None = None,
        catalog: ToolCatalog | None = None,
    ) -> None:
        if not is_robot_episode(episode):
            raise TypeError("episode must implement RobotEpisode")
        instruction = _require_non_empty_string(instruction, name="instruction")
        task_id = _require_non_empty_string(task_id, name="task_id")
        benchmark = _require_non_empty_string(benchmark, name="benchmark")
        if not isinstance(tool_bridge, ToolBridge):
            raise TypeError("tool_bridge must implement ToolBridge")
        if tool_timeout_s is not None and (
            isinstance(tool_timeout_s, bool)
            or not isinstance(tool_timeout_s, (int, float))
            or not math.isfinite(tool_timeout_s)
            or tool_timeout_s <= 0
        ):
            raise ValueError("tool_timeout_s must be finite and positive when provided")
        if feedback_mode not in FEEDBACK_MODES:
            raise ValueError(
                f"unknown feedback_mode {feedback_mode!r}; expected one of {sorted(FEEDBACK_MODES)}"
            )
        if not isinstance(finish_tool_id, str) or not finish_tool_id.strip():
            raise ValueError("finish_tool_id must be non-empty")
        if load_artifact is not None and not callable(load_artifact):
            raise TypeError("load_artifact must be callable when provided")
        if catalog is not None and not isinstance(catalog, ToolCatalog):
            raise TypeError("catalog must be a ToolCatalog when provided")
        finish_spec = (
            FINISH_SPEC
            if finish_tool_id == FINISH_SPEC.tool_id
            else replace(FINISH_SPEC, tool_id=finish_tool_id)
        )
        # A caller-supplied catalog may legitimately declare the finish tool so
        # the model sees its schema -- `ROBOTICS_TOOL_SPECS` is exactly that,
        # `FINISH_SPEC` bundled with the executable specs, and
        # `build_robotics_tool_executors` registers no executor for it. That
        # declaration is not a collision. A *different* spec under the same id
        # is: the advisory claim would shadow it, so every call would validate
        # against the finish schema and never dispatch, silently disabling the
        # tool. Refuse that here rather than at runtime.
        supplied = catalog or ToolCatalog(ROBOTICS_EXECUTABLE_SPECS)
        supplied_specs = supplied.list_specs(include_internal=True)
        shadowed = next(
            (spec for spec in supplied_specs if spec.tool_id == finish_tool_id),
            None,
        )
        if shadowed is not None and shadowed != finish_spec:
            raise ValueError(
                f"finish_tool_id {finish_tool_id!r} collides with an executable "
                "robotics tool; choose an id outside the catalog"
            )
        # Dispatch never reaches a finish-id entry -- `step` routes that id to
        # `_finish_catalog` -- so drop it here instead of holding an
        # unreachable duplicate whose owner is ambiguous.
        executable_catalog = (
            ToolCatalog(tuple(spec for spec in supplied_specs if spec.tool_id != finish_tool_id))
            if shadowed is not None
            else supplied
        )
        self._episode = episode
        self._instruction = instruction
        self._task_id = task_id
        self._benchmark = benchmark
        self._tool_bridge = tool_bridge
        self._finish_catalog = ToolCatalog((finish_spec,))
        self._catalog = executable_catalog
        self._events = event_sink or NullEnvironmentEventSink()
        self._max_turns = _positive_int_or_none(max_turns, name="max_turns")
        self._max_episode_steps = _positive_int_or_none(
            max_episode_steps,
            name="max_episode_steps",
        )
        self._tool_timeout_s = tool_timeout_s
        self._feedback_mode = feedback_mode
        self._finish_tool_id = finish_tool_id
        self._load_artifact = load_artifact
        self._session: EnvironmentSession | None = None
        self._closed = False
        self._tool_turns_used = 0
        self._episode_steps_used = 0
        self._last_image_blocks: tuple[Mapping[str, Any], ...] = ()
        self._last_tool_request: ToolRequest | None = None
        self._last_tool_result: ToolResponse | ToolError | None = None
        self._last_call_id: str | None = None
        self._agent_claim: str | None = None
        self._last_observation_text: str | None = None

    def tool_specs(self) -> tuple[Any, ...]:
        """Publish the same visible schemas that validate this Environment's calls."""

        return (*self._catalog.list_specs(), *self._finish_catalog.list_specs())

    @property
    def session(self) -> EnvironmentSession | None:
        return self._session

    @property
    def state(self) -> EnvironmentState:
        if self._session is None:
            return EnvironmentState.CLOSED if self._closed else EnvironmentState.CREATED
        return self._session.state

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._session is not None or self._closed:
            raise EnvironmentLifecycleError(f"init requires created state, got {self.state.value}")
        if context.user_prompt != self._instruction:
            raise ValueError("environment user_prompt must match the bound episode instruction")
        if context.task_id is not None and context.task_id != self._task_id:
            raise ValueError("environment task_id must match the bound episode task_id")
        session = EnvironmentSession(
            session_id=context.session_id,
            actor=context.actor,
            branch_id=context.branch_id,
        )
        session.activate()
        self._session = session
        try:
            reset = self._episode.reset()
            if reset.status.done:
                raise RuntimeError("robot episode reset returned an already-terminal status")
            self._episode_steps_used = reset.status.episode_steps_used
            public_observation = reset.observation
            image_blocks = self._load_observation_images(public_observation)
            initial_observation = observation_payload(
                None,
                observation=public_observation,
                environment_terminated=False,
                environment_success=None,
                next_action_required=True,
                feedback_mode=self._feedback_mode,
            )
            initial_observation["turns_used"] = 0
            initial_observation["episode_steps_used"] = self._episode_steps_used
            observation_text = format_observation(initial_observation)
            model_content = _initial_model_content(
                instruction=self._instruction,
                observation_text=observation_text,
                image_blocks=image_blocks,
            )
            input_content = {"role": "environment", "content": model_content}
            ensure_safe_environment_input({"model_input": input_content})
        except Exception as exc:
            session.fail(_TERMINATION_INTERNAL)
            self._emit(
                EnvironmentEventKind.FAILED,
                {"stage": "init", "error_type": type(exc).__name__},
            )
            raise
        self._emit(
            EnvironmentEventKind.INITIALIZED,
            {"task_id": self._task_id, "benchmark": self._benchmark},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.MODEL_INPUT,
                content={"role": "environment", "content": observation_text},
                artifact_refs=tuple(view.artifact_ref for view in public_observation.rgb_views),
            ),
        )
        return EnvironmentInitResult(
            observation=model_content,
            metadata={
                "session": session.snapshot(),
                "task_id": self._task_id,
                "benchmark": self._benchmark,
                "max_turns": self._max_turns,
                "max_episode_steps": self._max_episode_steps,
            },
        )

    def step(self, action: Any) -> EnvironmentTransition:
        """Validate one agent turn, dispatch its tool, then observe the episode.

        Prose only requests feedback. ``finish`` records a claim without tool
        execution. Neither is allowed to decide the simulator's success result.
        """

        session = self._require_active_session()
        session.advance()
        self._emit(
            EnvironmentEventKind.ACTION_RECEIVED,
            {"action_type": type(action).__name__},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.MODEL_OUTPUT,
                content=_capture_model_action(action),
            ),
        )
        self._last_tool_request = None
        self._last_tool_result = None
        self._last_call_id = None
        try:
            projected = project_model_action(action)
        except Exception as exc:  # noqa: BLE001 - a malformed action is an internal step
            return self._fail_episode(exc)

        # Bound the episode before consuming another primitive call.
        budget_stop = None
        if self._max_turns is not None and self._tool_turns_used >= self._max_turns:
            budget_stop = _TERMINATION_TURNS
        elif self._remaining_episode_steps() == 0:
            budget_stop = _TERMINATION_STEPS
        if budget_stop is not None:
            return self._end_episode(
                budget_stop,
                success=False,
                payload=_stopped_episode_payload(self._tool_turns_used, self._episode_steps_used),
            )

        # Planner prose is never ground truth and does not consume a primitive
        # call, but a budget already exhausted by earlier work remains terminal.
        if projected is None:
            return self._observe_after_planner_text(action)
        self._tool_turns_used += 1

        if isinstance(projected, ToolError):
            return self._reject_tool_call(projected, request=None)

        request = projected
        self._last_tool_request = request
        self._last_call_id = request.call_id

        catalog = self._finish_catalog if request.tool_id == self._finish_tool_id else self._catalog
        resolved = catalog.resolve(request)
        if isinstance(resolved, ToolError):
            return self._reject_tool_call(resolved, request=request)

        if request.tool_id == self._finish_tool_id:
            # Advisory only: record the claim and defer to the backend oracle.
            claim = request.arguments.get("status")
            self._agent_claim = claim if isinstance(claim, str) and claim.strip() else None
            self._emit(
                EnvironmentEventKind.TOOL_REQUESTED,
                {"call_id": request.call_id, "tool_id": request.tool_id, "advisory": True},
                capture=EnvironmentCapture(
                    kind=EnvironmentCaptureKind.TOOL_REQUEST,
                    content=_tool_request_capture(request),
                ),
            )
            return self._observe_after_tool_call(None, request=request)

        return self._execute_tool_call(request, session)

    def _execute_tool_call(
        self,
        request: ToolRequest,
        session: EnvironmentSession,
    ) -> EnvironmentTransition:
        """Dispatch a validated call, record its result, and return fresh feedback."""

        try:
            result = self._tool_bridge.dispatch(
                _bridge_action_for_request(request),
                session.execution_context(
                    timeout_s=self._tool_timeout_s,
                    max_steps=self._remaining_episode_steps(),
                ),
            )
        except Exception as exc:  # noqa: BLE001 - a bridge failure is an internal step
            return self._fail_episode(exc)
        if not isinstance(result, ToolBridgeResult):
            return self._fail_episode(
                TypeError(
                    f"tool bridge returned {type(result).__name__}, expected ToolBridgeResult"
                )
            )
        self._emit_tool_result(result)
        if result.refused:
            outcome: ToolResponse | ToolError | None = ToolError(
                stage="policy",
                code=result.refusal_code or "tool_refused",
                message=result.refusal_message or "tool refused",
                call_id=result.request.call_id if result.request else None,
                tool_id=result.request.tool_id if result.request else None,
            )
        else:
            outcome = result.error if result.error is not None else result.response
        if outcome is None:
            # A dispatched call must come back as a response, an error, or a
            # refusal. Reporting nothing would take ``observation_payload``'s
            # advisory branch, which is reserved for the ``finish`` claim the
            # environment deliberately does not execute, and tell the model an
            # unexecuted call succeeded.
            return self._fail_episode(
                RuntimeError(
                    f"tool bridge returned no outcome for {request.tool_id!r} "
                    f"call {request.call_id!r}"
                )
            )
        self._last_tool_result = outcome
        return self._observe_after_tool_call(outcome, request=request)

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        session = self._session
        if session is not None and session.state is EnvironmentState.ACTIVE:
            session.terminate(reason)
            self._emit(EnvironmentEventKind.TERMINATED, {"reason": reason})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        session = self._session
        cleanup_errors = session.cleanup_errors if session is not None else []
        try:
            close = getattr(self._tool_bridge, "close", None)
            if callable(close):
                close()
        except Exception as exc:  # noqa: BLE001 - later cleanup must still run
            message = f"{type(exc).__name__}: tool bridge cleanup failed"
            cleanup_errors.append(message)
            logger.exception("tool bridge cleanup failed before environment close")
        try:
            self._episode.close()
        except Exception as exc:  # noqa: BLE001 - the session must still close
            message = f"{type(exc).__name__}: episode cleanup failed"
            cleanup_errors.append(message)
            logger.exception("episode cleanup failed before environment close")
        if session is not None and session.state is not EnvironmentState.CLOSED:
            session.close()
        self._emit(
            EnvironmentEventKind.CLOSED,
            {
                "cleanup_errors": list(cleanup_errors),
                "event_errors": list(session.event_errors) if session is not None else [],
            },
        )

    # ------------------------------------------------------------------
    # Runtime projection
    # ------------------------------------------------------------------
    def project_response(self, response: object) -> Any:
        """Project a generation into the message shape ``normalize`` accepts."""

        tool_calls = getattr(response, "tool_calls", ())
        if tool_calls:
            projected: dict[str, Any] = {
                "content": getattr(response, "content", "") or "",
                "tool_calls": [tool_call_payload(call) for call in tool_calls],
            }
            reasoning = getattr(response, "reasoning_content", None)
            if isinstance(reasoning, str):
                projected["reasoning_content"] = reasoning
            return projected
        return getattr(response, "content", "") or ""

    def continuation_messages(
        self,
        response: object,
        transition: object,
    ) -> tuple[Mapping[str, Any], ...]:
        if bool(getattr(transition, "done", False)) or self._last_observation_text is None:
            return ()
        assistant: dict[str, Any] = {
            "role": "assistant",
            "content": getattr(response, "content", "") or "",
        }
        reasoning = getattr(response, "reasoning_content", None)
        if isinstance(reasoning, str):
            assistant["reasoning_content"] = reasoning
        raw_calls = getattr(response, "tool_calls", ())
        tool_calls = [tool_call_payload(call) for call in raw_calls] if raw_calls else []
        matching_calls = [call for call in tool_calls if call.get("id") == self._last_call_id]
        call_id = self._last_call_id if len(matching_calls) == 1 else None
        if call_id is not None:
            assistant["tool_calls"] = matching_calls
        return robot_continuation_messages(
            assistant_message=assistant,
            observation_text=self._last_observation_text,
            image_blocks=self._last_image_blocks,
            call_id=call_id,
        )

    # ------------------------------------------------------------------
    # Observe the episode after a planner message or tool call
    # ------------------------------------------------------------------
    def _require_active_session(self) -> EnvironmentSession:
        if self._closed:
            raise EnvironmentLifecycleError("environment is closed")
        if self._session is None:
            raise EnvironmentLifecycleError("operation requires an initialized environment")
        self._session.require_active()
        return self._session

    def _remaining_episode_steps(self) -> int | None:
        if self._max_episode_steps is None:
            return None
        return max(0, self._max_episode_steps - self._episode_steps_used)

    def _load_observation_images(
        self,
        observation: PublicRobotObservation,
    ) -> tuple[Mapping[str, Any], ...]:
        if self._load_artifact is None:
            if observation.rgb_views:
                raise RuntimeError(
                    "robot observation contains image artifacts, but no artifact "
                    "loader is configured"
                )
            return ()
        return load_observation_image_blocks(observation, self._load_artifact)

    def _observe_after_planner_text(self, action: Any) -> EnvironmentTransition:
        """Return fresh feedback without consuming a tool turn or claiming success."""

        try:
            status = self._episode.status()
            self._episode_steps_used = status.episode_steps_used
            observation = self._episode.observe()
            done = status.done
            image_blocks = () if done else self._load_observation_images(observation)
        except Exception as exc:  # noqa: BLE001 - observation faults end only this episode
            return self._fail_episode(exc)
        self._last_image_blocks = image_blocks
        payload = observation_payload(
            None,
            request=None,
            observation=observation,
            environment_terminated=done,
            environment_success=status.success,
            next_action_required=not done,
            feedback_mode=self._feedback_mode,
        )
        payload["planner_text"] = _capture_model_action(action)
        payload["turns_used"] = self._tool_turns_used
        payload["episode_steps_used"] = self._episode_steps_used
        self._last_observation_text = format_observation(payload)
        if done:
            reason = status.termination_reason or (
                _TERMINATION_ENVIRONMENT if status.terminated else "truncated"
            )
            return self._end_episode(reason, success=status.success, payload=payload)
        return self._continue_episode(payload)

    def _observe_after_tool_call(
        self,
        outcome: ToolResponse | ToolError | None,
        *,
        request: ToolRequest | None,
    ) -> EnvironmentTransition:
        """Read the post-call state and enforce the simulator-step budget.

        This also handles rejected calls and advisory finish claims: the tool
        outcome is feedback, while the episode status alone decides success.
        """

        try:
            status = self._episode.status()
            self._episode_steps_used = status.episode_steps_used
            observation = self._episode.observe()
            done = status.done
            budget_overrun = (
                self._max_episode_steps is not None
                and self._episode_steps_used > self._max_episode_steps
            )
            steps_exhausted = not done and self._remaining_episode_steps() == 0
            image_blocks = (
                ()
                if done or budget_overrun or steps_exhausted
                else self._load_observation_images(observation)
            )
        except Exception as exc:  # noqa: BLE001 - observation faults end only this episode
            return self._fail_episode(exc)
        self._last_image_blocks = image_blocks
        payload = observation_payload(
            outcome,
            request=request,
            observation=observation,
            environment_terminated=done,
            environment_success=status.success,
            next_action_required=not done,
            feedback_mode=self._feedback_mode,
        )
        payload["turns_used"] = self._tool_turns_used
        payload["episode_steps_used"] = self._episode_steps_used
        if self._agent_claim is not None:
            payload["agent_claim"] = self._agent_claim
        self._last_observation_text = format_observation(payload)
        # An overrun invalidates even a successful backend result. Success
        # exactly at the limit remains valid; exhaustion only stops a live episode.
        if budget_overrun:
            return self._end_episode(_TERMINATION_STEPS, success=False, payload=payload)
        if done:
            reason = status.termination_reason or (
                _TERMINATION_ENVIRONMENT if status.terminated else "truncated"
            )
            return self._end_episode(reason, success=status.success, payload=payload)
        if steps_exhausted:
            return self._end_episode(_TERMINATION_STEPS, success=False, payload=payload)
        return self._continue_episode(payload)

    # Transition construction: continue, finish normally, or fail the session.

    def _continue_episode(self, payload: dict[str, Any]) -> EnvironmentTransition:
        response_format_valid, env_action_valid = _tool_result_validity(self._last_tool_result)
        return EnvironmentTransition(
            observation=format_observation(payload),
            reward=0.0,
            done=False,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            metadata=self._transition_metadata(payload),
        )

    def _end_episode(
        self,
        reason: str,
        *,
        success: bool | None,
        payload: dict[str, Any],
    ) -> EnvironmentTransition:
        payload = dict(payload)
        # The payload the planner reads must agree with the transition. A budget
        # stop arrives with the still-running verdict the observation was built
        # from, so the terminal verdict is restated here. Every caller passes a
        # value already normalized by ``RobotEpisodeStatus`` or a literal.
        payload.update(
            {
                "environment_terminated": True,
                "environment_success": success,
                "next_action_required": False,
            }
        )
        session = self._session
        if session is not None and session.state is EnvironmentState.ACTIVE:
            session.terminate(reason)
        observation = format_observation(payload)
        self._last_observation_text = observation
        self._emit(
            EnvironmentEventKind.TERMINATED,
            {"reason": reason, "success": success},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.FINAL_OUTPUT,
                content={"role": "assistant", "content": observation},
            ),
        )
        metadata = self._transition_metadata(payload)
        metadata["termination_reason"] = reason
        response_format_valid, env_action_valid = _tool_result_validity(self._last_tool_result)
        return EnvironmentTransition(
            observation=observation,
            reward=1.0 if success is True else 0.0,
            done=True,
            success=success,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            termination_reason=reason,
            metadata=metadata,
        )

    def _fail_episode(self, exc: Exception) -> EnvironmentTransition:
        self._last_image_blocks = ()
        session = self._require_active_session()
        session.fail(_TERMINATION_INTERNAL)
        payload = _stopped_episode_payload(self._tool_turns_used, self._episode_steps_used)
        payload["error"] = {
            "stage": "internal",
            "code": "environment_internal_error",
            "message": str(exc),
            "traceback": "".join(traceback.TracebackException.from_exception(exc).format()),
        }
        self._last_observation_text = format_observation(payload)
        self._emit(
            EnvironmentEventKind.FAILED,
            {"error_type": type(exc).__name__, "error_code": "environment_internal_error"},
        )
        metadata = self._transition_metadata(payload)
        metadata["termination_reason"] = _TERMINATION_INTERNAL
        response_format_valid, env_action_valid = _tool_result_validity(self._last_tool_result)
        return EnvironmentTransition(
            observation=format_observation(payload),
            reward=0.0,
            done=True,
            success=False,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            termination_reason=_TERMINATION_INTERNAL,
            metadata=metadata,
        )

    def _reject_tool_call(
        self,
        error: ToolError,
        *,
        request: ToolRequest | None,
    ) -> EnvironmentTransition:
        self._last_tool_result = error
        self._last_call_id = error.call_id
        self._emit(
            EnvironmentEventKind.PREFLIGHT_FAILED,
            {
                "call_id": error.call_id,
                "tool_id": error.tool_id,
                "stage": error.stage,
                "code": error.code,
                "attempted": False,
            },
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.TOOL_ERROR,
                content=_tool_error_capture(error),
            ),
        )
        return self._observe_after_tool_call(error, request=request)

    def _transition_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        session = self._session
        metadata: dict[str, Any] = {
            "observation": payload,
            "session": session.snapshot() if session is not None else {},
            "turns_used": self._tool_turns_used,
            "episode_steps_used": self._episode_steps_used,
        }
        if self._last_tool_request is not None:
            metadata["tool_request"] = _tool_request_capture(self._last_tool_request)
        if isinstance(self._last_tool_result, ToolResponse):
            metadata["tool_response"] = _tool_response_capture(self._last_tool_result)
        elif isinstance(self._last_tool_result, ToolError):
            metadata["tool_error"] = _tool_error_capture(self._last_tool_result)
        return metadata

    # Trajectory recording is best-effort and never determines the task outcome.

    def _emit_tool_result(self, result: ToolBridgeResult) -> None:
        if result.refused:
            self._emit(
                EnvironmentEventKind.TOOL_REFUSED,
                {"code": result.refusal_code, "attempted": False},
            )
            return
        if result.request is not None:
            self._emit(
                EnvironmentEventKind.TOOL_REQUESTED,
                {
                    "call_id": result.request.call_id,
                    "tool_id": result.request.tool_id,
                    "source": result.request.source,
                },
                capture=EnvironmentCapture(
                    kind=EnvironmentCaptureKind.TOOL_REQUEST,
                    content=_tool_request_capture(result.request),
                ),
            )
        if isinstance(result.error, ToolError):
            self._emit(
                EnvironmentEventKind.PREFLIGHT_FAILED,
                {
                    "call_id": result.error.call_id,
                    "tool_id": result.error.tool_id,
                    "stage": result.error.stage,
                    "code": result.error.code,
                    "attempted": False,
                },
                capture=EnvironmentCapture(
                    kind=EnvironmentCaptureKind.TOOL_ERROR,
                    content=_tool_error_capture(result.error),
                ),
            )
            return
        if result.response is None:
            return
        self._emit(
            EnvironmentEventKind.EXECUTION_ATTEMPTED,
            {
                "call_id": result.response.call_id,
                "tool_id": result.response.tool_id,
                "attempted": True,
            },
        )
        self._emit(
            EnvironmentEventKind.EXECUTION_COMPLETED,
            {
                "call_id": result.response.call_id,
                "tool_id": result.response.tool_id,
                "ok": result.response.exit_code == 0,
                "attempted": True,
                "exit_code": result.response.exit_code,
            },
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.TOOL_RESPONSE,
                content=_tool_response_capture(result.response),
                artifact_refs=result.response.artifacts,
            ),
        )

    def _emit(
        self,
        kind: EnvironmentEventKind,
        payload: dict[str, Any],
        *,
        capture: EnvironmentCapture | None = None,
    ) -> None:
        session = self._session
        if session is None:
            return
        try:
            self._events.emit(kind, session, payload, capture)
        except Exception as exc:  # noqa: BLE001 - trajectory recording is best-effort
            message = f"{kind.value}: {type(exc).__name__}: event recording failed"
            session.event_errors.append(message)
            logger.exception(
                "failed to record %s for robot environment session %s",
                kind.value,
                session.session_id,
            )


def _stopped_episode_payload(turns_used: int, steps_used: int) -> dict[str, Any]:
    return {
        "environment_terminated": True,
        "environment_success": False,
        "next_action_required": False,
        "turns_used": turns_used,
        "episode_steps_used": steps_used,
    }


def _initial_model_content(
    *,
    instruction: str,
    observation_text: str,
    image_blocks: tuple[Mapping[str, Any], ...],
) -> str | list[dict[str, Any]]:
    if not image_blocks:
        return f"{instruction}\n\n{observation_text}"
    return [
        {"type": "text", "text": instruction},
        {"type": "text", "text": observation_text},
        *[dict(block) for block in image_blocks],
    ]


def _capture_model_action(action: Any) -> Any:
    if isinstance(action, (str, Mapping)):
        return action
    dump = getattr(action, "model_dump", None)
    if callable(dump):
        try:
            value = dump()
        except Exception:  # noqa: BLE001 - a capture should never fail the episode
            return ""
        return value if isinstance(value, (str, Mapping)) else ""
    return str(action)


def _tool_request_capture(request: ToolRequest) -> dict[str, Any]:
    return {
        "call_id": request.call_id,
        "tool_id": request.tool_id,
        "arguments": request.arguments,
        "source": request.source,
    }


def _tool_response_capture(response: ToolResponse) -> dict[str, Any]:
    return {
        "call_id": response.call_id,
        "tool_id": response.tool_id,
        "stdout": response.stdout,
        "stderr": response.stderr,
        "exit_code": response.exit_code,
        "artifacts": [ref.model_dump(mode="json") for ref in response.artifacts],
    }


def _tool_error_capture(error: ToolError) -> dict[str, Any]:
    return {
        "call_id": error.call_id,
        "tool_id": error.tool_id,
        "stage": error.stage,
        "code": error.code,
        "message": error.message,
    }
