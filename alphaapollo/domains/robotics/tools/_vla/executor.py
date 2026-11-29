# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Execution handler (``VLAActTool``) for bounded closed-loop VLA segments."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import KW_ONLY, dataclass
from typing import Any

from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    PublicRobotTransition,
    RobotEpisode,
    is_robot_episode,
    read_robot_action_capabilities,
)
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.tools._shared import (
    ToolArgumentError,
    jaw_openings_m,
)
from alphaapollo.domains.robotics.tools._vla.contracts import (
    MAX_ACTIONS_LIMIT,
    VLA_ACT_SPEC,
    VLAProvider,
    _positive_int,
)
from alphaapollo.domains.robotics.tools._vla.receipts import (
    _VLACallState,
    build_failure_response,
    build_success_payload,
)
from alphaapollo.domains.robotics.tools._vla.stepping import (
    execute_action,
    execute_chunk,
    predict_chunk,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    VLAStallPolicy,
    _chunk_motion_summary,
    _ee_positions,
    _gripper_closed,
    _lifted_arm,
    _measured_motion,
    detect_stall,
)
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)

_FACADE_MODULE = "alphaapollo.domains.robotics.tools.vla"
_monotonic = time.monotonic


def _facade_attr(name: str, default: Any) -> Any:
    """Resolve an attribute from ``tools.vla`` when loaded so monkeypatches apply."""
    facade = sys.modules.get(_FACADE_MODULE)
    return default if facade is None else getattr(facade, name, default)


@dataclass(slots=True)
class VLAActTool:
    """Execute a provider-planned action chunk within a bounded action budget.

    ``default_max_actions`` applies when the model omits the argument;
    ``max_actions_limit`` is the ceiling it may never exceed.  A composition
    that narrows the ceiling should narrow the advertised schema with
    :func:`vla_act_spec` too, so the model is told the bound it is held to.
    ``action_receipts`` opts in to the stop reason, requested/effective limits,
    step accounting and measured endpoint motion on every confirmed segment;
    when off, ``stop_reason`` is reported only for a gripper handoff request.
    """

    provider: VLAProvider
    episode: RobotEpisode
    default_max_actions: int = 25
    max_actions_limit: int = MAX_ACTIONS_LIMIT
    action_receipts: bool = False
    measured_jaw_openings: bool = False
    stall_policy: VLAStallPolicy | None = None
    _: KW_ONLY
    min_actions: int | None = None
    episode_deadline_monotonic: float | None = None

    def __post_init__(self) -> None:
        if self.stall_policy is not None and not isinstance(self.stall_policy, VLAStallPolicy):
            raise TypeError("stall_policy must be VLAStallPolicy")
        if not isinstance(self.provider, VLAProvider):
            raise TypeError("provider must implement VLAProvider")
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")
        self.max_actions_limit = _positive_int(
            self.max_actions_limit,
            name="max_actions_limit",
        )
        if self.max_actions_limit > MAX_ACTIONS_LIMIT:
            raise ValueError(f"max_actions_limit must be <= {MAX_ACTIONS_LIMIT}")
        self.default_max_actions = _positive_int(
            self.default_max_actions,
            name="default_max_actions",
        )
        if self.default_max_actions > self.max_actions_limit:
            raise ValueError("default_max_actions must be <= max_actions_limit")
        if type(self.action_receipts) is not bool:
            raise TypeError("action_receipts must be a boolean")
        if self.min_actions is not None:
            self.min_actions = _positive_int(self.min_actions, name="min_actions")
            if self.min_actions > self.max_actions_limit:
                raise ValueError("min_actions must be <= max_actions_limit")
        if type(self.measured_jaw_openings) is not bool:
            raise TypeError("measured_jaw_openings must be a boolean")

    def _resolve_action_budget(
        self,
        raw_max_actions: object,
        context: ExecutionContext,
    ) -> tuple[int, int, int]:
        """Validate, floor, and clamp the per-call action budget."""
        max_actions = raw_max_actions
        # The catalog accepts integral floats for integer parameters.
        if isinstance(max_actions, float) and max_actions.is_integer():
            max_actions = int(max_actions)
        try:
            max_actions = _positive_int(max_actions, name="max_actions")
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from exc
        if max_actions > self.max_actions_limit:
            raise ToolArgumentError(f"max_actions must be <= {self.max_actions_limit}")
        requested_max_actions = max_actions
        if self.min_actions is not None and max_actions < self.min_actions:
            # The VLA re-predicts per chunk; tiny calls only add overhead.
            max_actions = self.min_actions
        # The environment owns the remaining episode allowance; the
        # model-controlled max_actions can only narrow it. One RobotAction
        # is exactly one native step, so the clamped action budget IS the
        # step budget for this call.
        action_limit = context.effective_max_steps(max_actions)
        if action_limit is None or action_limit < 1:
            raise RuntimeError("vla_act could not resolve a positive action limit")
        return requested_max_actions, max_actions, action_limit

    def _prepare_gripper_handoff(self, grip_event: object) -> tuple[str | None, Any, Any, bool]:
        """Validate an optional gripper-command handoff request and read initial state."""
        if grip_event is None:
            return None, None, None, False
        if grip_event not in ("open_to_closed", "closed_to_open"):
            raise ToolArgumentError("unknown stop_on_gripper_change")
        capabilities = read_robot_action_capabilities(self.episode)
        layout = capabilities.native_layout if capabilities is not None else None
        read_grip = getattr(self.episode, "gripper_command", None)
        if not callable(read_grip) or layout is None or layout.binary_gripper_channel is None:
            raise ToolArgumentError("gripper handoff requires a declared single gripper command")
        return grip_event, read_grip, read_grip(), grip_event == "open_to_closed"

    def _resolve_deadlines(self, context: ExecutionContext) -> tuple[float | None, float | None]:
        """Compute the shared provider timeout deadline and overall loop deadline."""
        total_timeout = context.effective_timeout_s()
        now_fn = _facade_attr("_monotonic", _monotonic)
        tool_deadline = None if total_timeout is None else now_fn() + total_timeout
        deadline = self.episode_deadline_monotonic
        if deadline is None:
            deadline = tool_deadline
        elif tool_deadline is not None:
            deadline = min(deadline, tool_deadline)
        return tool_deadline, deadline

    def _predict_chunk(
        self,
        state: _VLACallState,
        *,
        instruction: str,
        observation: PublicRobotObservation,
        remaining_actions: int,
        tool_deadline: float | None,
        now: float,
    ) -> tuple[VLAResult, Any]:
        """Run one provider prediction, record evidence metadata, and validate the chunk."""
        return predict_chunk(
            self.provider,
            state,
            instruction=instruction,
            observation=observation,
            remaining_actions=remaining_actions,
            tool_deadline=tool_deadline,
            now=now,
        )

    def _execute_action(self, state: _VLACallState, action: Any) -> PublicRobotTransition:
        """Execute one native robot action and enforce exact +1 cumulative step progress."""
        return execute_action(self.episode, state, action)

    def _execute_chunk(
        self,
        state: _VLACallState,
        prediction: VLAResult,
        provider_scope: Any,
        *,
        deadline: float | None,
        lift_watch: bool,
        grip_event: str | None,
        read_grip: Any,
        desired_grip: bool,
    ) -> PublicRobotTransition:
        """Step through one predicted chunk, checking deadline and early-stop triggers."""
        return execute_chunk(
            self.episode,
            state,
            prediction,
            provider_scope,
            stall_policy=self.stall_policy,
            deadline=deadline,
            lift_watch=lift_watch,
            grip_event=grip_event,
            read_grip=read_grip,
            desired_grip=desired_grip,
            execute_action_fn=self._execute_action,
            now_fn=_facade_attr("_monotonic", _monotonic),
            jaw_openings_fn=_facade_attr("jaw_openings_m", jaw_openings_m),
            lifted_arm_fn=_facade_attr("_lifted_arm", _lifted_arm),
        )

    def _build_success_payload(
        self,
        state: _VLACallState,
        *,
        requested_max_actions: int,
        effective_requested_max_actions: int,
        action_limit: int,
        grip_event: str | None,
        measure_jaws: bool,
        initial_gaps: dict[str, float],
    ) -> dict[str, Any]:
        """Verify final step accounting and assemble the confirmed tool response payload."""
        return build_success_payload(
            self.episode,
            state,
            action_receipts=self.action_receipts,
            stall_policy=self.stall_policy,
            min_actions=self.min_actions,
            requested_max_actions=requested_max_actions,
            effective_requested_max_actions=effective_requested_max_actions,
            action_limit=action_limit,
            grip_event=grip_event,
            measure_jaws=measure_jaws,
            initial_gaps=initial_gaps,
            measured_motion_fn=_facade_attr("_measured_motion", _measured_motion),
            jaw_openings_fn=_facade_attr("jaw_openings_m", jaw_openings_m),
            chunk_motion_summary_fn=_facade_attr("_chunk_motion_summary", _chunk_motion_summary),
        )

    def _build_failure_response(
        self,
        request: ToolRequest,
        exc: Exception,
        state: _VLACallState,
    ) -> ToolResponse:
        """Assemble a failure response with verified progress or explicit uncertainty."""
        return build_failure_response(self.episode, request, exc, state)

    def _should_stop_before_predict(
        self,
        state: _VLACallState,
        *,
        deadline: float | None,
        now: float,
    ) -> bool:
        if deadline is not None and now >= deadline:
            if state.transition is None:
                raise TimeoutError("vla_act timeout budget exhausted before any action executed")
            return True
        detect_fn = _facade_attr("detect_stall", detect_stall)
        if self.stall_policy is not None and detect_fn(state.snapshots, self.stall_policy):
            state.stalled = True
            return True
        return False

    def _record_first_observation(
        self, state: _VLACallState, observation: PublicRobotObservation
    ) -> None:
        if state.first_observation is None:
            state.first_observation = observation
            if self.stall_policy is not None:
                state.snapshots.append(_ee_positions(observation))
                state.grip_now = state.grip_first = _gripper_closed(self.episode)

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if request.tool_id != VLA_ACT_SPEC.tool_id:
            raise ValueError(f"VLAActTool cannot execute {request.tool_id!r}")
        instruction = request.arguments["instruction"]
        raw_max_actions = request.arguments.get("max_actions", self.default_max_actions)
        state = _VLACallState()
        try:
            requested_max_actions, max_actions, action_limit = self._resolve_action_budget(
                raw_max_actions, context
            )
            initial_status = self.episode.status()
            if initial_status.done:
                raise RuntimeError("the episode is already terminal")
            state.episode_steps_before = initial_status.episode_steps_used

            grip_event, read_grip, state.previous_grip, desired_grip = (
                self._prepare_gripper_handoff(request.arguments.get("stop_on_gripper_change"))
            )
            jaws_fn = _facade_attr("jaw_openings_m", jaw_openings_m)
            lift_watch = request.arguments.get("stop_when_object_lifted") is True
            if lift_watch and not jaws_fn(self.episode):
                raise ToolArgumentError("stop_when_object_lifted needs measured jaw gaps")

            # Re-predict between chunks until the action budget is spent or the
            # episode ends: one call completes a whole closed-loop skill segment.
            # The call-level timeout is one budget across every re-prediction.
            tool_deadline, deadline = self._resolve_deadlines(context)
            # Physical pad separation is part of the grounded-grasp ablation only.
            measure_jaws = self.action_receipts and self.measured_jaw_openings
            initial_gaps = jaws_fn(self.episode) if measure_jaws else {}

            while state.actions_executed < action_limit:
                now = _facade_attr("_monotonic", _monotonic)()
                if self._should_stop_before_predict(state, deadline=deadline, now=now):
                    break
                observation = self.episode.observe()
                self._record_first_observation(state, observation)
                prediction, provider_scope = self._predict_chunk(
                    state,
                    instruction=instruction,
                    observation=observation,
                    remaining_actions=action_limit - state.actions_executed,
                    tool_deadline=tool_deadline,
                    now=now,
                )
                transition = self._execute_chunk(
                    state,
                    prediction,
                    provider_scope,
                    deadline=deadline,
                    lift_watch=lift_watch,
                    grip_event=grip_event,
                    read_grip=read_grip,
                    desired_grip=desired_grip,
                )
                if transition.done or state.handoff or state.lifted_arm is not None:
                    break

            payload = self._build_success_payload(
                state,
                requested_max_actions=requested_max_actions,
                effective_requested_max_actions=max_actions,
                action_limit=action_limit,
                grip_event=grip_event,
                measure_jaws=measure_jaws,
                initial_gaps=initial_gaps,
            )
            stdout = json.dumps(payload, sort_keys=True)
        except Exception as exc:  # noqa: BLE001 - provider/backend faults are episode data
            return self._build_failure_response(request, exc, state)
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
        )

    def close(self) -> None:
        """Close the provider; ``RobotEnvironment`` owns backend cleanup."""

        close = getattr(self.provider, "close", None)
        if callable(close):
            close()
