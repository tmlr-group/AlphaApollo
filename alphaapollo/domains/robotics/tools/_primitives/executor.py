# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Deterministic manipulation primitives executed through ``RobotEpisode``.

The preferred path sends bounded world-frame pose targets through the backend's
semantic EEF contract, including RoboCasa's mobile controller. Legacy LIBERO-class
arms can use the declared seven-channel OSC layout. Both paths close on measured
position and full orientation, stop on lack of progress, and preserve the last
validated gripper command unless explicitly overridden. Unknown grip intent is
an error, not a guess from finger width. Every action belongs to RobotEpisode's
budget and lifecycle. These controllers do not plan collision-free paths.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION
from alphacore.environments.robotics.schemas import (
    RobotActionCapabilities,
    RobotActionRequirements,
)

from alphaapollo.domains.robotics.runtime import (
    PublicRobotArmState,
    PublicRobotObservation,
    PublicRobotProprioception,
    PublicRobotTransition,
    RobotEpisode,
    is_robot_episode,
    read_robot_action_capabilities,
)
from alphaapollo.domains.robotics.runtime.episode import (
    ActionDispatchExpired,
    execute_with_dispatch_guard,
)
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.pose import rotate_quaternion, rotation_error
from alphaapollo.domains.robotics.tools._primitives.kinematics import (
    compute_servo_step,
    default_move_tolerance,
    distance_3d,
    profile_step_limits,
    resolve_move_target,
)
from alphaapollo.domains.robotics.tools._primitives.specs import (
    MOVE_TO_SPEC,
    NAMED_ARM_REQUIREMENTS,
    PRIMITIVE_ACTION_REQUIREMENTS,
    RETREAT_SPEC,
    ROTATE_WRIST_SPEC,
    SET_GRIPPER_SPEC,
    build_primitive_catalog,
)
from alphaapollo.domains.robotics.tools._primitives.state import (
    GripperCommandRequired,
    PrimitiveFault,
    build_primitive_action,
    grip_change_required,
    last_grip_command,
    prepare_named_arms,
    read_eef_pos,
    read_eef_quat,
    read_eef_yaw,
    read_proprio,
    resolve_grip_command,
)
from alphaapollo.domains.robotics.tools._shared import (
    GripperCommandPreconditionResponse,
    ToolArgumentError,
    jaw_openings_m,
    runtime_failure,
)
from alphaapollo.domains.robotics.tools.control_arm import (
    CONTROL_ARM_ACTION_REQUIREMENTS,
    EEF_POSE_WORLD_ACTION,
)
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolError,
    ToolRequest,
    ToolResponse,
)

_monotonic = time.monotonic


def _expired(deadline: float | None) -> bool:
    return deadline is not None and _monotonic() >= deadline


@dataclass
class PrimitiveTools:
    episode: RobotEpisode
    allow_target_ref: bool = False
    cancelled: Callable[[], bool] | None = None
    # Grounded-grasp ablation contract: extended move_to/set_gripper schemas and
    # measured arm, aperture and displacement fields in primitive results.
    grounded: bool = False
    _dispatch_deadline: float | None = field(default=None, init=False, repr=False)
    _on_first_dispatch: Callable[[], None] | None = field(default=None, init=False, repr=False)
    _episode_steps_before: int | None = field(default=None, init=False, repr=False)
    _action_in_flight: bool = field(default=False, init=False, repr=False)
    _semantic_pose: bool = field(default=False, init=False, repr=False)
    _named_arm: str | None = field(default=None, init=False, repr=False)
    _other_targets: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    # (tool, arguments) of the last motion call that moved nothing, and how many times in a row.
    _no_motion: tuple[str, str, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")

    @staticmethod
    def action_requirements(
        capabilities: RobotActionCapabilities | None,
    ) -> RobotActionRequirements:
        if capabilities is not None and EEF_POSE_WORLD_ACTION in capabilities.semantic_actions:
            return CONTROL_ARM_ACTION_REQUIREMENTS
        if capabilities is not None and EEF_POSE_NAMED_ARMS_ACTION in capabilities.semantic_actions:
            return NAMED_ARM_REQUIREMENTS
        return PRIMITIVE_ACTION_REQUIREMENTS

    def _last_grip(self) -> bool | None:
        return last_grip_command(self.episode, self._named_arm)

    def _grip_change_required(self, request: ToolRequest) -> bool:
        return grip_change_required(
            self.episode,
            request,
            named_arm=self._named_arm,
            other_targets=self._other_targets,
        )

    def _prepare_named_arms(
        self, request: ToolRequest, observation: PublicRobotObservation
    ) -> None:
        self._named_arm, self._other_targets = prepare_named_arms(
            self.episode,
            request,
            observation,
            grounded=self.grounded,
        )

    def _grip(self, request: ToolRequest) -> float:
        return resolve_grip_command(self.episode, request, named_arm=self._named_arm)

    # -- shared plumbing ------------------------------------------------------
    def _proprio(self) -> PublicRobotProprioception | PublicRobotArmState:
        return read_proprio(self.episode, self._named_arm)

    def _eef_quat(self) -> list[float]:
        return read_eef_quat(self.episode, self._named_arm)

    def _eef_pos(self) -> tuple[float, float, float]:
        return read_eef_pos(self.episode, self._named_arm)

    def _eef_yaw(self) -> float:
        return read_eef_yaw(self.episode, self._named_arm)

    def _step(
        self,
        tool_id: str,
        values: Sequence[float],
        *,
        position: Sequence[float] | None = None,
        orientation: Sequence[float] | None = None,
    ) -> PublicRobotTransition | None:
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("primitive cancelled before sending an action")
        action = build_primitive_action(
            tool_id,
            values,
            semantic_pose=self._semantic_pose,
            named_arm=self._named_arm,
            other_targets=self._other_targets,
            position=position,
            orientation=orientation,
            read_pose=lambda: (self._eef_pos(), self._eef_quat()),
        )
        # Keep this flag set when execute() raises: the action may already have
        # reached the robot even though no transition came back to us.  The
        # outer failure envelope must report progress as uncertain rather than
        # inviting a retry with a fabricated zero-step result.
        if _expired(self._dispatch_deadline):
            return None
        try:
            transition = execute_with_dispatch_guard(self.episode, action, self._begin_dispatch)
        except ActionDispatchExpired:
            return None
        self._action_in_flight = False
        return transition

    def _begin_dispatch(self) -> None:
        if _expired(self._dispatch_deadline):
            raise ActionDispatchExpired("primitive deadline expired before sending an action")
        if self._on_first_dispatch is not None:
            self._on_first_dispatch()
            self._on_first_dispatch = None
        self._action_in_flight = True

    @staticmethod
    def _raise_if_no_progress(tool_id: str, used: int) -> None:
        """Mirror ``vla_act``: partial progress is a result, none is a timeout."""

        if used == 0:
            raise ActionDispatchExpired(
                f"{tool_id} timeout budget exhausted before any action executed"
            )

    def _failure_progress(self) -> tuple[dict[str, int], bool]:
        """Return counters only when the episode snapshot remains trustworthy."""

        if self._action_in_flight or self._episode_steps_before is None:
            return {}, self._action_in_flight
        try:
            after = self.episode.status().episode_steps_used
        except Exception:
            return {}, True
        delta = after - self._episode_steps_before
        if delta < 0:
            return {}, True
        return {
            "simulator_steps_executed": delta,
            "episode_steps_used": after,
        }, False

    @staticmethod
    def _consume_steps(
        used: int,
        transition: PublicRobotTransition,
        *,
        limit: int,
    ) -> int:
        if transition.simulator_steps_executed < 1:
            raise PrimitiveFault("primitive episode reported no native-step progress")
        consumed = used + transition.simulator_steps_executed
        if consumed > limit:
            raise PrimitiveFault(
                "primitive backend exceeded the native-step budget: "
                f"limit={limit}, consumed={consumed}"
            )
        return consumed

    def _result(
        self,
        request: ToolRequest,
        *,
        reached: bool,
        error: float,
        simulator_steps_executed: int,
        stop_reason: str,
        extra: Mapping[str, Any] | None = None,
    ) -> ToolResponse:
        payload: dict[str, Any] = {
            "primitive": request.tool_id,
            "reached": reached,
            "error": round(error, 5),
            "simulator_steps_executed": simulator_steps_executed,
            "episode_steps_used": self.episode.status().episode_steps_used,
            "stop_reason": stop_reason,
        }
        if self.grounded and self._named_arm is not None:
            arm = self.episode.observe().arms[self._named_arm]
            payload.update(arm=self._named_arm, gripper_opening_normalized=arm.gripper_opening)
            gap = jaw_openings_m(self.episode).get(self._named_arm)
            if gap is not None:
                payload["jaw_opening_m"] = gap
        if extra:
            payload.update(extra)
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(payload, sort_keys=True),
        )

    # -- primitives -----------------------------------------------------------
    def _set_gripper(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        *,
        deadline: float | None = None,
    ) -> ToolResponse:
        command = -1.0 if request.arguments["open"] else 1.0
        requested_steps = int(request.arguments.get("steps", 8))
        steps = context.effective_max_steps(requested_steps)
        if steps is None:
            raise PrimitiveFault("set_gripper could not resolve a step limit")
        transition = None
        used = 0
        stop_reason = "step_limit"
        position = self._eef_pos() if self._semantic_pose else None
        orientation = self._eef_quat() if self._semantic_pose else None
        while used < steps:
            if _expired(deadline):
                self._raise_if_no_progress(request.tool_id, used)
                stop_reason = "timeout"
                break
            transition = self._step(
                request.tool_id,
                [0.0] * 6 + [command],
                position=position,
                orientation=orientation,
            )
            if transition is None:
                self._raise_if_no_progress(request.tool_id, used)
                stop_reason = "timeout"
                break
            used = self._consume_steps(used, transition, limit=steps)
            if transition.done:
                stop_reason = "episode_terminal"
                break
        if used >= requested_steps and stop_reason != "episode_terminal":
            stop_reason = "command_completed"
        return self._result(
            request,
            reached=used >= requested_steps,
            error=0.0,
            simulator_steps_executed=used,
            stop_reason=stop_reason,
            extra={"gripper": "open" if command < 0 else "closed", "error_unit": "none"},
        )

    def _servo_position(
        self,
        request: ToolRequest,
        target: tuple[float, float, float],
        *,
        max_steps: int,
        tolerance_m: float,
        grip: float,
        orientation: Sequence[float] | None = None,
        tolerance_rad: float = 0.02,
        profile: str = "standard",
        deadline: float | None = None,
    ) -> ToolResponse:
        orientation = self._eef_quat() if orientation is None else orientation
        initial_position = self._eef_pos()
        translation_limit, rotation_limit = profile_step_limits(profile)
        used = 0
        stop_reason = "step_limit"
        max_position_drift = 0.0
        best_error = math.inf
        last_progress = 0
        while used < max_steps:
            current = self._eef_pos()
            rotation = rotation_error(orientation, self._eef_quat())
            position_error = math.dist(target, current)
            orientation_error = float(np.linalg.norm(rotation))
            if position_error <= tolerance_m and orientation_error <= tolerance_rad:
                # A pose-only no-op must still send a new explicit gripper command.
                if used or not self._grip_change_required(request):
                    stop_reason = "target_reached"
                    break
            if _expired(deadline):
                self._raise_if_no_progress(request.tool_id, used)
                stop_reason = "timeout"
                break
            # Require progress over a window, not every step: contact and controller
            # settling may temporarily increase either error.
            normalized_error = max(position_error / tolerance_m, orientation_error / tolerance_rad)
            if normalized_error < best_error - 0.05:
                best_error, last_progress = normalized_error, used
            elif used - last_progress >= 20:
                stop_reason = "stalled"
                break
            command, next_position, next_orientation = compute_servo_step(
                target=target,
                current=current,
                current_quat=self._eef_quat(),
                rotation=rotation,
                position_error=position_error,
                orientation_error=orientation_error,
                grip=grip,
                translation_limit=translation_limit,
                rotation_limit=rotation_limit,
            )
            transition = self._step(
                request.tool_id,
                command,
                position=next_position,
                orientation=next_orientation,
            )
            if transition is None:
                self._raise_if_no_progress(request.tool_id, used)
                stop_reason = "timeout"
                break
            used = self._consume_steps(used, transition, limit=max_steps)
            max_position_drift = max(
                max_position_drift, math.dist(initial_position, self._eef_pos())
            )
            if transition.done:
                stop_reason = "episode_terminal"
                break
        position_error = self._distance(target)
        orientation_error = float(np.linalg.norm(rotation_error(orientation, self._eef_quat())))
        reached = position_error <= tolerance_m and orientation_error <= tolerance_rad
        if reached and stop_reason == "step_limit":
            stop_reason = "target_reached"
        rotating = request.tool_id == "rotate_wrist"
        no_motion = {}
        if used == 0 and reached:
            # A planner can loop on a target it has already reached; say so and count it.
            key = json.dumps(dict(request.arguments), sort_keys=True, default=str)
            last = self._no_motion
            repeats = last[2] + 1 if last is not None and last[:2] == (request.tool_id, key) else 1
            self._no_motion = (request.tool_id, key, repeats)
            no_motion = {
                "no_motion": {
                    "repeats": repeats,
                    "note": (
                        "the arm was already at this target, so nothing moved and the scene is "
                        "unchanged; the same call again changes nothing"
                    ),
                }
            }
        else:
            self._no_motion = None
        return self._result(
            request,
            reached=reached,
            error=orientation_error if rotating else position_error,
            simulator_steps_executed=used,
            stop_reason=stop_reason,
            extra={
                **({"profile": profile} if "profile" in request.arguments else {}),
                "target": list(target),
                **(
                    {
                        "initial_eef_pos": list(initial_position),
                        "eef_delta_m": (np.asarray(self._eef_pos()) - initial_position).tolist(),
                    }
                    if self.grounded
                    else {}
                ),
                "final_eef_pos": list(self._eef_pos()),
                "error_unit": "rad" if rotating else "m",
                "position_error_m": position_error,
                "orientation_error_rad": orientation_error,
                **(
                    {
                        "position_hold_satisfied": max_position_drift <= tolerance_m,
                        "max_position_drift_m": max_position_drift,
                    }
                    if rotating
                    else {}
                ),
                "final_yaw_rad": self._eef_yaw(),
                "gripper": "closed" if grip > 0 else "open",
                **no_motion,
            },
        )

    def _distance(self, target: tuple[float, float, float]) -> float:
        return distance_3d(target, self._eef_pos())

    def _rotate_wrist(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        *,
        deadline: float | None = None,
    ) -> ToolResponse:
        delta = float(request.arguments["delta_yaw_rad"])
        requested_steps = int(request.arguments.get("max_steps", 40))
        max_steps = context.effective_max_steps(requested_steps)
        if max_steps is None:
            raise PrimitiveFault("rotate_wrist could not resolve a step limit")
        tolerance = float(request.arguments.get("tolerance_rad", 0.02))
        return self._servo_position(
            request,
            self._eef_pos(),
            max_steps=max_steps,
            tolerance_m=float(request.arguments.get("tolerance_m", 0.01)),
            tolerance_rad=tolerance,
            grip=self._grip(request),
            orientation=rotate_quaternion(self._eef_quat(), [0.0, 0.0, delta]),
            deadline=deadline,
        )

    # -- dispatch -------------------------------------------------------------
    @record_handler
    def execute(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        *,
        deadline: float | None = None,
        on_first_dispatch: Callable[[], None] | None = None,
    ) -> ToolResponse:
        self._episode_steps_before = None
        self._action_in_flight = False
        self._named_arm = None
        self._other_targets = {}
        try:
            timeout_s = context.effective_timeout_s()
            if timeout_s is not None:
                local_deadline = _monotonic() + timeout_s
                deadline = local_deadline if deadline is None else min(deadline, local_deadline)
            self._dispatch_deadline = deadline
            self._on_first_dispatch = on_first_dispatch
            initial_status = self.episode.status()
            self._episode_steps_before = initial_status.episode_steps_used
            capabilities = read_robot_action_capabilities(self.episode)
            named_capable = (
                capabilities is not None
                and EEF_POSE_NAMED_ARMS_ACTION in capabilities.semantic_actions
            )
            observation = self.episode.observe() if named_capable else None
            arm_names = (
                tuple(observation.arms) if observation is not None and observation.arms else None
            )
            catalog = build_primitive_catalog(
                grounded=self.grounded,
                arm_names=arm_names,
                allow_target_ref=self.allow_target_ref,
                tool_id=request.tool_id,
            )
            validated = catalog.resolve(request)
            if isinstance(validated, ToolError):
                raise ToolArgumentError(validated.message)
            if initial_status.done:
                raise PrimitiveFault("the episode is already terminal")
            if observation is not None and observation.arms:
                self._prepare_named_arms(request, observation)
            self._semantic_pose = (
                self._named_arm is not None
                or self.action_requirements(capabilities) is CONTROL_ARM_ACTION_REQUIREMENTS
            )
            if request.tool_id == SET_GRIPPER_SPEC.tool_id:
                return self._set_gripper(request, context, deadline=deadline)
            if request.tool_id == RETREAT_SPEC.tool_id:
                distance = float(request.arguments.get("distance_m", 0.1))
                x, y, z = self._eef_pos()
                grip = self._grip(request)
                requested_steps = int(request.arguments.get("max_steps", 60))
                max_steps = context.effective_max_steps(requested_steps)
                if max_steps is None:
                    raise PrimitiveFault("retreat could not resolve a step limit")
                return self._servo_position(
                    request,
                    (x, y, z + distance),
                    max_steps=max_steps,
                    tolerance_m=0.01,
                    grip=grip,
                    deadline=deadline,
                )
            if request.tool_id == MOVE_TO_SPEC.tool_id:
                target, goal_orientation = resolve_move_target(
                    request,
                    episode=self.episode,
                    start_pos=self._eef_pos(),
                    read_eef_quat=self._eef_quat,
                    initial_steps_used=initial_status.episode_steps_used,
                )
                grip = self._grip(request)
                requested_steps = int(request.arguments.get("max_steps", 60))
                max_steps = context.effective_max_steps(requested_steps)
                if max_steps is None:
                    raise PrimitiveFault("move_to could not resolve a step limit")
                profile = request.arguments.get("profile", "standard")
                return self._servo_position(
                    request,
                    target,
                    orientation=goal_orientation,
                    max_steps=max_steps,
                    profile=profile,
                    tolerance_m=float(
                        request.arguments.get(
                            "tolerance_m",
                            default_move_tolerance(request.arguments.get("profile")),
                        )
                    ),
                    grip=grip,
                    deadline=deadline,
                )
            if request.tool_id == ROTATE_WRIST_SPEC.tool_id:
                return self._rotate_wrist(request, context, deadline=deadline)
        except GripperCommandRequired as exc:
            executed, progress_uncertain = self._failure_progress()
            response = runtime_failure(
                request, exc, executed=executed, progress_uncertain=progress_uncertain
            )
            return GripperCommandPreconditionResponse(response, required_parameters=exc.parameters)
        except Exception as exc:  # noqa: BLE001 - primitive faults are episode data
            executed, progress_uncertain = self._failure_progress()
            if isinstance(exc, ActionDispatchExpired) and not progress_uncertain:
                return runtime_failure(
                    request, exc, executed={**executed, "stop_reason": "timeout"}
                )
            return runtime_failure(
                request,
                exc,
                executed=executed,
                progress_uncertain=progress_uncertain,
            )
        finally:
            self._dispatch_deadline = None
            self._on_first_dispatch = None
            self._episode_steps_before = None
            self._action_in_flight = False
        raise ValueError(f"PrimitiveTools cannot execute {request.tool_id!r}")

    def close(self) -> None:
        """Nothing owned: ``RobotEnvironment`` owns backend cleanup."""
