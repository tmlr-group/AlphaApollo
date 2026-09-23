# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Deterministic manipulation primitives executed through ``RobotEpisode``.

Each primitive is a small feedback controller over the 7-dim OSC delta action
convention used by LIBERO-class arms: ``[dx, dy, dz, dax, day, daz, gripper]``
with every channel normalized to ``[-1, 1]``. The loops close on
proprioceptive feedback (``robot0_eef_pos`` / ``robot0_eef_quat``), so the
controller's exact per-unit scaling only affects step count, never the reached
target. Every simulator step goes through ``RobotEpisode.execute`` and counts
against the episode budget; primitives stop immediately on a terminal
transition and report it.

World-frame yaw is recovered as ``atan2(R[1, 0], R[0, 0])`` from the
end-effector rotation matrix — robust in gripper-down configurations where
Euler-angle decompositions flip charts.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from alphaapollo.common.execution.robotics import (
    PublicRobotProprioception,
    PublicRobotTransition,
    RobotAction,
    RobotEpisode,
    is_robot_episode,
)
from alphaapollo.common.execution.robotics.evidence import record_handler
from alphaapollo.common.execution.robotics.schemas import (
    RobotActionComponent,
    RobotActionLayout,
    RobotActionRequirements,
)
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.robotics._shared import (
    object_schema,
    runtime_failure,
)

PRIMITIVE_ACTION_LAYOUT = RobotActionLayout(
    layout_id="osc_pose_delta_7d.v1",
    action_kind="continuous",
    controller_type="osc_pose",
    control_mode="delta_achieved_goal",
    components=(
        RobotActionComponent(
            name="position",
            width=3,
            representation="delta_xyz",
            unit="normalized_command",
            frame="world",
            value_range=(-1.0, 1.0),
        ),
        RobotActionComponent(
            name="rotation",
            width=3,
            representation="axis_angle_delta",
            unit="normalized_command",
            frame="world",
            value_range=(-1.0, 1.0),
        ),
        RobotActionComponent(
            name="gripper",
            width=1,
            representation="binary_close_positive",
            unit="normalized_command",
            frame="gripper",
            value_range=(-1.0, 1.0),
        ),
    ),
    robot_ids=("primary",),
    end_effector_ids=("primary",),
)

PRIMITIVE_ACTION_REQUIREMENTS = RobotActionRequirements(
    source="robotics manipulation primitives",
    native_layout=PRIMITIVE_ACTION_LAYOUT,
)


PRIMITIVE_TOOL_SOURCE = "AlphaApollo robotics manipulation primitives"

# Conservative normalized-command bounds; the closed loop absorbs scale error.
_POS_METERS_PER_UNIT = 0.05
_ROT_RADIANS_PER_UNIT = 0.5
_POS_COMMAND_CLIP = 0.6
_ROT_COMMAND_CLIP = 0.25


_HOLD_GRIPPER = {
    "hold_gripper_closed": {
        "type": "boolean",
        "description": "Keep the gripper closed while moving (default: open).",
    }
}

SET_GRIPPER_SPEC = ToolSpec(
    tool_id="set_gripper",
    description=(
        "Open or close the gripper in place by holding the command for a few "
        "simulator steps. Close to secure a grasp; re-issue close after a "
        "lift to lock a slipping grasp."
    ),
    parameters=object_schema(
        {
            "open": {"type": "boolean", "description": "True opens, false closes."},
            "steps": {
                "type": "integer",
                "minimum": 1,
                "maximum": 40,
                "description": "Simulator steps to hold the command (default 8).",
            },
        },
        required=("open",),
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)

RETREAT_SPEC = ToolSpec(
    tool_id="retreat",
    description=(
        "Lift the end effector straight up (world +z) by a distance — the "
        "standard recovery move after a failed or uncertain grasp, and the "
        "safe first move before a long traversal."
    ),
    parameters=object_schema(
        {
            "distance_m": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": 0.5,
                "description": "Vertical retreat distance in meters (default 0.1).",
            },
            **_HOLD_GRIPPER,
        }
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)

MOVE_TO_SPEC = ToolSpec(
    tool_id="move_to",
    description=(
        "Servo the end effector to a world-frame position in meters, closing "
        "on proprioceptive feedback. Holds orientation; the gripper stays "
        "open unless hold_gripper_closed. Prefer several short moves of a few "
        "centimeters over one long traversal, and approach targets from "
        "above: move at carry height first, then descend vertically. Use "
        "view_env_state for the current position."
    ),
    parameters=object_schema(
        {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 200},
            "tolerance_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.1},
            **_HOLD_GRIPPER,
        },
        required=("x", "y", "z"),
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)

ROTATE_WRIST_SPEC = ToolSpec(
    tool_id="rotate_wrist",
    description=(
        "Rotate the wrist about the world z-axis by a relative angle in "
        "radians, closing on measured yaw. Use to align the gripper with an "
        "object's orientation before grasping."
    ),
    parameters=object_schema(
        {
            "delta_yaw_rad": {
                "type": "number",
                "minimum": -3.15,
                "maximum": 3.15,
                "description": "Relative world-frame yaw in radians.",
            },
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 120},
            "tolerance_rad": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
            **_HOLD_GRIPPER,
        },
        required=("delta_yaw_rad",),
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)


class PrimitiveFault(RuntimeError):
    """A primitive could not run against this backend's observation contract."""


def _clip(value: float, bound: float) -> float:
    return max(-bound, min(bound, value))


def _yaw_from_quat(quat: Sequence[float]) -> float:
    """World-frame yaw from an xyzw quaternion via atan2(R[1,0], R[0,0])."""

    x, y, z, w = (float(v) for v in quat)
    r10 = 2.0 * (x * y + w * z)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(r10, r00)


_monotonic = time.monotonic


def _expired(deadline: float | None) -> bool:
    return deadline is not None and _monotonic() >= deadline


@dataclass
class PrimitiveTools:
    episode: RobotEpisode
    _episode_steps_before: int | None = field(default=None, init=False, repr=False)
    _action_in_flight: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")

    # -- shared plumbing ------------------------------------------------------
    def _proprio(self) -> PublicRobotProprioception:
        source = self.episode.observe().proprioception
        if source is None or source.end_effector_position_m is None:
            raise PrimitiveFault(
                "this episode does not expose end-effector position proprioception; "
                "primitives require a LIBERO-class 7-dim OSC arm"
            )
        return source

    def _eef_pos(self) -> tuple[float, float, float]:
        pos = self._proprio().end_effector_position_m
        assert pos is not None
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    def _eef_yaw(self) -> float:
        quat = self._proprio().end_effector_quaternion_xyzw
        if not isinstance(quat, Sequence) or len(quat) != 4:
            raise PrimitiveFault("this episode does not expose end-effector quaternion")
        return _yaw_from_quat(quat)

    def _step(
        self,
        tool_id: str,
        values: Sequence[float],
    ) -> PublicRobotTransition:
        action = RobotAction(
            kind="continuous",
            arguments={"values": [float(v) for v in values]},
            provenance={"provider": "primitive", "primitive": tool_id},
        )
        # Keep this flag set when execute() raises: the action may already have
        # reached the robot even though no transition came back to us.  The
        # outer failure envelope must report progress as uncertain rather than
        # inviting a retry with a fabricated zero-step result.
        self._action_in_flight = True
        try:
            transition = self.episode.execute(action)
        except Exception:
            raise
        else:
            self._action_in_flight = False
            return transition

    @staticmethod
    def _raise_if_no_progress(tool_id: str, used: int) -> None:
        """Mirror ``vla_act``: partial progress is a result, none is a timeout."""

        if used == 0:
            raise TimeoutError(f"{tool_id} timeout budget exhausted before any action executed")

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
        extra: Mapping[str, Any] | None = None,
    ) -> ToolResponse:
        payload: dict[str, Any] = {
            "primitive": request.tool_id,
            "reached": reached,
            "error": round(error, 5),
            "simulator_steps_executed": simulator_steps_executed,
        }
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
        while used < steps:
            if _expired(deadline):
                self._raise_if_no_progress(request.tool_id, used)
                break
            transition = self._step(request.tool_id, [0.0] * 6 + [command])
            used = self._consume_steps(used, transition, limit=steps)
            if transition.done:
                break
        return self._result(
            request,
            reached=used >= requested_steps,
            error=0.0,
            simulator_steps_executed=used,
            extra={"gripper": "open" if command < 0 else "closed"},
        )

    def _servo_position(
        self,
        request: ToolRequest,
        target: tuple[float, float, float],
        *,
        max_steps: int,
        tolerance_m: float,
        grip: float,
        deadline: float | None = None,
    ) -> ToolResponse:
        transition = None
        used = 0
        error = self._distance(target)
        while used < max_steps:
            if error <= tolerance_m:
                break
            if _expired(deadline):
                self._raise_if_no_progress(request.tool_id, used)
                break
            current = self._eef_pos()
            command = [
                _clip((target[axis] - current[axis]) / _POS_METERS_PER_UNIT, _POS_COMMAND_CLIP)
                for axis in range(3)
            ] + [0.0, 0.0, 0.0, grip]
            transition = self._step(request.tool_id, command)
            used = self._consume_steps(used, transition, limit=max_steps)
            error = self._distance(target)
            if transition.done:
                break
        return self._result(
            request,
            reached=error <= tolerance_m,
            error=error,
            simulator_steps_executed=used,
            extra={"target": list(target), "final_eef_pos": list(self._eef_pos())},
        )

    def _distance(self, target: tuple[float, float, float]) -> float:
        current = self._eef_pos()
        return math.sqrt(sum((target[i] - current[i]) ** 2 for i in range(3)))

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
        grip = 1.0 if request.arguments.get("hold_gripper_closed") else -1.0
        target = self._eef_yaw() + delta
        transition = None
        used = 0
        error = abs(self._angle_error(target))
        while used < max_steps:
            if error <= tolerance:
                break
            if _expired(deadline):
                self._raise_if_no_progress(request.tool_id, used)
                break
            command = [0.0] * 5 + [
                _clip(self._angle_error(target) / _ROT_RADIANS_PER_UNIT, _ROT_COMMAND_CLIP),
                grip,
            ]
            transition = self._step(request.tool_id, command)
            used = self._consume_steps(used, transition, limit=max_steps)
            error = abs(self._angle_error(target))
            if transition.done:
                break
        return self._result(
            request,
            reached=error <= tolerance,
            error=error,
            simulator_steps_executed=used,
            extra={"final_yaw_rad": round(self._eef_yaw(), 5)},
        )

    def _angle_error(self, target: float) -> float:
        error = target - self._eef_yaw()
        while error > math.pi:
            error -= 2.0 * math.pi
        while error < -math.pi:
            error += 2.0 * math.pi
        return error

    # -- dispatch -------------------------------------------------------------
    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        self._episode_steps_before = None
        self._action_in_flight = False
        try:
            initial_status = self.episode.status()
            self._episode_steps_before = initial_status.episode_steps_used
            if initial_status.done:
                raise PrimitiveFault("the episode is already terminal")
            # One deadline spans the whole primitive, servo loop included. It is
            # only ever checked between actions: an action already sent to the
            # robot is never abandoned, so the counters stay exact.
            timeout_s = context.effective_timeout_s()
            deadline = None if timeout_s is None else _monotonic() + timeout_s
            if request.tool_id == SET_GRIPPER_SPEC.tool_id:
                return self._set_gripper(request, context, deadline=deadline)
            if request.tool_id == RETREAT_SPEC.tool_id:
                distance = float(request.arguments.get("distance_m", 0.1))
                grip = 1.0 if request.arguments.get("hold_gripper_closed") else -1.0
                x, y, z = self._eef_pos()
                requested_steps = max(20, int(distance / _POS_METERS_PER_UNIT) * 4)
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
                grip = 1.0 if request.arguments.get("hold_gripper_closed") else -1.0
                requested_steps = int(request.arguments.get("max_steps", 60))
                max_steps = context.effective_max_steps(requested_steps)
                if max_steps is None:
                    raise PrimitiveFault("move_to could not resolve a step limit")
                return self._servo_position(
                    request,
                    (
                        float(request.arguments["x"]),
                        float(request.arguments["y"]),
                        float(request.arguments["z"]),
                    ),
                    max_steps=max_steps,
                    tolerance_m=float(request.arguments.get("tolerance_m", 0.01)),
                    grip=grip,
                    deadline=deadline,
                )
            if request.tool_id == ROTATE_WRIST_SPEC.tool_id:
                return self._rotate_wrist(request, context, deadline=deadline)
        except Exception as exc:  # noqa: BLE001 - primitive faults are episode data
            executed, progress_uncertain = self._failure_progress()
            return runtime_failure(
                request,
                exc,
                executed=executed,
                progress_uncertain=progress_uncertain,
            )
        finally:
            self._episode_steps_before = None
            self._action_in_flight = False
        raise ValueError(f"PrimitiveTools cannot execute {request.tool_id!r}")

    def close(self) -> None:
        """Nothing owned: ``RobotEnvironment`` owns backend cleanup."""


__all__ = [
    "PRIMITIVE_ACTION_LAYOUT",
    "PRIMITIVE_ACTION_REQUIREMENTS",
    "MOVE_TO_SPEC",
    "PRIMITIVE_TOOL_SOURCE",
    "PrimitiveFault",
    "PrimitiveTools",
    "RETREAT_SPEC",
    "ROTATE_WRIST_SPEC",
    "SET_GRIPPER_SPEC",
]
