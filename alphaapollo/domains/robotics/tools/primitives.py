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
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION
from alphacore.environments.robotics.schemas import (
    RobotActionCapabilities,
    RobotActionComponent,
    RobotActionLayout,
    RobotActionRequirements,
)

from alphaapollo.domains.robotics.runtime import (
    PublicRobotArmState,
    PublicRobotObservation,
    PublicRobotProprioception,
    PublicRobotTransition,
    RobotAction,
    RobotEpisode,
    is_robot_episode,
    is_robot_inspection_episode,
    read_robot_action_capabilities,
)
from alphaapollo.domains.robotics.runtime.episode import (
    ActionDispatchExpired,
    execute_with_dispatch_guard,
)
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.pose import (
    local_to_world,
    quaternion,
    rotate_quaternion,
    rotation_error,
    x5_orientation,
)
from alphaapollo.domains.robotics.tools._shared import (
    GripperCommandPreconditionResponse,
    ToolArgumentError,
    back_project_pixel,
    jaw_openings_m,
    last_gripper_command,
    object_schema,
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
    ToolSpec,
)
from alphaapollo.tool_execution.tools.registry import ToolCatalog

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
        "description": (
            "True commands closed, false commands open. Omit to preserve the last "
            "validated boolean gripper command. A continuous-opening policy command "
            "does not establish that boolean. If unknown, specify "
            "this explicitly or call set_gripper first. This is not grasp verification."
        ),
    }
}

SET_GRIPPER_SPEC = ToolSpec(
    tool_id="set_gripper",
    description=(
        "Open or close the gripper in place by holding the command for a few "
        "simulator steps. Completion means the command ran, not that an object "
        "was grasped. Inspect the result before lifting."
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
        "first move before a long traversal. No collision avoidance is provided."
    ),
    parameters=object_schema(
        {
            "distance_m": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": 0.5,
                "description": "Vertical retreat distance in meters (default 0.1).",
            },
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 200},
            **_HOLD_GRIPPER,
        }
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)

MOVE_TO_SPEC = ToolSpec(
    tool_id="move_to",
    description=(
        "Servo the end effector to a world-frame position in meters, closing "
        "on proprioceptive feedback. Corrects orientation drift and preserves "
        "the last known gripper command unless hold_gripper_closed is supplied. "
        "This is bounded servo control, not collision-free path planning. "
        "Prefer several short moves of a few "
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

# Grounded-action variants are published only with the grounded grasp ablation
# (back_project). Default grants keep the specs above.
_GROUNDED_SET_GRIPPER_SPEC = replace(
    SET_GRIPPER_SPEC,
    description=(
        "Open or close the gripper in place by holding the command for a few "
        "simulator steps. Completion means the command ran, not that an object "
        "was grasped. For a manual grasp, test-lift and inspect whether the object follows."
    ),
)

_GROUNDED_MOVE_TO_SPEC = ToolSpec(
    tool_id="move_to",
    description=(
        "Move one end effector to XYZ in metres, preserving orientation by default and the last "
        "validated grip unless explicitly overridden. Choose absolute, relative to the "
        "starting pose in the world-frame axes, or relative in the starting gripper axes. "
        "One call servos until arrival, stall, termination or the step limit (default 60). "
        "Returns resolved target, measured displacement and final error. Plan clearance "
        "before traversing; the controller has no collision avoidance or contact sensing."
    ),
    parameters=object_schema(
        {
            "quaternion_xyzw": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "number"},
                "description": (
                    "Optional absolute unit quaternion of the controlled link in the pose frame."
                ),
            },
            "tool_point_local_m": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {"type": "number"},
                "description": (
                    "Place this point on the tool at the requested XYZ. Offset from the "
                    "measured link origin in its local axes (metres). Default [0,0,0]."
                ),
            },
            "mode": {
                "type": "string",
                "enum": ["absolute", "relative", "gripper_relative"],
                "description": (
                    "XYZ is an absolute position by default, or a displacement in the "
                    "selected axes."
                ),
            },
            **MOVE_TO_SPEC.parameters["properties"],
        },
        required=("x", "y", "z"),
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)


def grounded_primitive_spec(spec: ToolSpec) -> ToolSpec:
    """Return the grounded-ablation contract for set_gripper and move_to."""
    return {
        "set_gripper": _GROUNDED_SET_GRIPPER_SPEC,
        "move_to": _GROUNDED_MOVE_TO_SPEC,
    }.get(spec.tool_id, spec)


def measured_move_spec(spec: ToolSpec) -> ToolSpec:
    """Add a pixel reference only to a grant that includes metric grounding."""
    ref = object_schema(
        {
            "camera": {"type": "string"},
            "pixel": object_schema(
                {axis: {"type": "integer", "minimum": 0} for axis in ("x", "y")},
                required=("x", "y"),
            ),
            "episode_steps_used": {"type": "integer", "minimum": 0},
        },
        required=("camera", "pixel", "episode_steps_used"),
    ) | {
        "description": (
            "Current calibrated surface sample from back_project. XYZ becomes an offset "
            "in the pose frame (metres). Requires absolute mode and a shared "
            "measurement/pose frame."
        )
    }
    return replace(
        spec,
        parameters=object_schema(
            {**spec.parameters["properties"], "target_ref": ref},
            required=spec.parameters["required"],
        ),
    )


ROTATE_WRIST_SPEC = ToolSpec(
    tool_id="rotate_wrist",
    description=(
        "Rotate the wrist about the world z-axis by a relative angle in "
        "radians, closing on full orientation and correcting XYZ drift. "
        "Preserves the last known gripper command. Use to align the gripper with an "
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
            "tolerance_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.1},
            **_HOLD_GRIPPER,
        },
        required=("delta_yaw_rad",),
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)


_PRIMITIVE_CATALOG = ToolCatalog((SET_GRIPPER_SPEC, RETREAT_SPEC, MOVE_TO_SPEC, ROTATE_WRIST_SPEC))

NAMED_ARM_REQUIREMENTS = RobotActionRequirements(
    source="robotics named-arm manipulation primitives",
    semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION}),
)


class _GripperCommandRequired(ToolArgumentError):
    """Public parameter names only; no measured state or private exception detail."""

    def __init__(self, parameters: tuple[str, ...]) -> None:
        self.parameters = parameters
        super().__init__("gripper command is unknown; specify " + ", ".join(parameters))


def primitive_spec(
    spec: ToolSpec, arm_names: tuple[str, ...], *, grounded: bool = False
) -> ToolSpec:
    """Specialize the four primitives for measured environment-origin arm poses.

    ``grounded`` adds the grounded-grasp ablation's motion profile, grasp axes and
    single opposite-gripper override; default grants keep the original schema.
    """
    if not arm_names or len(set(arm_names)) != len(arm_names):
        raise ValueError("arm_names must be nonempty and unique")
    if spec.tool_id not in {item.tool_id for item in _PRIMITIVE_CATALOG.list_specs()}:
        raise ValueError(f"not a manipulation primitive: {spec.tool_id}")
    axes = {}
    if grounded and spec.tool_id == "move_to":
        direction = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
        axes["profile"] = {
            "type": "string",
            "enum": ["standard", "precision"],
            "description": (
                "Standard free-space motion caps translation at 3 cm per step, rotation "
                "at 0.125 rad and defaults to 1 cm arrival tolerance. Precision caps "
                "translation at 1 cm, rotation at 0.05 rad and defaults to 5 mm. "
                "Neither profile senses contact."
            ),
        }
        axes["grasp_axes"] = object_schema(
            {"approach": direction, "jaw": direction}, required=("approach", "jaw")
        ) | {
            "description": "X5 absolute pose-frame directions of local +X approach and +Y jaw. "
            "Use perpendicular vectors instead of quaternion_xyzw."
        }
    other_grip = {}
    if grounded and len(arm_names) == 2:
        other_grip["other_gripper_closed"] = {
            "type": "boolean",
            "description": "Command the opposite gripper. True closes, false opens. "
            "Omit only when a prior semantic action established a boolean command. "
            "After continuous-opening VLA actions provide this explicitly. "
            + (
                "Also provide hold_gripper_closed for the selected arm. "
                if "hold_gripper_closed" in spec.parameters["properties"]
                else ""
            )
            + "Use only one gripper override form.",
        }
    return ToolSpec(
        tool_id=spec.tool_id,
        description=(
            spec.description.replace("world-frame", "environment-origin-frame")
            .replace("world +z", "environment-origin +z")
            .replace("world z-axis", "environment-origin z-axis")
            + " Select arm explicitly. Hold every other arm at its measured pose. "
            "Unknown gripper commands require explicit boolean overrides; measured "
            "opening fractions are not command intent."
        ),
        parameters=object_schema(
            {
                **spec.parameters["properties"],
                **axes,
                **other_grip,
                "arm": {"type": "string", "enum": list(arm_names)},
                "other_grippers_closed": object_schema(
                    {name: {"type": "boolean"} for name in arm_names}
                )
                | {
                    "description": (
                        "Commands for non-selected arms whose last boolean command is "
                        "unknown. Keys must exclude the selected arm. Omit known commands "
                        "to preserve them. True closes, false opens."
                    )
                },
            },
            required=(*spec.parameters.get("required", ()), "arm"),
        ),
        source=spec.source,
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
        if self._named_arm is None:
            return last_gripper_command(self.episode)
        read = getattr(self.episode, "gripper_commands", None)
        commands = read() if callable(read) else {}
        value = commands.get(self._named_arm) if isinstance(commands, Mapping) else None
        return value if type(value) is bool else None

    def _grip_change_required(self, request: ToolRequest) -> bool:
        explicit = request.arguments.get("hold_gripper_closed")
        if explicit is not None and self._last_grip() is not explicit:
            return True
        if self._named_arm is not None:
            read = getattr(self.episode, "gripper_commands", None)
            known = read() if callable(read) else {}
            known = known if isinstance(known, Mapping) else {}
            return any(
                known.get(name) is not target["gripper_closed"]
                for name, target in self._other_targets.items()
            )
        return False

    def _prepare_named_arms(
        self, request: ToolRequest, observation: PublicRobotObservation
    ) -> None:
        self._named_arm = request.arguments["arm"]
        read = getattr(self.episode, "gripper_commands", None)
        known = read() if callable(read) else {}
        known = known if isinstance(known, Mapping) else {}
        overrides = request.arguments.get("other_grippers_closed", {})
        other_names = set(observation.arms) - {self._named_arm}
        if "other_gripper_closed" in request.arguments:
            if len(other_names) != 1 or "other_grippers_closed" in request.arguments:
                raise ToolArgumentError("use one gripper override form for the opposite arm")
            overrides = dict.fromkeys(other_names, request.arguments["other_gripper_closed"])
        if set(overrides) - other_names:
            raise ToolArgumentError("other_grippers_closed must name only non-selected arms")
        if any(
            state.end_effector_frame != "environment_origin" for state in observation.arms.values()
        ):
            raise PrimitiveFault("named-arm primitives require environment_origin poses")
        missing: list[str] = []
        if (
            request.tool_id != SET_GRIPPER_SPEC.tool_id
            and "hold_gripper_closed" not in request.arguments
            and type(known.get(self._named_arm)) is not bool
        ):
            missing.append("hold_gripper_closed")
        if any(type(overrides.get(name, known.get(name))) is not bool for name in other_names):
            missing.append(
                "other_gripper_closed"
                if self.grounded and len(other_names) == 1
                else "other_grippers_closed"
            )
        if missing:
            raise _GripperCommandRequired(tuple(missing))
        for name, state in observation.arms.items():
            if name == self._named_arm:
                continue
            grip = overrides.get(name, known.get(name))
            if type(grip) is not bool:
                raise ToolArgumentError(
                    f"gripper command for {name!r} is unknown; specify "
                    + (
                        "other_gripper_closed"
                        if self.grounded and len(other_names) == 1
                        else "other_grippers_closed"
                    )
                )
            self._other_targets[name] = {
                "position": list(state.end_effector_position_m),
                "quaternion_xyzw": list(state.end_effector_quaternion_xyzw),
                "gripper_closed": grip,
            }

    def _grip(self, request: ToolRequest) -> float:
        if "hold_gripper_closed" in request.arguments:
            closed = request.arguments["hold_gripper_closed"]
            if type(closed) is not bool:
                raise PrimitiveFault("hold_gripper_closed must be a boolean")
        else:
            closed = self._last_grip()
            if type(closed) is not bool:
                raise _GripperCommandRequired(("hold_gripper_closed",))
        return 1.0 if closed else -1.0

    # -- shared plumbing ------------------------------------------------------
    def _proprio(self) -> PublicRobotProprioception | PublicRobotArmState:
        observation = self.episode.observe()
        if self._named_arm is not None:
            source = observation.arms.get(self._named_arm)
            if source is None or source.end_effector_frame != "environment_origin":
                raise PrimitiveFault("selected arm lost its environment_origin pose")
            return source
        if observation.arms:
            raise PrimitiveFault(
                "primitives require a single arm; use control_arm with named targets"
            )
        source = observation.proprioception
        if source is None or source.end_effector_position_m is None:
            raise PrimitiveFault(
                "this episode does not expose end-effector position proprioception; "
                "primitives require a measured single-arm pose"
            )
        if source.end_effector_frame != "world":
            raise PrimitiveFault("primitives require world-frame end-effector proprioception")
        return source

    def _eef_quat(self) -> list[float]:
        return quaternion(self._proprio().end_effector_quaternion_xyzw).tolist()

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
        *,
        position: Sequence[float] | None = None,
        orientation: Sequence[float] | None = None,
    ) -> PublicRobotTransition | None:
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("primitive cancelled before sending an action")
        action = RobotAction(
            kind="continuous",
            arguments={"values": [float(v) for v in values]},
            provenance={"provider": "primitive", "primitive": tool_id},
        )
        if self._semantic_pose:
            if position is None or orientation is None:
                position, orientation = self._eef_pos(), self._eef_quat()
            action = RobotAction(
                kind="eef_pose",
                arguments={
                    "position": list(position),
                    "quaternion_xyzw": list(orientation),
                    "gripper_closed": values[-1] > 0,
                },
                provenance=action.provenance,
            )
            if self._named_arm is not None:
                action = RobotAction(
                    kind="eef_pose",
                    arguments={
                        "targets": {
                            **self._other_targets,
                            self._named_arm: action.to_dict()["arguments"],
                        }
                    },
                    provenance={**action.provenance, "arm": self._named_arm},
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
        translation_limit, rotation_limit = (
            (0.01, 0.05) if profile == "precision" else (0.03, 0.125)
        )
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
            command = (
                [
                    _clip((target[axis] - current[axis]) / _POS_METERS_PER_UNIT, _POS_COMMAND_CLIP)
                    for axis in range(3)
                ]
                + [_clip(float(v) / _ROT_RADIANS_PER_UNIT, _ROT_COMMAND_CLIP) for v in rotation]
                + [grip]
            )
            delta = np.asarray(target) - np.asarray(current)
            delta *= min(1.0, translation_limit / max(position_error, 1e-12))
            bounded_rotation = rotation * min(1.0, rotation_limit / max(orientation_error, 1e-12))
            next_orientation = rotate_quaternion(self._eef_quat(), bounded_rotation)
            transition = self._step(
                request.tool_id,
                command,
                position=(np.asarray(current) + delta).tolist(),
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
            catalog = _PRIMITIVE_CATALOG
            if self.grounded:
                catalog = ToolCatalog(
                    grounded_primitive_spec(spec) for spec in _PRIMITIVE_CATALOG.list_specs()
                )
            if observation is not None and observation.arms:
                catalog = ToolCatalog(
                    primitive_spec(spec, tuple(observation.arms), grounded=self.grounded)
                    for spec in catalog.list_specs()
                )
            if request.tool_id == "move_to" and self.allow_target_ref:
                catalog = ToolCatalog(
                    measured_move_spec(spec) if spec.tool_id == "move_to" else spec
                    for spec in catalog.list_specs()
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
                start = self._eef_pos()
                target = np.array(
                    [request.arguments[axis] for axis in ("x", "y", "z")], dtype=float
                )
                mode = request.arguments.get("mode", "absolute")
                orientation_arg = request.arguments.get("quaternion_xyzw")
                goal_orientation = (
                    quaternion(orientation_arg).tolist() if orientation_arg is not None else None
                )
                axes = request.arguments.get("grasp_axes")
                if axes is not None:
                    if goal_orientation is not None:
                        raise ToolArgumentError("choose grasp_axes or quaternion_xyzw")
                    goal_orientation = x5_orientation(axes["approach"], axes["jaw"])
                ref = request.arguments.get("target_ref")
                if ref is not None:
                    if (
                        mode != "absolute"
                        or ref["episode_steps_used"] != initial_status.episode_steps_used
                    ):
                        raise ToolArgumentError(
                            "target_ref requires absolute mode and the current step"
                        )
                    if not is_robot_inspection_episode(self.episode):
                        raise ToolArgumentError(
                            "target_ref requires a calibrated depth observation"
                        )
                    point = back_project_pixel(self.episode, ref["camera"], ref["pixel"])
                    if point.steps_used != initial_status.episode_steps_used:
                        raise ToolArgumentError("stale measured target")
                    target += point.world_xyz
                elif mode != "absolute":
                    if mode == "gripper_relative":
                        target = local_to_world(target, self._eef_quat())
                    target += start
                if "tool_point_local_m" in request.arguments:
                    offset = request.arguments["tool_point_local_m"]
                    start_orientation = self._eef_quat()
                    if mode != "absolute":
                        target += local_to_world(offset, start_orientation)
                    target -= local_to_world(offset, goal_orientation or start_orientation)
                grip = self._grip(request)
                requested_steps = int(request.arguments.get("max_steps", 60))
                max_steps = context.effective_max_steps(requested_steps)
                if max_steps is None:
                    raise PrimitiveFault("move_to could not resolve a step limit")
                return self._servo_position(
                    request,
                    tuple(target.tolist()),
                    orientation=goal_orientation,
                    max_steps=max_steps,
                    profile=request.arguments.get("profile", "standard"),
                    tolerance_m=float(
                        request.arguments.get(
                            "tolerance_m",
                            0.005 if request.arguments.get("profile") == "precision" else 0.01,
                        )
                    ),
                    grip=grip,
                    deadline=deadline,
                )
            if request.tool_id == ROTATE_WRIST_SPEC.tool_id:
                return self._rotate_wrist(request, context, deadline=deadline)
        except _GripperCommandRequired as exc:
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
    "grounded_primitive_spec",
    "primitive_spec",
]
