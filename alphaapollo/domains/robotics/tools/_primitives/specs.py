# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Action layouts, capability requirements, and tool schemas for manipulation primitives."""

from __future__ import annotations

from dataclasses import replace

from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION
from alphacore.environments.robotics.schemas import (
    RobotActionComponent,
    RobotActionLayout,
    RobotActionRequirements,
)

from alphaapollo.domains.robotics.tools._shared import object_schema
from alphaapollo.tool_execution.tools.base import ToolSpec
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

NAMED_ARM_REQUIREMENTS = RobotActionRequirements(
    source="robotics named-arm manipulation primitives",
    semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION}),
)

PRIMITIVE_TOOL_SOURCE = "AlphaApollo robotics manipulation primitives"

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


def build_primitive_catalog(
    *,
    grounded: bool,
    arm_names: tuple[str, ...] | None,
    allow_target_ref: bool,
    tool_id: str,
) -> ToolCatalog:
    """Build the validation catalog specialized for the current episode and grant."""
    catalog = _PRIMITIVE_CATALOG
    if grounded:
        catalog = ToolCatalog(
            grounded_primitive_spec(spec) for spec in _PRIMITIVE_CATALOG.list_specs()
        )
    if arm_names:
        catalog = ToolCatalog(
            primitive_spec(spec, arm_names, grounded=grounded) for spec in catalog.list_specs()
        )
    if tool_id == MOVE_TO_SPEC.tool_id and allow_target_ref:
        catalog = ToolCatalog(
            measured_move_spec(spec) if spec.tool_id == MOVE_TO_SPEC.tool_id else spec
            for spec in catalog.list_specs()
        )
    return catalog
