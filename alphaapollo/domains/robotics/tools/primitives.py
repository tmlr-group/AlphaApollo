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
# (back_project, grasp_plan or execute_grasp). Default grants keep the specs above.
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

# Bimanual ARX-X5 grasp frame (RoboDojo). The measured pose is link6: at reset its
# fingers point along +Y of the pose frame, the jaws close across local Y and the
# nominal pad centre sits at this offset in link6 axes.
_X5_FORWARD_QUATERNION = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
_X5_PAD_CENTRE_LOCAL_M = (0.1493, 0.0, -0.00085)
# Measured link6 reset positions in the environment-origin frame. Reach limits and
# parking refer to these, whatever a policy did with the arms before the first call.
_X5_RESET_POSITION_M = {"left": (-0.2995, -0.3523, 0.9215), "right": (0.3005, -0.3523, 0.9215)}
_PICK_HOVER_M = 0.07
_CARRY_CLEARANCE_M = 0.12
# Measured on the X5: beyond this planar distance from an arm's reset pose a
# straight-down wrist stalls, while a 45-degree forward pitch still arrives.
_TOP_DOWN_REACH_M = 0.30
# Refuse before moving when a point is clearly outside what either wrist reached.
_PICK_REACH_M = 0.36
# Planar distance below which the idle arm's gripper is in the working arm's way.
_ARM_CLEARANCE_M = 0.22
_PLACE_REACH_M = 0.56
_PITCHED_YAW_LIMIT_RAD = math.radians(40.0)
_RETRY_YAW_STALL_M = 0.01
# A descent that stops this far above the grasp point met something solid under the
# gripper (measured: T5, 11 cm above a "top" that was the other arm's base); another
# wrist yaw lands on the same thing.
_BLOCKED_DESCEND_M = 0.05
# A large place region (a basket) may be entered off-centre, toward the arm, when its
# centre is out of reach (measured: T5 a right arm 3.4 cm short of a basket centre).
# The object, taken as a disc of half its length, keeps this margin from the edge.
_INSIDE_MARGIN_M = 0.02
_SHIFT_STEP_M = 0.02
# Assumed length of an object put down without a measured pick in the same call.
_UNMEASURED_PLACED_LENGTH_M = 0.06
# How far ahead of the measured pose each pick_place servo step commands. The X5 lags
# its command (a 25-30 cm approach took about 49 steps at a 3 cm / 0.125 rad lead),
# so a longer lead moves it faster; near the goal the command is the remaining error.
_SERVO_LEAD_M = 0.06
_SERVO_LEAD_RAD = 0.25
# A closed gripper (lift, carry, lower) moves at the pre-855a7ee5 per-step pace: with
# the IK bounds doubled, T3 slips after a 5-step lift rose from 7 of 56 grasps to 5
# of 18. Empty-handed stages keep the faster lead.
_HELD_LEAD_M = 0.02
_HELD_LEAD_RAD = 0.1
# A Cartesian servo can leave an X5 arm folded against a joint limit with its gripper
# near home (measured: T5, base and wrist joints at 1.57 rad after a relay); every
# later servo from there stalls where it starts. Joint commands back to the reset
# pose (all joints zero) leave that branch, at the IK's own per-step joint bound
# (robodojo kinematics._JOINT_STEP_RAD).
_UNWIND_STEP_RAD = 0.10
_UNWIND_TOLERANCE_RAD = 0.02
# An approach that stalls this far off, having closed less than half the distance it
# started from, did not move: the arm is folded rather than out of reach.
_FOLDED_STALL_M = 0.05
_TILTED_RELEASE_LEAD_M = 0.025
# Default release: the held object's base this far above the place point, and the pad
# centre never lower than _MIN_RELEASE_M (the fingertips reach about 9 mm below it).
_RELEASE_GAP_M = 0.006
_MIN_RELEASE_M = 0.012
# After a place, raised regions within this distance of the place point are measured
# again; a landing farther than _OFF_TARGET_M from it is reported as off target.
_LANDING_RADIUS_M = 0.12
_OFF_TARGET_M = 0.025
# A pick region at least this wide on every side and this tall is a container (a basket
# measured 157-177 mm by 67-77 mm); flatter wide regions can be merged objects, still picked.
_CONTAINER_WIDTH_M = 0.12
_CONTAINER_HEIGHT_M = 0.05
# A pick region no taller than this and at least this wide that carries items is a pad
# or mat, not the target (a digit pad measured 72 mm); a narrower one is a small object
# whose parts were measured on top of it (a lying watch, 22 mm).
_FLAT_BASE_M = 0.03
_FLAT_BASE_WIDTH_M = 0.05
# A relay whose handover landing was not seen parks its first arm (within this many
# steps) and measures again before the second arm picks.
_RELAY_PARK_STEPS = 80
# A later move of a sequence whose pick point no longer has a measured top within the
# snap radius is skipped (0 steps) unless a hand is this close and may hide it.
_HAND_SHADOW_M = 0.15
# When the requested arm reaches a pick only with its wrist this far off every aligned
# grasp, the other arm takes the move if it reaches it within _ALIGNED_OK_DEG (v30a and
# f909m T5 l0: a car pinched 20-40 deg off its axis was dropped or slipped).
_ALIGNED_SWITCH_DEG = 25
_ALIGNED_OK_DEG = 10
# A predicted leg that ends farther than this from its pose counts as blocked; the
# servo itself declares a pick unreachable at 3 cm and a carry at 4 cm.
_REACH_TOLERANCE_M = 0.02
_GRASP_FAILURES = frozenset(
    {"empty_grasp", "grasp_slipped", "dropped_in_transit", "pick_unreachable", "pick_blocked"}
)
_REPEAT_RADIUS_M = 0.02
_SNAP_RADIUS_M = 0.03
# One retry follows an empty or slipped grasp inside the same call: a new model turn
# costs minutes of the episode clock, a retry about 60-130 steps. The object is looked
# for again within this radius of the failed pick, among tops of a similar size.
_RETRIED_GRASPS = frozenset({"empty_grasp", "grasp_slipped"})
_RETRY_RADIUS_M = 0.05
_RETRY_MIN_STEPS = 60
# After a slip the retry pinches lower (fraction of the object's height above its base;
# the first attempt uses about half). Measured slips were 4-5 cm tall rounded objects.
_SLIP_RETRY_PINCH = 0.3
_THIN_OBJECT_M = 0.012
_REACH_TOLERANCE_RAD = 0.2
_CLOSE_MIN_STEPS = 10
_CLOSE_CHUNK_STEPS = 5
_CLOSE_MAX_STEPS = 40
_EMPTY_GRIP_OPENING = 0.05
# Measured pad gaps: closed on nothing the X5 pads meet (about 0.8 mm), and an
# object squeezed out while lifting lets them close by more than a few mm.
_EMPTY_PAD_GAP_MM = 3.0
_SLIP_PAD_GAP_MM = 4.0
# Objects no longer than this fit between the open jaws lengthwise, so either grasp
# direction is possible (across the width is preferred; see pick_place).
_LENGTHWISE_GRASP_M = 0.06

_POINT = object_schema(
    {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
    required=("x", "y", "z"),
)

_REGION_REF = {
    "type": "object",
    "properties": {
        "id": {"type": "integer", "minimum": 0},
        "episode_steps_used": {"type": "integer", "minimum": 0},
        "on_top": {"type": "integer", "minimum": 0},
        "camera": {"type": "string"},
    },
    "required": ["id", "episode_steps_used"],
    "additionalProperties": False,
}

_MAX_FURTHER_MOVES = 4
_MOVE_PROPERTIES: dict[str, Any] = {
    "arm": {
        "type": "string",
        "enum": ["left", "right"],
        "description": (
            "Arm to use. Default: the arm whose gripper is nearest to the pick point. "
            "Required when pick is omitted."
        ),
    },
    "pick": {
        **_POINT,
        "description": (
            "Top centre of the object to grasp (centre_xyz of its region), as an object "
            "{x, y, z} in metres, not a list."
        ),
    },
    "pick_region": {
        **_REGION_REF,
        "description": (
            "Region to grasp, from locate_objects at the current step, instead of pick "
            "and the object size fields. on_top selects an item resting on the region."
        ),
    },
    "place_region": {
        **_REGION_REF,
        "description": (
            "Region to release above (its measured top), instead of place. on_top "
            "selects an item resting on the region, for placing onto it."
        ),
    },
    "object_height_m": {
        "type": "number",
        "minimum": 0,
        "maximum": 0.3,
        "description": (
            "Height of the object above the table (size_m[2]). Sets how far below "
            "its top the fingertips close. Default 0.02."
        ),
    },
    "long_axis_yaw_deg": {
        "type": "number",
        "minimum": -180,
        "maximum": 180,
        "description": (
            "Yaw of the object's long axis (long_axis_yaw_deg of its region), used to "
            "align the jaws. Pass it whenever the region reports one."
        ),
    },
    "object_length_m": {
        "type": "number",
        "minimum": 0,
        "maximum": 1.0,
        "description": (
            "Length of the object along that axis (size_m[0]). Short objects are "
            "pinched lengthwise, longer ones across their width."
        ),
    },
    "place": {
        **_POINT,
        "description": (
            "Point to release above, as an object {x, y, z} in metres, not a list. A "
            "region's centre_xyz can be passed as measured: "
            "for a container that is its rim, so the object drops in."
        ),
    },
    "turn_deg": {
        "type": "number",
        "minimum": -180,
        "maximum": 180,
        "description": (
            "Turn the held object about the vertical by this many degrees "
            "(counter-clockwise seen from above) between pick and place; pass 0 to keep "
            "its orientation. Omit it when the orientation does not matter (into a "
            "container, for example): a small object is then pinched across its width, "
            "the grip that slips least, and may turn at a far place. A place beyond "
            "about 30 cm of the arm's reset pose uses a tilted wrist that stays within 40 "
            "degrees of straight ahead, so there the object can turn even with 0; with "
            "turn_deg given, a small object is grasped the way round that lets the turn "
            "fit. The result reports object_turned_deg, and turn_limited when it differs "
            "from a requested turn."
        ),
    },
    "release_height_m": {
        "type": "number",
        "minimum": 0.0,
        "maximum": 0.2,
        "description": (
            "Height of the gripper pad centre above the place point at release. "
            "Default: when this call also picks, low enough that the object's base "
            "is about 6 mm above the point (at least 0.012); otherwise 0.02. A "
            "higher release lets a light object bounce or slide away from a flat target."
        ),
    },
}

PICK_PLACE_SPEC = ToolSpec(
    tool_id="pick_place",
    description=(
        "Scripted top-down grasp and/or release with one ARX-X5 arm, for objects small enough "
        "to fit between the jaws. Use when you know from measurement where an object is and "
        "where it must go. Coordinates are world metres as returned by locate_objects or "
        "back_project. With pick: opens the gripper, hovers above the point, descends, "
        "closes, lifts and reads the jaw opening. With place: carries the held object above "
        "the point, lowers to release_height_m above it, opens and lifts. Give both to move "
        "one object in a single call; give only pick to end holding the object, only place "
        "(with arm) to put down what that arm already holds, or only arm with park=true to "
        "move that arm back to its initial reset pose with the gripper open (also clears the "
        "camera view). Returns every stage with "
        "its simulator steps and stop reason, the jaw opening after closing, lifting and "
        "carrying (the measured gap between the pads in mm when available, unit pad_gap_mm; "
        "about 1 mm means the jaws met on nothing), and an outcome: placed, holding, parked, "
        "empty_grasp (jaws closed on nothing), "
        "grasp_slipped (the object was squeezed out while lifting), dropped_in_transit (the "
        "jaws emptied during the carry; in these three cases the place is skipped and the "
        "object has probably moved), pick_unreachable or place_unreachable (the point is outside "
        "this arm's reach, reported before moving when that is already known, otherwise after "
        "the arm stalls; a held object stays held), pick_blocked (the descent stopped more "
        "than 5 cm above the grasp point on something solid, so the measured top is probably "
        "not the object, e.g. an arm or merged regions: measure again before another try). "
        "A pick and place costs about 100-190 simulator steps "
        "(plan with 130 per call, and two calls for an object that has to be "
        "relayed between the arms); a failed attempt still costs 30-100. Moves that do not "
        "depend on each other's result can go in one call with then: each costs the same steps "
        "but the call saves a turn per move, and moves lists every move's outcome. "
        "Instead of copying numbers, pass pick_region (and place_region) as {id, "
        "episode_steps_used} from a locate_objects result of the current step: the tool "
        "measures that region again and takes its top, height, size and long axis itself "
        "(reported as measured_targets). Ids are renumbered on every measurement: after any "
        "motion, or for an id from an older map, the outcome is stale_region_ref (no steps) "
        "and a new locate_objects is needed. A container region (a box or bin wider than "
        "the gripper opens) is refused as not_graspable; name an item resting on it with on_top. "
        "After a pick and place, "
        "the place area is measured again at no step cost and reported as landed: the "
        "nearest raised top within 12 cm (top_xyz), offset_from_place_m, off_target (more "
        "than 2.5 cm away) and a region_ref valid as pick_region right now; seen false when "
        "nothing raised was found there. A released object can slide, so check landed "
        "before moving on. A place_region larger than the object (a bin, a tray) "
        "whose centre is out of this arm's reach is entered off-centre instead: points "
        "toward the arm that keep the object inside the region are tried first, reported "
        "as place_shift, so a relay is needed only when none of them is reachable. "
        "A call that moved the robot also returns the fixed_camera map measured after "
        "its last motion, as locate_objects returns it (camera, table_z_m, regions, with "
        "the numbered view and close-ups): its ids are valid as pick_region / "
        "place_region in the next call, so no separate locate_objects is needed. "
        "After an empty or slipped grasp the tool retries once by itself on the object "
        "measured again within 5 cm of the failed pick (pinching lower after a slip), when "
        "at least 60 of the call's steps remain; retry reports the first outcome and the "
        "steps include both attempts. A pick given as a point is "
        "measured again too: it snaps to the nearest measured top within 3 cm "
        "(measured_targets.pick.snapped_from_m) and uses that top's height, size and axis. "
        "Nearer points are taken with a vertical wrist and farther ones, including things "
        "lying inside an open container, with the wrist tilted forward. Before moving, the "
        "whole route is checked against the arm's kinematics for each candidate wrist yaw "
        "(reach_check), at no step cost. If the named arm's route is blocked the other arm "
        "makes the move (arm_switch). If one arm reaches only the pick and the other only "
        "the place, the call relays the object by itself: the first arm puts it down at a "
        "handover point both arms reach, the other picks it up there (measured again) and "
        "places it (relay, with the first leg's outcome; a relay may use up to twice "
        "max_steps). So ask for the direct move with either arm. Only when neither arm nor a "
        "relay can make it does the call end with pick_unreachable or place_unreachable, "
        "still at no step cost, with handover_point_xy (a spot both arms reach) and the "
        "other arm's name. Contact and collisions are not part of this check. "
        "An idle arm raised over the working point is sent back to its "
        "reset pose first (stage clear_other_arm). There is no other collision avoidance, the "
        "jaw reading is evidence "
        "of an object between the fingers and not proof of a stable grasp, and task success "
        "is decided only by the environment."
    ),
    parameters=object_schema(
        {
            **_MOVE_PROPERTIES,
            "then": {
                "type": "array",
                "maxItems": _MAX_FURTHER_MOVES,
                "items": object_schema(
                    {
                        **_MOVE_PROPERTIES,
                        "reason": {"type": "string", "description": "Optional note; not used."},
                    }
                ),
                "description": (
                    "Further moves run in this same call, in order, after the first one "
                    "succeeds; each takes the fields of a single pick and place. Region "
                    "references in them name regions of the same locate_objects result as "
                    "this call; each later pick is measured again (snapped within 3 cm) "
                    "before it starts. The sequence stops at the first move that does not end "
                    "placed."
                ),
            },
            "park": {
                "type": "boolean",
                "description": (
                    "Return the arm to its reset pose afterwards so that it does not hide the "
                    "table from the fixed camera. Default false: the arm stays raised above "
                    "the last point. Parking and the next approach cost about 60-90 extra "
                    "steps, so park only when you need a clear view."
                ),
            },
            "max_steps": {"type": "integer", "minimum": 20, "maximum": 400},
            "reason": {"type": "string", "description": "Optional note; not used."},
        }
    ),
    source=PRIMITIVE_TOOL_SOURCE,
)

_PICK_PLACE_CATALOG = ToolCatalog((PICK_PLACE_SPEC,))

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


def _inside_shifts(
    place: Mapping[str, float], footprint: Sequence[float], base: Sequence[float], half: float
) -> list[dict[str, float]]:
    """Place points moved from the region centre toward the arm base, every 2 cm up to
    the farthest that keeps an object of this half length inside the footprint
    [length, width, long_axis_yaw_rad]."""
    length, width, yaw = (float(v) for v in footprint)
    dx, dy = base[0] - place["x"], base[1] - place["y"]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return []
    ux, uy = dx / norm, dy / norm
    along = abs(ux * math.cos(yaw) + uy * math.sin(yaw))
    across = abs(-ux * math.sin(yaw) + uy * math.cos(yaw))
    room = [
        (0.5 * extent - half - _INSIDE_MARGIN_M) / component
        for extent, component in ((length, along), (width, across))
        if component > 1e-6
    ]
    farthest = min(room) if room else 0.0
    shifts = [_SHIFT_STEP_M * k for k in range(1, int(farthest / _SHIFT_STEP_M + 1e-9) + 1)]
    if farthest >= 0.5 * _SHIFT_STEP_M and (not shifts or farthest - shifts[-1] > 0.005):
        shifts.append(farthest)
    return [
        {"x": place["x"] + ux * k, "y": place["y"] + uy * k, "z": place["z"], "shift_m": k}
        for k in shifts
    ]


def _expired(deadline: float | None) -> bool:
    return deadline is not None and _monotonic() >= deadline


@dataclass
class PrimitiveTools:
    episode: RobotEpisode
    allow_target_ref: bool = False
    # Granted surface measurement (locate_objects): pick points are re-measured.
    allow_surface_snap: bool = False
    # Camera -> (step, ids) of the last surface map shown to the planner (locate_objects,
    # or the one region of a landed report). Ids are renumbered per map.
    published_maps: dict[str, tuple[int, frozenset]] | None = None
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
    # Failed pick_place grasps of this episode: (pick xyz, outcome), for the repeat note.
    _failed_picks: list[tuple[tuple[float, float, float], str]] = field(
        default_factory=list, init=False, repr=False
    )
    # (episode step, surface map) of the last fixed_camera measurement this tool made.
    _map_cache: tuple[int, dict[str, Any]] | None = field(default=None, init=False, repr=False)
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

    # -- composite skill -------------------------------------------------------
    def _servo_stage(
        self,
        tool_id: str,
        tip_target: Sequence[float],
        orientation: Sequence[float],
        *,
        grip: float,
        budget: int,
        tolerance_m: float = 0.008,
        tolerance_rad: float = 0.06,
        deadline: float | None = None,
        lead_m: float | None = None,
        lead_rad: float | None = None,
    ) -> dict[str, Any]:
        """Servo the pad centre to a point with a goal orientation; never raise on stall."""

        lead_m = _SERVO_LEAD_M if lead_m is None else lead_m
        lead_rad = _SERVO_LEAD_RAD if lead_rad is None else lead_rad

        target = np.asarray(tip_target, dtype=float) - local_to_world(
            _X5_PAD_CENTRE_LOCAL_M, orientation
        )
        used = 0
        stop_reason = "step_limit"
        best_error = math.inf
        last_progress = 0
        while used < budget:
            current = np.asarray(self._eef_pos())
            rotation = rotation_error(orientation, self._eef_quat())
            position_error = float(np.linalg.norm(target - current))
            orientation_error = float(np.linalg.norm(rotation))
            if position_error <= tolerance_m and orientation_error <= tolerance_rad:
                stop_reason = "target_reached"
                break
            if _expired(deadline):
                stop_reason = "timeout"
                break
            # Position and orientation are summed so that a wrist that is still turning
            # counts as progress while the position has not started to move yet.
            normalized = position_error / tolerance_m + orientation_error / tolerance_rad
            if math.isinf(best_error) or normalized < best_error - max(0.25, 0.02 * best_error):
                best_error, last_progress = normalized, used
            elif used - last_progress >= 12:
                stop_reason = "stalled"
                break
            delta = (target - current) * min(1.0, lead_m / max(position_error, 1e-12))
            bounded = rotation * min(1.0, lead_rad / max(orientation_error, 1e-12))
            transition = self._step(
                tool_id,
                [0.0] * 6 + [grip],
                position=(current + delta).tolist(),
                orientation=rotate_quaternion(self._eef_quat(), bounded),
            )
            used += transition.simulator_steps_executed
            if transition.done:
                stop_reason = "episode_terminal"
                break
        current = np.asarray(self._eef_pos())
        return {
            "steps": used,
            "stop_reason": stop_reason,
            "error_m": round(float(np.linalg.norm(target - current)), 4),
        }

    def _unwind_stage(
        self,
        tool_id: str,
        arm: str,
        grips_closed: Mapping[str, bool],
        *,
        budget: int,
        deadline: float | None = None,
    ) -> dict[str, Any] | None:
        """Drive one arm's joints back to the reset pose; None without joint actions."""

        capabilities = read_robot_action_capabilities(self.episode)
        layout = None if capabilities is None else capabilities.native_layout
        if (
            layout is None
            or layout.action_kind != "joint_position"
            or tuple(layout.robot_ids) != ("left", "right")
            or layout.dimensions != 14
        ):
            return None
        # The other arm keeps the joints it has now, as select() keeps its pose.
        held = {
            name: [float(q) for q in state.joint_positions_rad]
            for name, state in self.episode.observe().arms.items()
        }
        used = 0
        stop_reason = "step_limit"
        best_error = math.inf
        last_progress = 0
        while used < budget:
            joints = np.asarray(self.episode.observe().arms[arm].joint_positions_rad, dtype=float)
            error = float(np.max(np.abs(joints)))
            if error <= _UNWIND_TOLERANCE_RAD:
                stop_reason = "target_reached"
                break
            if _expired(deadline):
                stop_reason = "timeout"
                break
            if error < best_error - 0.01:
                best_error, last_progress = error, used
            elif used - last_progress >= 12:
                stop_reason = "stalled"
                break
            # A straight line in joint space: every joint arrives together. Clipping each
            # joint on its own (FK of T1 relay poses) finished the elbow first with the
            # shoulder still forward, lowering the pad to 4-6 cm over the table.
            held[arm] = (joints * (1.0 - min(1.0, _UNWIND_STEP_RAD / error))).tolist()
            action = RobotAction(
                kind="joint_position",
                arguments={
                    "values": [
                        value
                        for name in ("left", "right")
                        for value in (*held[name], 0.0 if grips_closed[name] else 1.0)
                    ]
                },
                provenance={"provider": "primitive", "primitive": tool_id, "arm": arm},
            )
            # As in _step: an exception leaves the action possibly dispatched.
            self._action_in_flight = True
            transition = self.episode.execute(action)
            self._action_in_flight = False
            used += transition.simulator_steps_executed
            if transition.done:
                stop_reason = "episode_terminal"
                break
        joints = self.episode.observe().arms[arm].joint_positions_rad
        return {
            "steps": used,
            "stop_reason": stop_reason,
            "error_rad": round(float(np.max(np.abs(joints))), 3),
        }

    def _hold_stage(self, tool_id: str, *, grip: float, steps: int) -> dict[str, Any]:
        position, orientation = self._eef_pos(), self._eef_quat()
        used = 0
        stop_reason = "command_completed"
        while used < steps:
            transition = self._step(
                tool_id, [0.0] * 6 + [grip], position=position, orientation=orientation
            )
            used += transition.simulator_steps_executed
            if transition.done:
                stop_reason = "episode_terminal"
                break
        return {"steps": used, "stop_reason": stop_reason}

    def _resolve_regions(
        self, request: ToolRequest, args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]] | ToolResponse:
        """Replace pick_region / place_region with their measured points and sizes.

        A region reference is resolved by measuring the same observation again,
        so the pick height, size and axis come from depth rather than from
        numbers copied by the planner. Any motion since makes the reference stale.
        """
        measured_targets: dict[str, Any] = {}
        refs = {role: args.pop(f"{role}_region", None) for role in ("pick", "place")}
        if any(refs.values()):
            step = self.episode.status().episode_steps_used
            surfaces = None
            for role, ref in refs.items():
                if not ref:
                    continue
                item = None
                camera = str(ref.get("camera", "fixed_camera"))
                shown = None if self.published_maps is None else self.published_maps.get(camera)
                if ref.get("episode_steps_used") == step and (
                    self.published_maps is None
                    or (shown is not None and shown[0] == step and ref.get("id") in shown[1])
                ):
                    if surfaces is None:
                        surfaces = self.episode.surface_objects(camera=camera)
                    item = next((r for r in surfaces["regions"] if r["id"] == ref.get("id")), None)
                    if item is not None and ref.get("on_top") is not None:
                        resting = item.get("on_top") or []
                        index = ref["on_top"]
                        item = (
                            resting[index]
                            if isinstance(index, int) and 0 <= index < len(resting)
                            else None
                        )
                if item is None:
                    if shown is None:
                        note = f"no {camera} surface map has been shown this episode"
                    else:
                        note = f"the latest {camera} surface map shown is from step {shown[0]}"
                    return ToolResponse(
                        call_id=request.call_id,
                        tool_id=request.tool_id,
                        stdout=json.dumps(
                            {
                                "primitive": request.tool_id,
                                "arm": args.get("arm"),
                                "outcome": "stale_region_ref",
                                "note": (
                                    f"{role}_region {ref.get('id')} does not name a region of "
                                    f"a map measured at step {step}: {note}. Ids are renumbered "
                                    "on every measurement; call locate_objects and use its ids"
                                ),
                                "stages": [],
                                "simulator_steps_executed": 0,
                                "episode_steps_used": step,
                                "stop_reason": "not_started",
                            },
                            sort_keys=True,
                        ),
                    )
                from alphaapollo.domains.robotics.tools.inspection import _robot_part

                refusal = None
                if role == "pick" and ref.get("on_top") is None:
                    resting = item.get("on_top") or []
                    tall = float(item.get("height_m", 0.0))
                    narrow = min(float(item["length_m"]), float(item["width_m"]))
                    flat_base = resting and tall <= _FLAT_BASE_M and narrow >= _FLAT_BASE_WIDTH_M
                    if _robot_part(item):
                        refusal = (
                            f"pick_region {ref.get('id')} is a fixed part of the robot "
                            "(an arm base or the front panel), not an object; it is not picked up"
                        )
                    elif flat_base and len(resting) == 1:
                        # A pad or mat carrying one item is not itself the thing to grasp:
                        # the item resting on it is picked, as on_top 0 would.
                        ref = {**ref, "on_top": 0}
                        item = resting[0]
                    elif flat_base:
                        refusal = (
                            f"pick_region {ref.get('id')} is a flat base carrying {len(resting)} "
                            "items; name the one to pick with on_top (its index)"
                        )
                    elif narrow > _CONTAINER_WIDTH_M and tall > _CONTAINER_HEIGHT_M:
                        # A basket or box: wider than the jaws open (about 89 mm) on every side.
                        refusal = (
                            f"pick_region {ref.get('id')} is {narrow * 1000:.0f} mm across at its "
                            f"narrowest and {tall * 1000:.0f} mm tall, a container wider than the "
                            "gripper opens; it is not picked up"
                            + (
                                f". To pick one of the {len(resting)} item(s) resting on it, add "
                                "on_top (its index) to pick_region"
                                if resting
                                else ""
                            )
                        )
                if refusal is not None:
                    return ToolResponse(
                        call_id=request.call_id,
                        tool_id=request.tool_id,
                        stdout=json.dumps(
                            {
                                "primitive": request.tool_id,
                                "arm": args.get("arm"),
                                "outcome": "not_graspable",
                                "note": refusal,
                                "stages": [],
                                "simulator_steps_executed": 0,
                                "episode_steps_used": step,
                                "stop_reason": "not_started",
                            },
                            sort_keys=True,
                        ),
                    )
                x, y, z = (float(v) for v in item["centre_xyz"])
                args[role] = {"x": x, "y": y, "z": z}
                summary = {
                    "region": ref.get("id"),
                    **({"on_top": ref["on_top"]} if ref.get("on_top") is not None else {}),
                    "top_xyz": [round(x, 3), round(y, 3), round(z, 3)],
                }
                if role == "pick":
                    height = float(item.get("height_above_support_m", item.get("height_m", 0.02)))
                    args["object_height_m"] = height
                    args["object_length_m"] = float(item["length_m"])
                    summary["size_m"] = [
                        round(float(item["length_m"]), 3),
                        round(float(item["width_m"]), 3),
                        round(height, 3),
                    ]
                    if item["length_m"] >= 1.2 * max(item["width_m"], 1e-6):
                        args["long_axis_yaw_deg"] = math.degrees(float(item["long_axis_yaw_rad"]))
                        summary["long_axis_yaw_deg"] = round(args["long_axis_yaw_deg"])
                    else:
                        args.pop("long_axis_yaw_deg", None)
                elif ref.get("on_top") is None:
                    # The measured footprint lets an out-of-reach centre be entered off-centre.
                    args["_place_footprint"] = [
                        float(item["length_m"]),
                        float(item["width_m"]),
                        float(item.get("long_axis_yaw_rad", 0.0)),
                    ]
                measured_targets[role] = summary
        return args, measured_targets

    def _pick_place_sequence(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        observation: PublicRobotObservation,
        *,
        deadline: float | None,
    ) -> ToolResponse:
        """Run the first move, then each further one while the previous ended placed.

        Every region reference names the map shown with this call, so all of them are
        resolved to measured points before the first move renumbers the regions; a later
        pick point is snapped to a fresh measurement when its move starts.
        """
        first = {key: value for key, value in request.arguments.items() if key != "then"}
        moves = []
        for move in [first, *request.arguments.get("then", ())]:
            resolved = self._resolve_regions(request, dict(move))
            if isinstance(resolved, ToolResponse):
                return resolved
            moves.append(resolved[0])
        limit = context.effective_max_steps(int(first.get("max_steps", 260)) * len(moves))
        summaries: list[dict[str, Any]] = []
        used = 0
        last: dict[str, Any] = {}
        taken: list[Mapping[str, Any]] = []  # earlier moves that carried their object away
        for index, move in enumerate(moves):
            if index:
                if self.episode.status().done or (limit is not None and limit - used < 20):
                    break
                observation = self.episode.observe()
                self._named_arm, self._other_targets = None, {}
                gone = self._pick_gone(move, observation, taken)
                if gone is not None:
                    summaries.append(
                        {
                            "move": index,
                            "outcome": "pick_gone",
                            "simulator_steps_executed": 0,
                            "note": gone,
                        }
                    )
                    continue
            if limit is not None:
                move["max_steps"] = min(int(move.get("max_steps", 260)), limit - used)
            response = self._pick_place_reaching(
                ToolRequest(call_id=request.call_id, tool_id=request.tool_id, arguments=move),
                context,
                observation,
                deadline=deadline,
            )
            last = json.loads(response.stdout)
            used += int(last.get("simulator_steps_executed", 0))
            summaries.append(
                {
                    "move": index,
                    "outcome": last.get("outcome"),
                    "simulator_steps_executed": last.get("simulator_steps_executed", 0),
                    **{
                        key: last[key]
                        for key in (
                            "landed",
                            "measured_targets",
                            "place_shift",
                            "turn_limited",
                            "retry",
                            "arm_switch",
                            "relay",
                        )
                        if key in last
                    },
                    **(
                        {"object_turned_deg": last["gripper_opening"]["object_turned_deg"]}
                        if "object_turned_deg" in (last.get("gripper_opening") or {})
                        else {}
                    ),
                }
            )
            if last.get("outcome") != "placed":
                break
            taken.append(move)
        payload = {
            **last,
            "moves": summaries,
            "simulator_steps_executed": used,
            "episode_steps_used": self.episode.status().episode_steps_used,
        }
        if len(summaries) < len(moves):
            payload["not_attempted"] = list(range(len(summaries), len(moves)))
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(payload, sort_keys=True),
        )

    def _pick_place_reaching(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        observation: PublicRobotObservation,
        *,
        deadline: float | None,
    ) -> ToolResponse:
        """One move by whichever arm can make it, or by a relay between the arms.

        Unreachable routes are refused before any motion, so trying the other arm
        costs no steps. When one arm reaches only the pick and the other only the
        place, the first puts the object down at the handover point and the second
        picks it up there (measured again) and places it.
        """

        resolved = self._resolve_regions(request, dict(request.arguments))
        if isinstance(resolved, ToolResponse):
            return resolved
        args, measured = resolved

        def attempt(arguments: dict[str, Any]) -> dict[str, Any]:
            result = json.loads(
                self._pick_place_retrying(
                    ToolRequest(
                        call_id=request.call_id, tool_id=request.tool_id, arguments=arguments
                    ),
                    context,
                    self.episode.observe(),
                    deadline=deadline,
                ).stdout
            )
            for role, summary in measured.items():
                targets = result.setdefault("measured_targets", {})
                targets[role] = {**summary, **targets.get(role, {})}
            return result

        def refused(result: dict[str, Any]) -> bool:
            return (
                result.get("outcome") in {"pick_unreachable", "place_unreachable"}
                and int(result.get("simulator_steps_executed", 0)) == 0
            )

        def reply(result: dict[str, Any]) -> ToolResponse:
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(result, sort_keys=True),
            )

        first = attempt(args)
        if first.get("outcome") == "off_axis_grasp":
            # The requested arm reaches the pick only with its wrist well off every aligned
            # grasp; such pinches slip or drop more often. The other arm takes the move if it
            # reaches it aligned (a zero-step probe), otherwise the requested arm goes ahead.
            requested, first_offset = first["arm"], first.get("grasp_offset_deg")
            other = "right" if requested == "left" else "left"
            alternative = attempt({**args, "arm": other, "_route_only": True})
            if (
                alternative.get("outcome") == "route_clear"
                and int(alternative.get("grasp_offset_deg", 0)) <= _ALIGNED_OK_DEG
            ):
                first = attempt({**args, "arm": other, "_accept_off_axis": True})
                first.setdefault(
                    "arm_switch",
                    {
                        "requested_arm": requested,
                        "reason": "aligned_grasp",
                        "requested_offset_deg": first_offset,
                        "offset_deg": int(alternative.get("grasp_offset_deg", 0)),
                    },
                )
            else:
                first = attempt({**args, "_accept_off_axis": True})
        if not refused(first) or args.get("pick") is None or args.get("place") is None:
            return reply(first)
        arm = first["arm"]
        other = first.get("other_arm") or ("right" if arm == "left" else "left")
        # The only arm that reaches the pick takes it even off axis.
        second = attempt({**args, "arm": other, "_accept_off_axis": True})
        if not refused(second):
            second["arm_switch"] = {"requested_arm": arm, "requested_outcome": first["outcome"]}
            return reply(second)
        outcomes = {arm: first["outcome"], other: second["outcome"]}
        pickers = [name for name, outcome in outcomes.items() if outcome == "place_unreachable"]
        placers = [name for name, outcome in outcomes.items() if outcome == "pick_unreachable"]
        if len(pickers) == 1 and len(placers) == 1:
            pairs = [(pickers[0], placers[0])]
        else:
            # Both arms refused the same leg (a refusal names the first blocked waypoint,
            # so an arm that reaches the pick but not the lift above it says place): the
            # route probes below decide which arm can take which leg.
            pairs = [(arm, other), (other, arm)]
        # The handover point rests on the table next to the place region's support.
        surfaces = self._fresh_map()
        height = float(args.get("object_height_m", 0.02))
        table_z = (
            float(surfaces["support_plane_z_m"])
            if surfaces is not None and "support_plane_z_m" in surfaces
            else float(args["pick"]["z"]) - height
        )
        x, y = first.get("handover_point_xy") or second["handover_point_xy"]
        handover = {"x": float(x), "y": float(y), "z": table_z}
        budget = int(args.get("max_steps", 260))
        place_keys = {"place", "_place_footprint", "turn_deg", "release_height_m", "park"}
        pick_keys = {
            "pick",
            "object_height_m",
            "object_length_m",
            "long_axis_yaw_deg",
            "_pinch_fraction",
        }
        blocked_leg = None
        for picker, placer in pairs:
            first_leg = {key: value for key, value in args.items() if key not in place_keys} | {
                "arm": picker,
                "place": handover,
                "_accept_off_axis": True,
            }
            second_leg = {key: value for key, value in args.items() if key not in pick_keys} | {
                "arm": placer,
                "pick": {**handover, "z": table_z + height},
                "_accept_off_axis": True,
            }
            # Both legs' routes are checked before either moves: an object left at the
            # handover point by a relay that cannot finish would be worse than a refusal.
            probes = [
                attempt({**leg_args, "_route_only": True}) for leg_args in (first_leg, second_leg)
            ]
            blocked_leg = next(
                (
                    name
                    for name, probe in zip(("first", "second"), probes, strict=True)
                    if probe.get("outcome") != "route_clear"
                ),
                None,
            )
            if blocked_leg is None:
                break
        if blocked_leg is not None:
            first["arm_switch"] = {"tried": other, "outcome": second["outcome"]}
            first["relay"] = {"possible": False, "blocked_leg": blocked_leg}
            return reply(first)
        leg = attempt(first_leg)
        relay = {
            "pick_arm": picker,
            "place_arm": placer,
            "handover_xyz": [round(handover[axis], 3) for axis in "xyz"],
            "first_leg": {
                key: leg[key]
                for key in ("outcome", "simulator_steps_executed", "landed", "retry")
                if key in leg
            },
        }
        if leg.get("outcome") != "placed" or self.episode.status().done:
            leg["relay"] = relay
            return reply(leg)
        landed = leg.get("landed") or {}
        parked_steps = 0
        if not landed.get("seen"):
            # The first arm, still raised beside the handover point, can hide the object
            # from the fixed camera (and a round one may have rolled): send it home and
            # look again, so the second arm picks where the object is.
            home = attempt({"arm": picker, "park": True, "max_steps": _RELAY_PARK_STEPS})
            parked_steps = int(home.get("simulator_steps_executed", 0))
            landed = self._landing(handover, height)
            relay["looked_again"] = {"park_steps": parked_steps, "landed": landed}
            if self.episode.status().done:
                leg["relay"] = relay
                leg["simulator_steps_executed"] = (
                    int(leg.get("simulator_steps_executed", 0)) + parked_steps
                )
                return reply(leg)
        top = (
            landed["top_xyz"]
            if landed.get("seen") and landed.get("top_xyz")
            else [handover["x"], handover["y"], table_z + height]
        )
        remaining = context.effective_max_steps(budget)
        final = attempt(
            second_leg
            | {
                "pick": {"x": float(top[0]), "y": float(top[1]), "z": float(top[2])},
                **({"max_steps": remaining} if remaining is not None else {}),
            }
        )
        final["relay"] = relay
        final["simulator_steps_executed"] = (
            int(leg.get("simulator_steps_executed", 0))
            + parked_steps
            + int(final.get("simulator_steps_executed", 0))
        )
        return reply(final)

    def _pick_place_retrying(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        observation: PublicRobotObservation,
        *,
        deadline: float | None,
    ) -> ToolResponse:
        """One pick and place; after an empty or slipped grasp, one bounded retry on the
        object measured again near the failed pick (pinching lower after a slip)."""

        # Region references name the map shown before this call; the first attempt's
        # motion renumbers regions, so both attempts use the points resolved now.
        resolved = self._resolve_regions(request, dict(request.arguments))
        if isinstance(resolved, ToolResponse):
            return resolved
        args, measured = resolved
        response = self._pick_place(
            ToolRequest(call_id=request.call_id, tool_id=request.tool_id, arguments=args),
            context,
            observation,
            deadline=deadline,
        )
        first = json.loads(response.stdout)
        for role, summary in measured.items():
            targets = first.setdefault("measured_targets", {})
            targets[role] = {**targets.get(role, {}), **summary}
        if first.get("outcome") not in _RETRIED_GRASPS or self.episode.status().done:
            return ToolResponse(
                call_id=response.call_id,
                tool_id=response.tool_id,
                stdout=json.dumps(first, sort_keys=True),
                exit_code=response.exit_code,
            )
        failed = (first.get("measured_targets") or {}).get("pick", {}).get("top_xyz")
        if failed is None and isinstance(args.get("pick"), Mapping):
            given = args["pick"]
            failed = [given["x"], given["y"], given["z"]]
        surfaces = self._fresh_map()
        limit = int(args.get("max_steps", 260)) - int(first.get("simulator_steps_executed", 0))
        target = None
        if failed is not None and surfaces is not None and limit >= _RETRY_MIN_STEPS:
            size = (first.get("measured_targets") or {}).get("pick", {}).get("size_m")
            if size is None and "object_height_m" in args and "object_length_m" in args:
                # A move resolved earlier (a chained move) carries its measured size, so a
                # tall thin finger left hanging over the pick point is not taken for the object.
                size = [float(args["object_length_m"]), 0.0, float(args["object_height_m"])]
            for region in surfaces.get("regions", ()):
                for item in region.get("on_top") or [region]:
                    distance = math.hypot(
                        item["centre_xyz"][0] - failed[0], item["centre_xyz"][1] - failed[1]
                    )
                    # A slipped object may have tipped onto an end: up to its length tall.
                    tallest = (
                        max(size[0], size[2])
                        if size is not None and first["outcome"] == "grasp_slipped"
                        else None
                    )
                    similar = size is None or (
                        float(item["length_m"]) <= 2.0 * max(size[0], 0.01)
                        and float(item.get("height_above_support_m", item.get("height_m", 0.0)))
                        <= (size[2] if tallest is None else tallest) + 0.02
                    )
                    # An empty grasp at a point measured again in the same place would fail again.
                    moved = first["outcome"] != "empty_grasp" or distance > 0.01
                    if (
                        distance <= _RETRY_RADIUS_M
                        and similar
                        and moved
                        and (target is None or distance < target[1])
                    ):
                        target = (item, distance)
        if target is None:
            first["retry"] = {
                "attempted": False,
                "note": "no similar top measured within 5 cm of the failed pick "
                "(or none moved after an empty grasp)",
            }
            return ToolResponse(
                call_id=response.call_id,
                tool_id=response.tool_id,
                stdout=json.dumps(first, sort_keys=True),
            )
        item, _ = target
        x, y, z = (float(v) for v in item["centre_xyz"])
        arguments = {
            key: value
            for key, value in args.items()
            if key
            not in {
                "pick_region",
                "pick",
                "object_height_m",
                "object_length_m",
                "long_axis_yaw_deg",
                "then",
            }
        }
        arguments.update(
            _accept_off_axis=True,
            pick={"x": x, "y": y, "z": z},
            object_height_m=float(item.get("height_above_support_m", item.get("height_m", 0.02))),
            object_length_m=float(item["length_m"]),
            max_steps=limit,
        )
        if float(item["length_m"]) >= 1.2 * max(float(item["width_m"]), 1e-6):
            arguments["long_axis_yaw_deg"] = math.degrees(float(item["long_axis_yaw_rad"]))
        if first["outcome"] == "grasp_slipped":
            arguments["_pinch_fraction"] = _SLIP_RETRY_PINCH
        second = json.loads(
            self._pick_place(
                ToolRequest(call_id=request.call_id, tool_id=request.tool_id, arguments=arguments),
                context,
                self.episode.observe(),
                deadline=deadline,
            ).stdout
        )
        second["retry"] = {
            "attempted": True,
            "first_outcome": first["outcome"],
            "first_steps": first.get("simulator_steps_executed", 0),
            "lower_pinch": first["outcome"] == "grasp_slipped",
        }
        second["simulator_steps_executed"] = int(first.get("simulator_steps_executed", 0)) + int(
            second.get("simulator_steps_executed", 0)
        )
        if first.get("measured_targets"):
            second["measured_targets"] = {
                **first["measured_targets"],
                **second.get("measured_targets", {}),
            }
        return ToolResponse(
            call_id=response.call_id,
            tool_id=response.tool_id,
            stdout=json.dumps(second, sort_keys=True),
        )

    def _pick_place(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        observation: PublicRobotObservation,
        *,
        deadline: float | None,
    ) -> ToolResponse:
        resolved = self._resolve_regions(request, dict(request.arguments))
        if isinstance(resolved, ToolResponse):
            return resolved
        args, measured_targets = resolved
        if (
            self.allow_surface_snap
            and args.get("pick") is not None
            and "pick" not in measured_targets
        ):
            # A copied pick point is snapped to the nearest freshly measured top within
            # 3 cm, so height, size and axis come from depth, not from copied numbers.
            snapped = self._snap_pick(args["pick"])
            if snapped is not None:
                item, distance = snapped
                x, y, z = (float(v) for v in item["centre_xyz"])
                height = float(item.get("height_above_support_m", item.get("height_m", 0.02)))
                args["pick"] = {"x": x, "y": y, "z": z}
                args["object_height_m"] = height
                args["object_length_m"] = float(item["length_m"])
                summary = {
                    "snapped_from_m": round(distance, 3),
                    "top_xyz": [round(x, 3), round(y, 3), round(z, 3)],
                    "size_m": [
                        round(float(item["length_m"]), 3),
                        round(float(item["width_m"]), 3),
                        round(height, 3),
                    ],
                }
                if item["length_m"] >= 1.2 * max(item["width_m"], 1e-6):
                    args["long_axis_yaw_deg"] = math.degrees(float(item["long_axis_yaw_rad"]))
                    summary["long_axis_yaw_deg"] = round(args["long_axis_yaw_deg"])
                else:
                    args.pop("long_axis_yaw_deg", None)
                measured_targets["pick"] = summary
        pick, place = args.get("pick"), args.get("place")
        park = bool(args.get("park", False))
        if pick is None and place is None and not (park and "arm" in args):
            raise ToolArgumentError("pick_place needs pick, place, or arm with park=true")
        arms = observation.arms
        if set(arms) != {"left", "right"}:
            raise PrimitiveFault("pick_place requires the bimanual left/right arm episode")
        for state in arms.values():
            if state.end_effector_frame != "environment_origin":
                raise PrimitiveFault("pick_place requires environment_origin poses")
        arm = args.get("arm")
        if arm is None:
            if pick is None:
                raise ToolArgumentError("arm is required when pick is omitted")
            arm = min(
                arms,
                key=lambda name: math.hypot(
                    arms[name].end_effector_position_m[0] - pick["x"],
                    arms[name].end_effector_position_m[1] - pick["y"],
                ),
            )
        read = getattr(self.episode, "gripper_commands", None)
        known = read() if callable(read) else {}
        known = known if isinstance(known, Mapping) else {}
        self._semantic_pose = True

        def closed(name: str, state: PublicRobotArmState) -> bool:
            # An unknown command keeps what the measured jaws are doing.
            return known[name] if type(known.get(name)) is bool else state.gripper_opening < 0.5

        def select(active: str) -> None:
            """Drive one arm; hold every other arm at its measured pose and grip."""
            self._named_arm = active
            self._other_targets = {
                name: {
                    "position": list(state.end_effector_position_m),
                    "quaternion_xyzw": list(state.end_effector_quaternion_xyzw),
                    "gripper_closed": closed(name, state),
                }
                for name, state in self.episode.observe().arms.items()
                if name != active
            }

        select(arm)
        other = next(name for name in arms if name != arm)
        home = (_X5_RESET_POSITION_M[arm], _X5_FORWARD_QUATERNION)
        budget = context.effective_max_steps(int(args.get("max_steps", 260)))
        if budget is None:
            raise PrimitiveFault("pick_place could not resolve a step limit")

        # Prefer the measured pad gap: the normalized gripper channel can echo the
        # last command rather than the fingers (see the RoboDojo observation).
        # Decided at the first jaw reading, after any motion has refreshed the
        # observation, and kept for the whole call so thresholds stay comparable.
        gap_mode: list[bool] = []

        def measured_gap() -> bool:
            if not gap_mode:
                gap_mode.append(arm in jaw_openings_m(self.episode))
                if gap_mode[0]:
                    opening["unit"] = "pad_gap_mm"
            return gap_mode[0]

        def jaw(_stage: str) -> float:
            if measured_gap():
                return round(1000.0 * float(jaw_openings_m(self.episode)[arm]), 1)
            return round(float(self._proprio().gripper_opening), 3)

        def empty(value: float) -> bool:
            return value <= (_EMPTY_PAD_GAP_MM if measured_gap() else _EMPTY_GRIP_OPENING)

        def slipped(closed: float, lifted: float) -> bool:
            if measured_gap():
                return closed - lifted > _SLIP_PAD_GAP_MM
            return lifted < 0.7 * closed

        def planar_reach(target: Mapping[str, float]) -> float:
            return math.hypot(target["x"] - home[0][0], target["y"] - home[0][1])

        def above_support() -> float:
            """Pad-centre height above the object's base at the grasp."""
            height = float(args.get("object_height_m", 0.02))
            pinch = float(args.get("_pinch_fraction", 0.5))
            return max(0.003, min(pinch * height - 0.004, 0.03))

        def release_height() -> float:
            if "release_height_m" in args:
                return float(args["release_height_m"])
            if pick is None:
                return 0.02
            # The object hangs above_support below the pad centre: let its base go about
            # 6 mm above the place point. Measured (T3): a 15 mm digit let go from a
            # fixed 2 cm pad height landed up to 7 cm off; a tall object gripped near
            # mid-height would otherwise be pushed below the point (a basket rim).
            return max(_MIN_RELEASE_M, above_support() + _RELEASE_GAP_M)

        top_down = rotate_quaternion(_X5_FORWARD_QUATERNION, [-math.pi / 2, 0.0, 0.0])
        pitched = rotate_quaternion(_X5_FORWARD_QUATERNION, [-math.pi / 4, 0.0, 0.0])
        tilted_pick = pick is not None and planar_reach(pick) > _PICK_REACH_M
        # Beyond the vertical wrist's reach the fingers come in tilted forward.
        pick_base = pitched if tilted_pick else top_down
        turn = math.radians(float(args.get("turn_deg", 0.0)))
        # A far place uses the tilted wrist, whose yaw is limited about straight ahead,
        # so the object turns by (limited place yaw - grasp yaw) whatever was asked.
        pitched_place = place is not None and (
            tilted_pick or planar_reach(place) > _TOP_DOWN_REACH_M
        )

        def turn_error(yaw: float) -> float:
            target = (yaw + turn + math.pi) % (2 * math.pi) - math.pi
            # Without a requested turn the orientation is free: the grasp that holds
            # best (across the width) is kept even if a tilted place wrist turns it.
            if not pitched_place or "turn_deg" not in args:
                return 0.0
            return abs(target - max(-_PITCHED_YAW_LIMIT_RAD, min(_PITCHED_YAW_LIMIT_RAD, target)))

        def limit_pick_yaw(yaw: float) -> float:
            yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
            if tilted_pick:
                # Yawing a tilted wrist swings the whole forearm sideways.
                yaw = max(-_PITCHED_YAW_LIMIT_RAD, min(_PITCHED_YAW_LIMIT_RAD, yaw))
            return yaw

        closing = 0.0
        grasps = [0.0]
        if "long_axis_yaw_deg" in args:
            # The jaws close along world X at zero wrist yaw.
            axis = math.radians(float(args["long_axis_yaw_deg"]))
            if float(args.get("object_length_m", math.inf)) > _LENGTHWISE_GRASP_M:
                grasps = [limit_pick_yaw(axis + math.pi / 2)]  # too long to span: across
            else:
                # Short enough to span either way. Across the width comes first: on group
                # 1 (T3, T5), pinches whose jaws stopped near the length slipped or dropped
                # 15 of 42 times, near the width 13 of 90. Lengthwise is the alternative
                # when it lets the place wrist apply the requested turn.
                grasps = [limit_pick_yaw(axis + math.pi / 2), limit_pick_yaw(axis)]
                grasps.sort(key=turn_error)
            closing = grasps[0]
        # A wrist yaw can run into a joint limit that depends on where the arm is.
        # A partly aligned grasp is better than none, so smaller yaws are tried next.
        wrist_yaws = list(grasps)
        for fallback in (0.5 * closing, 0.0):
            if all(abs(yaw - fallback) > math.radians(8.0) for yaw in wrist_yaws):
                wrist_yaws.append(fallback)
        stages: list[dict[str, Any]] = []
        reach_log: list[dict[str, Any]] = []
        used = 0
        outcome = "holding" if pick is not None or place is not None else "parked"
        opening: dict[str, Any] = {}
        notes: dict[str, str] = {}
        landed: dict[str, Any] = {}
        place_shift: dict[str, Any] = {}

        def run(name: str, result: dict[str, Any]) -> dict[str, Any]:
            nonlocal used
            used += result["steps"]
            stages.append({"stage": name, **result})
            return result

        def servo(name: str, point: Sequence[float], orientation: Sequence[float], grip: float):
            return run(
                name,
                self._servo_stage(
                    request.tool_id,
                    point,
                    orientation,
                    grip=grip,
                    budget=max(0, budget - used),
                    deadline=deadline,
                    **({"lead_m": _HELD_LEAD_M, "lead_rad": _HELD_LEAD_RAD} if grip > 0 else {}),
                ),
            )

        def halted(result: dict[str, Any]) -> bool:
            return result["stop_reason"] in {"episode_terminal", "timeout"} or used >= budget

        def unwind(name: str, grip_closed: bool, stage: str = "unwind") -> dict[str, Any] | None:
            """Joint-space return home: a park, or an arm a Cartesian servo could not move."""
            grips = {key: closed(key, state) for key, state in self.episode.observe().arms.items()}
            grips[name] = grip_closed
            result = self._unwind_stage(
                request.tool_id, name, grips, budget=max(0, budget - used), deadline=deadline
            )
            return None if result is None else run(stage, result)

        def finish(final: str) -> ToolResponse:
            status = self.episode.status()
            hint = {}
            if final in {"pick_unreachable", "place_unreachable"}:
                # Midway between the arms' reset poses, a little ahead of them:
                # measured to be within reach of both arms on this robot.
                resets = list(_X5_RESET_POSITION_M.values())
                hint["handover_point_xy"] = [
                    round(sum(p[0] for p in resets) / len(resets), 3),
                    round(sum(p[1] for p in resets) / len(resets) + 0.07, 3),
                ]
                hint["other_arm"] = other
            if pick is not None and float(args.get("object_height_m", 0.02)) < _THIN_OBJECT_M:
                hint["thin_object"] = (
                    "objects lower than 12 mm are often not held by a top-down pinch: the "
                    "fingertips reach the table about 9 mm below the pad centre"
                )
            if pick is not None and final in _GRASP_FAILURES and not args.get("_route_only"):
                spot = (float(pick["x"]), float(pick["y"]), float(pick["z"]))
                earlier = [
                    outcome
                    for xyz, outcome in self._failed_picks
                    if math.dist(xyz, spot) <= _REPEAT_RADIUS_M
                ]
                if earlier:
                    hint["repeated_failure"] = {
                        "earlier_failures_within_2cm": len(earlier),
                        "earlier_outcomes": earlier,
                        "note": (
                            f"a pick within 2 cm of this point has now failed {len(earlier) + 1} "
                            "times in this episode"
                        ),
                    }
                self._failed_picks.append((spot, final))
            hint.update(notes)
            if landed:
                hint["landed"] = landed
            if place_shift:
                hint["place_shift"] = place_shift
            if (
                (pick is not None or place is not None)
                and used > 0
                and final != "interrupted"
                and self.published_maps is not None
                and not status.done
            ):
                # The scene after the last motion, measured as locate_objects would, so
                # the next call can name regions without a separate measuring turn.
                surfaces = self._fresh_map()
                try:
                    if surfaces is not None:
                        from alphaapollo.domains.robotics.tools.inspection import _region_payload

                        hint.update(
                            camera="fixed_camera",
                            table_z_m=round(float(surfaces["support_plane_z_m"]), 3),
                            image_size=surfaces["image_size"],
                            regions=[_region_payload(region) for region in surfaces["regions"]],
                        )
                        self.published_maps["fixed_camera"] = (
                            status.episode_steps_used,
                            frozenset(region["id"] for region in surfaces["regions"]),
                        )
                except (KeyError, TypeError, ValueError):  # an incomplete map is left out
                    for key in ("camera", "table_z_m", "image_size", "regions"):
                        hint.pop(key, None)
            if measured_targets:
                hint["measured_targets"] = measured_targets
            if reach_log:
                hint["reach_check"] = reach_log
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(
                    {
                        "primitive": request.tool_id,
                        "arm": arm,
                        "outcome": final,
                        "stages": stages,
                        "gripper_opening": opening,
                        **hint,
                        "simulator_steps_executed": used,
                        "episode_steps_used": status.episode_steps_used,
                        "stop_reason": stages[-1]["stop_reason"] if stages else "not_started",
                    },
                    sort_keys=True,
                ),
            )

        # Known reach limits cost nothing to check; a stall would cost steps.
        if pick is not None and planar_reach(pick) > _PLACE_REACH_M:
            return finish("pick_unreachable")
        # A large measured place region (a basket, a tray) need not be entered at its
        # centre: when the centre is out of this arm's reach, points shifted toward the
        # arm that keep the object inside the region are tried before giving up.
        centre = place
        place_points = [place]
        if place is not None and args.get("_place_footprint") is not None:
            half = 0.5 * float(args.get("object_length_m", _UNMEASURED_PLACED_LENGTH_M))
            place_points += _inside_shifts(place, args["_place_footprint"], home[0], half)

        def route(yaw: float) -> list[tuple[str, np.ndarray, Sequence[float]]]:
            """Pad-centre waypoints the motion below will servo through for one wrist yaw."""

            legs: list[tuple[str, np.ndarray, Sequence[float]]] = []
            if pick is not None:
                wrist = rotate_quaternion(pick_base, [0.0, 0.0, yaw])
                top = np.array([pick["x"], pick["y"], pick["z"]], dtype=float)
                height = float(args.get("object_height_m", 0.02))
                hover = top + [0.0, 0.0, _PICK_HOVER_M]
                legs += [
                    ("pick_hover", hover, wrist),
                    ("pick_grasp", top - [0.0, 0.0, max(height - above_support(), 0.004)], wrist),
                ]
                if place is not None:
                    lift = hover.copy()
                    lift[2] = max(lift[2], place["z"] + _CARRY_CLEARANCE_M)
                    legs.append(("lift", lift, wrist))
            if place is not None:
                surface = np.array([place["x"], place["y"], place["z"]], dtype=float)
                release = surface + [0.0, 0.0, release_height()]
                above = surface + [
                    0.0,
                    0.0,
                    max(_CARRY_CLEARANCE_M, release[2] - surface[2] + 0.04),
                ]
                pitched_place = tilted_pick or (
                    math.hypot(surface[0] - home[0][0], surface[1] - home[0][1]) > _TOP_DOWN_REACH_M
                )
                turned = (yaw if pick is not None else 0.0) + math.radians(
                    float(args.get("turn_deg", 0.0))
                )
                turned = (turned + math.pi) % (2 * math.pi) - math.pi
                if pitched_place:
                    turned = max(-_PITCHED_YAW_LIMIT_RAD, min(_PITCHED_YAW_LIMIT_RAD, turned))
                wrist = rotate_quaternion(
                    pitched if pitched_place else top_down, [0.0, 0.0, turned]
                )
                legs += [("place_above", above, wrist), ("place_release", release, wrist)]
            return legs

        # Predict the whole route before moving: an unreachable leg found by a stall
        # costs 50-150 steps, the prediction none. A yaw that clears every leg is
        # tried first; if none does, the call ends here with the blocked leg named.
        check = getattr(self.episode, "reach_check", None)

        def predict() -> str:
            """'clear', the side ('pick' / 'place') that blocks every wrist yaw, or
            'unknown' when the reach check is unavailable."""
            nonlocal wrist_yaws
            entries_before = len(reach_log)
            for yaw in wrist_yaws:
                legs = route(yaw)
                try:
                    predicted = check(
                        arm=arm,
                        waypoints=[
                            {
                                "position": (
                                    np.asarray(point)
                                    - local_to_world(_X5_PAD_CENTRE_LOCAL_M, wrist)
                                ).tolist(),
                                "quaternion_xyzw": list(wrist),
                            }
                            for _, point, wrist in legs
                        ],
                    )
                except Exception as error:  # noqa: BLE001 - advisory; motion still stalls safely
                    reach_log.clear()
                    reach_log.append({"unavailable": type(error).__name__})
                    return "unknown"
                blocked = next(
                    (
                        (name, row)
                        for (name, _, _), row in zip(legs, predicted, strict=True)
                        if row["position_error_m"] > _REACH_TOLERANCE_M
                        or row["orientation_error_rad"] > _REACH_TOLERANCE_RAD
                    ),
                    None,
                )
                reach_log.append(
                    {
                        "wrist_yaw_deg": round(math.degrees(yaw)),
                        **(
                            {"place_shift_m": round(place["shift_m"], 3)}
                            if place and "shift_m" in place
                            else {}
                        ),
                        "blocked_at": blocked[0] if blocked else None,
                        **({"short_by_m": blocked[1]["position_error_m"]} if blocked else {}),
                    }
                )
                if blocked is None:
                    wrist_yaws = [yaw] + [other_yaw for other_yaw in wrist_yaws if other_yaw != yaw]
                    return "clear"
            pick_side = all(
                entry["blocked_at"] in {"pick_hover", "pick_grasp"}
                for entry in reach_log[entries_before:]
            )
            return "pick" if pick_side else "place"

        verdict = "clear"
        for point in place_points:
            place = point
            if place is not None and planar_reach(place) > _PLACE_REACH_M:
                verdict = "place"
                continue
            verdict = (
                predict()
                if callable(check) and (pick is not None or place is not None)
                else "clear"
            )
            if verdict != "place":
                break
        if verdict == "pick":
            place = centre
            return finish("pick_unreachable")
        if verdict == "place":
            place = centre
            return finish("place_unreachable")
        if pick is not None and "long_axis_yaw_deg" in args and wrist_yaws:
            offset = min(
                abs((wrist_yaws[0] - yaw + math.pi / 2) % math.pi - math.pi / 2) for yaw in grasps
            )
            notes["grasp_offset_deg"] = round(math.degrees(offset))
            if (
                not args.get("_route_only")
                and not args.get("_accept_off_axis")
                and math.degrees(offset) > _ALIGNED_SWITCH_DEG
            ):
                return finish("off_axis_grasp")
        if args.get("_route_only"):
            return finish("route_clear")
        if place is not centre and place is not None:
            place_shift.update(
                shift_m=round(place["shift_m"], 3),
                place_xyz=[round(place["x"], 3), round(place["y"], 3), round(place["z"], 3)],
                note="the region centre is out of this arm's reach; "
                "placed toward the arm inside the region",
            )
        # The other arm may still be raised where this one has to work (for example
        # after a handover). There is no collision avoidance, so send it home first.
        pad = np.asarray(arms[other].end_effector_position_m) + local_to_world(
            _X5_PAD_CENTRE_LOCAL_M, arms[other].end_effector_quaternion_xyzw
        )
        if any(
            math.hypot(pad[0] - target["x"], pad[1] - target["y"]) < _ARM_CLEARANCE_M
            for target in (pick, place)
            if target is not None
        ):
            select(other)
            other_closed = closed(other, arms[other])
            result = unwind(other, other_closed, "clear_other_arm")
            if result is None:
                tip = np.asarray(_X5_RESET_POSITION_M[other]) + local_to_world(
                    _X5_PAD_CENTRE_LOCAL_M, _X5_FORWARD_QUATERNION
                )
                result = servo(
                    "clear_other_arm",
                    tip,
                    _X5_FORWARD_QUATERNION,
                    1.0 if other_closed else -1.0,
                )
            select(arm)
            if halted(result):
                return finish("interrupted")
        if pick is not None:
            top = np.array([pick["x"], pick["y"], pick["z"]], dtype=float)
            height = float(args.get("object_height_m", 0.02))
            # Close near the support surface for low objects and near mid-height for
            # taller ones: measured on the X5, a low pinch keeps rounded shapes from
            # being squeezed upwards out of the tapered fingers.
            grasp = top - [0.0, 0.0, max(height - above_support(), 0.004)]
            hover = top + [0.0, 0.0, _PICK_HOVER_M]
            unwound = False
            stalls: dict[str, list[float]] = {"approach": [], "descend": []}

            def repeated(stage: str, result: dict[str, Any]) -> bool:
                """A stall within 3 mm of one at an earlier yaw: the yaw is not the cause
                (v36c T5 l0: four descents stalled 1.1-1.9 cm short, 130 steps)."""
                if result["stop_reason"] != "stalled":
                    return False
                same = any(abs(result["error_m"] - error) <= 0.003 for error in stalls[stage])
                stalls[stage].append(result["error_m"])
                return same

            for attempt, yaw in enumerate(wrist_yaws):
                last = attempt == len(wrist_yaws) - 1
                pick_wrist = rotate_quaternion(pick_base, [0.0, 0.0, yaw])
                link_goal = hover - local_to_world(_X5_PAD_CENTRE_LOCAL_M, pick_wrist)
                start_m = float(np.linalg.norm(link_goal - np.asarray(self._eef_pos())))
                result = servo("approach", hover, pick_wrist, -1.0)
                if halted(result):
                    return finish("interrupted")
                if (
                    not unwound
                    and result["stop_reason"] == "stalled"
                    and result["error_m"] > max(_FOLDED_STALL_M, 0.5 * start_m)
                ):
                    unwound = True
                    home_result = unwind(arm, False)
                    if home_result is not None:
                        if halted(home_result):
                            return finish("interrupted")
                        result = servo("approach", hover, pick_wrist, -1.0)
                        if halted(result):
                            return finish("interrupted")
                # A centimetre off at this yaw closes beside a small object; while
                # another yaw remains, that is tried instead (measured: T3, 1.1-1.3 cm
                # stalls at one yaw closed on nothing twice).
                final = last or repeated("approach", result)
                if result["stop_reason"] == "stalled" and result["error_m"] > (
                    0.03 if final else _RETRY_YAW_STALL_M
                ):
                    if final:
                        return finish("pick_unreachable")
                    continue
                result = servo("descend", grasp, pick_wrist, -1.0)
                if halted(result):
                    return finish("interrupted")
                last = last or repeated("descend", result)
                if result["stop_reason"] == "stalled" and result["error_m"] > (
                    0.025 if last else _RETRY_YAW_STALL_M
                ):
                    blocked = result["error_m"] > _BLOCKED_DESCEND_M
                    result = servo("lift", hover, pick_wrist, -1.0)
                    if halted(result):
                        return finish("interrupted")
                    if blocked:
                        return finish("pick_blocked")
                    if last:
                        return finish("pick_unreachable")
                    continue
                break
            # The X5 jaws need up to about 40 steps to close. Keep closing until the
            # measured gap stops shrinking (it stalls on an object or meets itself).
            close = {"steps": 0, "stop_reason": "command_completed"}
            previous = jaw("closing")
            while close["steps"] < _CLOSE_MAX_STEPS and used + close["steps"] < budget:
                chunk = self._hold_stage(
                    request.tool_id,
                    grip=1.0,
                    steps=min(_CLOSE_CHUNK_STEPS, budget - used - close["steps"]),
                )
                close["steps"] += chunk["steps"]
                close["stop_reason"] = chunk["stop_reason"]
                if chunk["stop_reason"] == "episode_terminal" or chunk["steps"] == 0:
                    break
                current = jaw("closing")
                settled = abs(previous - current) <= (0.5 if measured_gap() else 0.01)
                previous = current
                if close["steps"] >= _CLOSE_MIN_STEPS and settled:
                    break
            result = run("close", close)
            opening["after_close"] = jaw("after_close")
            if halted(result):
                return finish("interrupted")
            if place is not None:
                # Rise straight to the carry height so nothing is dragged over a rim.
                hover = hover.copy()
                hover[2] = max(hover[2], place["z"] + _CARRY_CLEARANCE_M)
            result = servo("lift", hover, pick_wrist, 1.0)
            opening["after_lift"] = jaw("after_lift")
            if halted(result):
                return finish("interrupted")
            if empty(opening["after_lift"]):
                run(
                    "open",
                    self._hold_stage(
                        request.tool_id, grip=-1.0, steps=min(8, max(0, budget - used))
                    ),
                )
                # Jaws that stopped on something and then emptied while lifting held it
                # and lost it; only jaws that met on nothing at once are an empty grasp.
                return finish("empty_grasp" if empty(opening["after_close"]) else "grasp_slipped")
            if slipped(opening["after_close"], opening["after_lift"]):
                # The jaws kept closing while lifting: the object is being squeezed out.
                run(
                    "open",
                    self._hold_stage(
                        request.tool_id, grip=-1.0, steps=min(8, max(0, budget - used))
                    ),
                )
                return finish("grasp_slipped")
        if place is not None:
            surface = np.array([place["x"], place["y"], place["z"]], dtype=float)
            release = surface + [0.0, 0.0, release_height()]
            above = surface + [0.0, 0.0, max(_CARRY_CLEARANCE_M, release[2] - surface[2] + 0.04)]
            reach = math.hypot(surface[0] - home[0][0], surface[1] - home[0][1])
            # The held object turns with the wrist, so the place wrist keeps the pick
            # yaw plus the requested turn; a tilted wrist can only yaw a little.
            pitched_place = tilted_pick or reach > _TOP_DOWN_REACH_M
            held_yaw = yaw if pick is not None else 0.0
            target_yaw = held_yaw + math.radians(float(args.get("turn_deg", 0.0)))
            target_yaw = (target_yaw + math.pi) % (2 * math.pi) - math.pi
            if pitched_place:
                target_yaw = max(-_PITCHED_YAW_LIMIT_RAD, min(_PITCHED_YAW_LIMIT_RAD, target_yaw))
            wrist = rotate_quaternion(
                pitched if pitched_place else top_down, [0.0, 0.0, target_yaw]
            )
            if pick is not None:
                turned_deg = round(math.degrees(target_yaw - held_yaw), 0)
                opening["object_turned_deg"] = turned_deg
                requested = float(args.get("turn_deg", 0.0))
                if (
                    "turn_deg" in args
                    and abs((turned_deg - requested + 180.0) % 360.0 - 180.0) > 5.0
                ):
                    notes["turn_limited"] = (
                        f"asked {requested:.0f} deg, turned {turned_deg:.0f} deg: at this place "
                        "the tilted wrist stays within 40 deg of straight ahead. The arm whose "
                        "reset pose is nearer the place point can turn it freely."
                    )
            result = servo("carry", above, wrist, 1.0)
            if halted(result):
                return finish("interrupted")
            if result["stop_reason"] == "stalled" and result["error_m"] > 0.04:
                return finish("place_unreachable")
            opening["after_carry"] = jaw("after_carry")
            if pick is not None and empty(opening["after_carry"]):
                run(
                    "open",
                    self._hold_stage(
                        request.tool_id, grip=-1.0, steps=min(8, max(0, budget - used))
                    ),
                )
                return finish("dropped_in_transit")
            if pitched_place and pick is not None:
                # Measured on the X5: an object let go from a forward-tilted wrist lands
                # 2-4 cm further along the fingers, so release a little short. A flat
                # object slides less: 1.5 cm digits released 2.5 cm short landed 1.3-1.5
                # cm short (T3), i.e. they slid about 1.1 cm.
                forward = np.asarray(local_to_world((1.0, 0.0, 0.0), wrist), dtype=float)[:2]
                norm = float(np.linalg.norm(forward))
                if norm > 1e-6:
                    lead = min(
                        _TILTED_RELEASE_LEAD_M,
                        0.9 * float(args.get("object_length_m", 0.04)),
                        0.7 * float(args.get("object_height_m", 0.02)),
                    )
                    release = release - [*(lead * forward / norm), 0.0]
                    opening["release_shifted_m"] = round(lead, 3)
            result = servo("lower", release, wrist, 1.0)
            if halted(result):
                return finish("interrupted")
            result = run(
                "release",
                self._hold_stage(request.tool_id, grip=-1.0, steps=min(8, max(0, budget - used))),
            )
            opening["after_release"] = jaw("after_release")
            if halted(result):
                return finish("interrupted")
            result = servo("retreat", above, wrist, -1.0)
            outcome = "placed"
            if halted(result):
                return finish(outcome)
            if pick is not None:
                landed.update(self._landing(place, float(args.get("object_height_m", 0.02))))
        if park and outcome != "holding":
            # The reset pose is all joints zero: a joint-space line reaches it in at most
            # 17 steps from a raised handover pose, where the Cartesian servo met a joint
            # limit and stalled before unwinding anyway (54 steps, T1 relays).
            if unwind(arm, False, "park") is None:
                position, orientation = home
                tip = np.asarray(position) + local_to_world(_X5_PAD_CENTRE_LOCAL_M, orientation)
                servo("park", tip, orientation, -1.0)
            if pick is None and place is None:
                outcome = "parked"
        return finish(outcome)

    def _pick_gone(
        self,
        move: Mapping[str, Any],
        observation: PublicRobotObservation,
        taken: Sequence[Mapping[str, Any]] = (),
    ) -> str | None:
        """Why a later move of a sequence is skipped, or None to run it.

        Its object can leave with an earlier move (one object measured as several
        regions) or be knocked away; grasping at the empty point costs ~50 steps.
        """

        pick = move.get("pick")
        if pick is None or not self.allow_surface_snap or self._fresh_map() is None:
            return None
        if self._snap_pick(pick) is not None:
            return None
        for state in observation.arms.values():
            hand = np.asarray(state.end_effector_position_m, dtype=float)
            try:
                hand = hand + local_to_world(
                    _X5_PAD_CENTRE_LOCAL_M, state.end_effector_quaternion_xyzw
                )
            except (TypeError, ValueError):  # no measured orientation: the flange stands in
                pass
            if math.hypot(hand[0] - pick["x"], hand[1] - pick["y"]) <= _HAND_SHADOW_M:
                # A hand can hide the point, so an empty map proves nothing, unless an
                # earlier move took an object touching it: a finger at its reset pose
                # split one pepper into two regions (v36a T1 l0).
                length = float(move.get("object_length_m", 0.0))
                for earlier in taken:
                    other = earlier.get("pick")
                    reach = 0.5 * (length + float(earlier.get("object_length_m", 0.0))) + 0.01
                    if (
                        other is not None
                        and math.hypot(other["x"] - pick["x"], other["y"] - pick["y"]) <= reach
                    ):
                        return (
                            "nothing is measured at this pick point any more and an earlier move "
                            "of this call took the object right beside it (probably the same "
                            "object, split by a hand in front of it); skipped without moving"
                        )
                return None
        return (
            f"nothing is measured within {_SNAP_RADIUS_M * 100:.0f} cm of this pick point any more "
            "(it may have left with an earlier move, being part of the same object, or been "
            "knocked away); skipped without moving"
        )

    def _snap_pick(self, point: Mapping[str, float]) -> tuple[dict, float] | None:
        """Nearest measured top (region or item resting on one) within 3 cm of a point."""

        measure = getattr(self.episode, "surface_objects", None)
        if not callable(measure):
            return None
        try:
            surfaces = measure(camera="fixed_camera")
        except Exception:  # noqa: BLE001 - no fresh map: keep the given point
            return None
        candidates = []
        for region in surfaces.get("regions", ()):
            # A base carrying items is not itself the thing to grasp.
            candidates.extend(region.get("on_top") or [region])
        best = None
        for item in candidates:
            distance = math.hypot(
                item["centre_xyz"][0] - point["x"], item["centre_xyz"][1] - point["y"]
            )
            if distance <= _SNAP_RADIUS_M and (best is None or distance < best[1]):
                best = (item, distance)
        return best

    def _fresh_map(self) -> dict[str, Any] | None:
        """The fixed_camera surface map of the current step (measured once per step), or
        None when surface measurement is not granted or fails. Costs no simulator steps."""

        measure = getattr(self.episode, "surface_objects", None)
        if not self.allow_surface_snap or not callable(measure):
            return None
        step = self.episode.status().episode_steps_used
        if self._map_cache is not None and self._map_cache[0] == step:
            return self._map_cache[1]
        try:
            surfaces = measure(camera="fixed_camera")
        except Exception:  # noqa: BLE001 - no fresh map: report nothing
            return None
        self._map_cache = (step, surfaces)
        return surfaces

    def _landing(self, place: Mapping[str, float], height: float) -> dict[str, Any]:
        """Where the released object was measured, relative to the place point.

        Costs no simulator steps. Only tops raised at least half the object's height
        above the place point count, so an empty pad or table is not taken for it;
        taller things (a raised gripper) are left out.
        """
        surfaces = self._fresh_map()
        if surfaces is None:
            return {}
        step = self.episode.status().episode_steps_used
        best = None
        for region in surfaces.get("regions", ()):
            items = [(region, None)] + [
                (item, index) for index, item in enumerate(region.get("on_top") or [])
            ]
            for item, index in items:
                x, y, z = (float(v) for v in item["centre_xyz"])
                tall = float(item.get("height_above_support_m", item.get("height_m", 0.0)))
                offset = math.hypot(x - place["x"], y - place["y"])
                if (
                    offset <= _LANDING_RADIUS_M
                    and z >= place["z"] + 0.5 * height
                    and tall <= height + 0.03
                    and (best is None or offset < best[0])
                ):
                    best = (offset, item, region["id"], index)
        if best is None:
            return {
                "seen": False,
                "note": (
                    "nothing raised was measured within 12 cm of the place point: the object "
                    "may be inside a container, hidden by the arm, or farther away"
                ),
            }
        offset, item, region_id, index = best
        x, y, z = (float(v) for v in item["centre_xyz"])
        if self.published_maps is not None:
            self.published_maps["fixed_camera"] = (step, frozenset({region_id}))
        ref = {"id": region_id, "episode_steps_used": step, "camera": "fixed_camera"}
        if index is not None:
            ref["on_top"] = index
        return {
            "seen": True,
            "top_xyz": [round(x, 3), round(y, 3), round(z, 3)],
            "offset_from_place_m": round(offset, 3),
            "off_target": offset > _OFF_TARGET_M,
            "region_ref": ref,
        }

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
            if request.tool_id == PICK_PLACE_SPEC.tool_id:
                validated = _PICK_PLACE_CATALOG.resolve(request)
                if isinstance(validated, ToolError):
                    raise ToolArgumentError(validated.message)
                if initial_status.done:
                    raise PrimitiveFault("the episode is already terminal")
                if observation is None or not observation.arms:
                    raise PrimitiveFault("pick_place requires named-arm pose control")
                timeout_s = context.effective_timeout_s()
                run = (
                    self._pick_place_sequence
                    if request.arguments.get("then")
                    else self._pick_place_reaching
                )
                return run(
                    request,
                    context,
                    observation,
                    deadline=None if timeout_s is None else _monotonic() + timeout_s,
                )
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
    "PICK_PLACE_SPEC",
    "PRIMITIVE_TOOL_SOURCE",
    "PrimitiveFault",
    "PrimitiveTools",
    "RETREAT_SPEC",
    "ROTATE_WRIST_SPEC",
    "SET_GRIPPER_SPEC",
    "grounded_primitive_spec",
    "primitive_spec",
]
