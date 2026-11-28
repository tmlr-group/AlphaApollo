"""Canonical IDs, robot facts, numeric parameters, and ToolBehavior for the default toolset.

Every numeric parameter referenced by tool descriptions, system prompts, geometry helpers,
and runtime execution lives here as a single authority so text and behavior cannot drift.
"""

# ruff: noqa: E501 - model-facing comments and constants keep reviewed wording.
from __future__ import annotations

import math
from dataclasses import dataclass, replace

# Persisted action provenance label shared by every toolset below.
PROVENANCE_PROVIDER = "robodojo_default_v1"

# Base control toolset (used by robodojo_default_toolset_base{,_gpt}.yaml).
TOOLSET_BASE_ID = "robodojo_base"
# Programs on the base toolset ("P1"): the default toolset.
TOOLSET_PROGRAMS_ID = "robodojo_programs"
# Composed toolsets on P1: opt-in gated VLA policy and/or single-view MoGe-2 locate.
TOOLSET_PROGRAMS_VLA_ID = "robodojo_programs_vla"
TOOLSET_PROGRAMS_SINGLE_VIEW_ID = "robodojo_programs_single_view"
TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID = "robodojo_programs_single_view_vla"
PROGRAMS_COMPOSED_TOOLSET_IDS = (
    TOOLSET_PROGRAMS_VLA_ID,
    TOOLSET_PROGRAMS_SINGLE_VIEW_ID,
    TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID,
)
PROGRAMS_TOOLSET_IDS = (
    TOOLSET_PROGRAMS_ID,
    *PROGRAMS_COMPOSED_TOOLSET_IDS,
)
VLA_TOOLSET_IDS = (
    TOOLSET_PROGRAMS_VLA_ID,
    TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID,
)
# General baselines on P1 (the Vanilla model and Pi coding agent recipes in AlphaDiana),
# never a default: P1's seven robot tools, descriptions and execution, and with the general tools
# P1's workspace and relay. The prompt keeps the sections any agent needs and leaves out
# the method's workflow: no "Pick, carry, place" procedure, and a "Workspace and programs"
# section that only says how the workspace, programs and the robot module work. No skills.
TOOLSET_GENERAL_ID = "robodojo_general"
# Canonical default RoboDojo toolset ID: P1 (programs on the base toolset), the toolset of
# both default recipes (robodojo_default_toolset.yaml and robodojo_default_toolset_gpt.yaml).
DEFAULT_TOOLSET_ID = TOOLSET_PROGRAMS_ID
SINGLE_VIEW_TOOLSET_IDS = (
    TOOLSET_PROGRAMS_SINGLE_VIEW_ID,
    TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID,
)
TOOLSET_IDS = (
    TOOLSET_BASE_ID,
    *PROGRAMS_TOOLSET_IDS,
    TOOLSET_GENERAL_ID,
)
# Public compatibility names; internal validation uses TOOLSET_IDS directly.
V1_2_1_TOOLSET_IDS = TOOLSET_IDS
PROGRAM_STOP_TOOLSET_IDS = TOOLSET_IDS
V1_FAMILY_TOOLSET_IDS = TOOLSET_IDS
TOOL_IDS = ("observe", "locate", "move", "grasp", "release", "wait", "finish")
VLA_TOOL_ID = "vla_act"
# General tools served by the episode workspace (which owns their descriptions and execution).
# A grant carries all of them or none (robot tools only).
GENERAL_TOOL_IDS = ("read", "bash", "edit", "write")
# Not granted: bash runs these commands in the episode container.
UNGRANTED_GENERAL_TOOL_IDS = ("grep", "find", "ls")
TOOL_IDS_BY_TOOLSET = {
    TOOLSET_BASE_ID: TOOL_IDS,
    TOOLSET_PROGRAMS_ID: TOOL_IDS,
    TOOLSET_PROGRAMS_VLA_ID: (*TOOL_IDS[:-1], VLA_TOOL_ID, "finish"),
    TOOLSET_PROGRAMS_SINGLE_VIEW_ID: TOOL_IDS,
    TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID: (*TOOL_IDS[:-1], VLA_TOOL_ID, "finish"),
    TOOLSET_GENERAL_ID: TOOL_IDS,
}
EXECUTABLE_TOOL_IDS = (*TOOL_IDS[:-1], VLA_TOOL_ID)
# Required tool(s) for variants that add a capability so identity and grant stay aligned.
REQUIRED_TOOL_IDS_BY_TOOLSET = {
    TOOLSET_BASE_ID: (),
    TOOLSET_PROGRAMS_ID: (),
    TOOLSET_PROGRAMS_VLA_ID: (VLA_TOOL_ID,),
    TOOLSET_PROGRAMS_SINGLE_VIEW_ID: ("locate",),
    TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID: ("locate", VLA_TOOL_ID),
    TOOLSET_GENERAL_ID: (),
}
# Former toolset IDs, kept only to name the replacement when an old recipe or record uses one.
RENAMED_TOOLSET_IDS = {
    "robodojo_default_v1_2_4": TOOLSET_BASE_ID,
    "robodojo_default_v1_2_4_programs": TOOLSET_PROGRAMS_ID,
    "robodojo_default_v1_2_4_programs_vla": TOOLSET_PROGRAMS_VLA_ID,
    "robodojo_default_v1_2_4_programs_single_view": TOOLSET_PROGRAMS_SINGLE_VIEW_ID,
    "robodojo_default_v1_2_4_programs_single_view_vla": TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID,
    "robodojo_general_v1_2_4": TOOLSET_GENERAL_ID,
}


def check_toolset(toolset: str) -> None:
    """Raise ValueError unless ``toolset`` is a known toolset ID.

    A former ID is refused with the ID that replaced it.
    """

    if toolset in RENAMED_TOOLSET_IDS:
        raise ValueError(
            f"robotics toolset {toolset!r} was renamed to {RENAMED_TOOLSET_IDS[toolset]!r}"
        )
    if toolset not in TOOLSET_IDS:
        raise ValueError(
            f"unknown robotics toolset {toolset!r}; expected one of {list(TOOLSET_IDS)}"
        )


# Public camera names and the environment views they read.
CAMERAS = {
    "head": "fixed_camera",
    "left_wrist": "left_wrist_camera",
    "right_wrist": "right_wrist_camera",
}
ARMS = ("left", "right")
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Robot facts, read from the RoboDojo ARX-X5 assets (fbfbbcb):
# Assets/Robots/x5/X5A.urdf joint7/joint8 are prismatic 0..0.044 m each, so the
# pads open to 0.088 m; env_cfg/robot/dual_x5.yml puts the arm bases at
# x = -0.30 / +0.30, y = -0.45, z = 0.765. The grasp site is the pad midpoint,
# GRASP_SITE_LOCAL_M from the link6 origin (runtime/backends/robodojo/grasp_geometry.py).
GRIPPER_MAX_OPENING_M = 0.088
# Encodings of the camera images sent to the model. "png" (the default) is lossless;
# "jpeg" at MODEL_JPEG_QUALITY carries the same pixels in about a sixth of the bytes, which
# the model provider bills by image size, not bytes, so only the upload shrinks.
MODEL_IMAGE_FORMATS = ("png", "jpeg")
MODEL_JPEG_QUALITY = 90
ARM_BASE_X_M = {"left": -0.30, "right": 0.30}
# The arm bases stand on the table top (dual_x5.yml z = 0.765): the table height is a
# robot-configuration constant. It fixes the scale of single-view depth and gives
# pick_and_place its default object height (pick point above the table).
TABLE_HEIGHT_M = 0.765
GRASP_SITE_LOCAL_M = (0.1493, 0.0, -0.00085)

# Motion profiles: largest commanded change per control step and arrival tolerance.
PROFILES = {
    "approach": {"step_m": 0.04, "step_rad": 0.20, "tol_m": 0.02, "tol_rad": 0.05},
    "precision": {"step_m": 0.01, "step_rad": 0.05, "tol_m": 0.005, "tol_rad": 0.05},
}
MOVE_MAX_STEPS = 24
# "stalled": the error has not improved by STALL_PROGRESS for STALL_WINDOW steps.
STALL_WINDOW = 6
STALL_PROGRESS_M = 0.002
STALL_PROGRESS_RAD = 0.01
# Reach prediction (robot-only, no contact) beyond these errors is "unreachable".
UNREACHABLE_M = 0.02
UNREACHABLE_RAD = 0.10
GRIPPER_DEFAULT_STEPS = 10
GRIPPER_MAX_STEPS = 12
# A gripper that stops above this measured gap has something between the pads.
CONTACT_MIN_OPENING_M = 0.004
WAIT_MAX_STEPS = 40
PICK_CLEARANCE_M = 0.10  # carry clearance above the table (used to size RELEASE_MIN_STEPS)
LOCATE_MAX_REPROJECTION_PX = 3.0
# Execution refinements, each behind a ToolBehavior flag (the handler is unchanged without it).
# M2: "approach" switches to precision steps this many precision steps from the goal
# (0.03 m, 0.15 rad) and arrives within the precision tolerance.
MOVE_SLOW_ZONE_STEPS = 3
# M1: without max_steps the budget is MOVE_BUDGET_FACTOR times the steps the profile
# needs for the distance and the turn, plus STALL_WINDOW. The arm covers about half of
# a commanded 0.04 m step (two development runs, 408 reached approach moves: median 2.0
# times the nominal steps, 90th percentile 3.0); precision steps track closely (1.25 times).
MOVE_BUDGET_FACTOR = 3
# M1: largest move budget, four times the fixed MOVE_MAX_STEPS. It covers a 1.2 m
# straight motion in approach steps (30 nominal steps) at the factor above and bounds the
# time of one call.
MOVE_DISTANCE_MAX_STEPS = 4 * MOVE_MAX_STEPS
# G1: a grasp or release ends once the opening changed by at most GRIPPER_SETTLED_M in
# one step, after at least GRIPPER_MIN_STEPS (the first step may not move the fingers
# yet). GRIPPER_SETTLED_M is two units of the reported opening (0.1 mm); free fingers
# move 14 to 30 mm per step.
GRIPPER_MIN_STEPS = 3
GRIPPER_SETTLED_M = 0.0002
# L1: a failed two-view mark is replaced by its epipolar suggestion when that moves the
# second camera's line of sight by at most this distance at the measured point, twice
# the precision arrival tolerance. In pixels that is about 13 px for a wrist camera at
# 0.3 m and 4 px for the head camera at 0.8 m, whatever the image resolution.
LOCATE_AUTO_CORRECT_M = 2 * PROFILES["precision"]["tol_m"]
# Reach limit: the robot-only reach prediction (kinematics.ArmFK.plan) stops
# iterating within REACH_PLAN_TOL_M, its own tolerance. An arm that stops making progress
# closer than the larger of that and its predicted residual (plus the stall resolution
# STALL_PROGRESS_M) has arrived as close as the arm can: r003's free-space stalls stopped
# 5-18 mm from targets whose prediction from the move start gave the same residual.
REACH_PLAN_TOL_M = 0.008
# Release: an object let go at the carry clearance lands within sqrt(2 h / g)
# (PICK_CLEARANCE_M, 9.81 m/s^2) at the 25 Hz control rate of RoboDojo
# (env_cfg/arx_x5.yml collect_freq), so release returns no earlier than that after the
# minimum gripper steps.
CONTROL_HZ = 25
RELEASE_MIN_STEPS = GRIPPER_MIN_STEPS + math.ceil(
    math.sqrt(2 * PICK_CLEARANCE_M / 9.81) * CONTROL_HZ
)
VLA_DEFAULT_ACTIONS = 50  # policy actions (one control step each) per vla_act call
VLA_MAX_ACTIONS = 100
# VLA phase interrupts & policy grip preservation (ToolBehavior.vla_keep_policy_grip):
# run the policy in segments of one fast10 re-prediction (10 actions), detect a lifted
# grasp at 4 cm, keep partial closes below 0.9 of the open range (Pi0.5 grasps at
# 0.52-0.73), and stop on no_motion after 3 consecutive still segments (< 1 cm motion
# on both hands).
VLA_HOLD_CHECK_ACTIONS = 10
VLA_HOLD_LIFT_M = 0.04
VLA_GRIP_CLOSING_FRACTION = 0.9
VLA_STALL_SEGMENT_M = 0.01
VLA_STALL_SEGMENTS = 3
# Reported poses within this angle of fingers-straight-down/up use the vertical form.
VERTICAL_SNAP_RAD = PROFILES["precision"]["tol_rad"]
LOCATE_MIN_RAY_ANGLE_DEG = 1.0
# A single-view point outside this box around the table is a broken depth reply, not a
# measurement: |x|, |y| at most 2 m from the world origin and z between the floor and 2 m.
SINGLE_VIEW_MAX_XY_M = 2.0
SINGLE_VIEW_Z_RANGE_M = (0.0, 2.0)
# Single-view service request: at most this long, never longer than the episode has left
# (but long enough for one reply when almost no time is left).
SINGLE_VIEW_TIMEOUT_S = 60.0
SINGLE_VIEW_MIN_TIMEOUT_S = 1.0
# The service's /health answer (run and episode start): at most this long.
SINGLE_VIEW_HEALTH_TIMEOUT_S = 10.0
# Service faults recorded per episode with their message (the count has no limit).
SINGLE_VIEW_FAULTS_KEPT = 5
# After a release, the next move of that arm backs out along the gripper axis by
# at most DEPART_M first when the target lies at least DEPART_MIN_M behind the fingertips
# and DEPART_MIN_M to the side (the open fingers reach about 4.4 cm to each side and a few
# centimetres below the top of what they just held).
DEPART_M = 0.05
DEPART_MIN_M = 0.02
# Locate measures up to this many mark pairs in one call.
LOCATE_MAX_PAIRS = 4
# The points of an outline must lie within this height of each other (one top face):
# three times the measurement error L1 accepts, well below a block's height.
OUTLINE_MAX_HEIGHT_SPREAD_M = 3 * LOCATE_AUTO_CORRECT_M


def _fmt(value: float) -> str:
    return f"{value:g}"


@dataclass(frozen=True)
class ToolBehavior:
    """Execution choices for the base / P1 toolsets and their gated VLA variants."""

    # M1: without max_steps a move's budget follows its distance and turn (up to
    # MOVE_DISTANCE_MAX_STEPS) instead of the fixed MOVE_MAX_STEPS.
    move_distance_budget: bool = True
    # M2: profile "approach" takes precision steps in the last MOVE_SLOW_ZONE_STEPS
    # precision steps and arrives within the precision tolerance.
    move_slowdown: bool = True
    # G1: grasp and release stop once the opening has settled (steps is the most).
    gripper_settle: bool = True
    # L1: a failed two-view mark within LOCATE_AUTO_CORRECT_M of its suggestion is
    # measured with the suggestion and reported as corrected.
    locate_auto_correct: bool = True
    # A move whose arms stop within their reach limit (REACH_PLAN_TOL_M or the
    # predicted residual) is "reached" with at_reach_limit, not "stalled".
    move_reach_limit: bool = True
    # Release returns no earlier than RELEASE_MIN_STEPS.
    release_fall_wait: bool = True
    # Grasp settles only after two consecutive steady steps.
    grasp_two_steady: bool = True
    # After a release, a move that goes back and sideways backs out first.
    move_depart_after_release: bool = True
    # Locate takes up to LOCATE_MAX_PAIRS mark pairs and, with outline, returns the
    # outline of one object's top face.
    locate_several: bool = True
    # Keep a partial gripper close commanded by the policy for later move calls.
    vla_keep_policy_grip: bool = False


BASE_BEHAVIOR = ToolBehavior()
VLA_GATED_BEHAVIOR = replace(
    BASE_BEHAVIOR,
    vla_keep_policy_grip=True,
)
BEHAVIOR_BY_TOOLSET = {
    TOOLSET_BASE_ID: BASE_BEHAVIOR,
    TOOLSET_PROGRAMS_ID: BASE_BEHAVIOR,
    TOOLSET_PROGRAMS_VLA_ID: VLA_GATED_BEHAVIOR,
    TOOLSET_PROGRAMS_SINGLE_VIEW_ID: BASE_BEHAVIOR,
    TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID: VLA_GATED_BEHAVIOR,
    TOOLSET_GENERAL_ID: BASE_BEHAVIOR,
}


def toolset_behavior(toolset: str) -> ToolBehavior:
    """The execution behaviour of a toolset."""

    return BEHAVIOR_BY_TOOLSET.get(toolset, BASE_BEHAVIOR)
