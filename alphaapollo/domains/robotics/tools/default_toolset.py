"""RoboDojo default agent toolset (v1.2.4 / P1): observe, locate, move, grasp, release, wait, finish.

The toolset is opt-in (``driver.options.toolset``) and owns, for one episode:

* seven core tool descriptions (plus opt-in ``vla_act`` on VLA variants), with every number
  generated from the constants below so the text and implementation cannot disagree;
* the per-turn text the model reads (a short state block, see ``project``) and
  the images attached to it (``image_blocks``);
* the system prompt shared across tasks (``system_prompt``), built from the grant
  (general tools ``GENERAL_TOOL_IDS`` served by the episode workspace, and optional skills).

Only public observations reach the model: RGB, the official 14-dim robot state
(and the grasp-site pose computed from it), camera calibration and the measured
effect of actions. No result carries task success, a score or an object pose.
"""

# ruff: noqa: E501 - model-facing text keeps the reviewed design wording and breaks.
from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)

if TYPE_CHECKING:
    # scipy is not a base dependency: the functions that rotate import it when called,
    # so tool ids, specs and response types stay importable without it.
    from scipy.spatial.transform import Rotation

# Persisted action provenance label shared across all v1.2.4 / P1 toolsets.
PROVENANCE_PROVIDER = "robodojo_default_v1"

# v1.2.4 control toolset (used by robodojo_default_toolset_v1_2_4_lean{,_gpt}.yaml).
TOOLSET_V1_2_4_ID = "robodojo_default_v1_2_4"
# P1 (programs on v1.2.4): canonical default toolset since 2026-11-26.
TOOLSET_V1_2_4_PROGRAMS_ID = "robodojo_default_v1_2_4_programs"
# Composed toolsets on P1: opt-in gated VLA policy and/or single-view MoGe-2 locate.
TOOLSET_V1_2_4_PROGRAMS_VLA_ID = "robodojo_default_v1_2_4_programs_vla"
TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID = "robodojo_default_v1_2_4_programs_single_view"
TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID = "robodojo_default_v1_2_4_programs_single_view_vla"
V1_2_4_PROGRAMS_COMPOSED_TOOLSET_IDS = (
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID,
)
V1_2_4_PROGRAMS_TOOLSET_IDS = (
    TOOLSET_V1_2_4_PROGRAMS_ID,
    *V1_2_4_PROGRAMS_COMPOSED_TOOLSET_IDS,
)
VLA_TOOLSET_IDS = (
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID,
)
# General baselines on P1 (AlphaDiana's Vanilla model and Pi coding agent arms), never a
# default: P1's seven robot tools, descriptions and execution, and with the general tools
# P1's workspace and relay. The prompt keeps the sections any agent needs and leaves out
# the method's workflow: no "Pick, carry, place" procedure, and a "Workspace and programs"
# section that only says how the workspace, programs and the robot module work. No skills.
TOOLSET_GENERAL_V1_2_4_ID = "robodojo_general_v1_2_4"
# Canonical default RoboDojo toolset ID: P1 (programs on v1.2.4), the toolset of both default
# recipes (robodojo_default_toolset.yaml and robodojo_default_toolset_gpt.yaml) since 11-26.
DEFAULT_TOOLSET_ID = TOOLSET_V1_2_4_PROGRAMS_ID
SINGLE_VIEW_TOOLSET_IDS = (
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID,
)
TOOLSET_IDS = (
    TOOLSET_V1_2_4_ID,
    *V1_2_4_PROGRAMS_TOOLSET_IDS,
    TOOLSET_GENERAL_V1_2_4_ID,
)
V1_2_1_TOOLSET_IDS = TOOLSET_IDS
# All active toolsets enforce the relay's stop-after-failure rule and build prompts from grants.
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
    TOOLSET_V1_2_4_ID: TOOL_IDS,
    TOOLSET_V1_2_4_PROGRAMS_ID: TOOL_IDS,
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: (*TOOL_IDS[:-1], VLA_TOOL_ID, "finish"),
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: TOOL_IDS,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: (*TOOL_IDS[:-1], VLA_TOOL_ID, "finish"),
    TOOLSET_GENERAL_V1_2_4_ID: TOOL_IDS,
}
EXECUTABLE_TOOL_IDS = (*TOOL_IDS[:-1], VLA_TOOL_ID)
# Required tool(s) for variants that add a capability so identity and grant stay aligned.
REQUIRED_TOOL_IDS_BY_TOOLSET = {
    TOOLSET_V1_2_4_ID: (),
    TOOLSET_V1_2_4_PROGRAMS_ID: (),
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: (VLA_TOOL_ID,),
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: ("locate",),
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: ("locate", VLA_TOOL_ID),
    TOOLSET_GENERAL_V1_2_4_ID: (),
}
TOOLSET_VERSION = "v1.2.4"
V1_2_1_VERSION_BY_TOOLSET = dict.fromkeys(TOOLSET_IDS, TOOLSET_VERSION)

# Public camera names and the environment views they read.
CAMERAS = {
    "head": "fixed_camera",
    "left_wrist": "left_wrist_camera",
    "right_wrist": "right_wrist_camera",
}
_VIEW_TO_CAMERA = {view: name for name, view in CAMERAS.items()}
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
# v1.2.1 execution (each one a ToolBehavior flag; the v1.1 handler is unchanged without it).
# M2: "approach" switches to precision steps this many precision steps from the goal
# (0.03 m, 0.15 rad) and arrives within the precision tolerance.
MOVE_SLOW_ZONE_STEPS = 3
# M1: without max_steps the budget is MOVE_BUDGET_FACTOR times the steps the profile
# needs for the distance and the turn, plus STALL_WINDOW. The arm covers about half of
# a commanded 0.04 m step (r001/r002, 408 reached approach moves: median 2.0 times the
# nominal steps, 90th percentile 3.0); precision steps track closely (1.25 times).
MOVE_BUDGET_FACTOR = 3
# M1: largest move budget, four times v1's fixed MOVE_MAX_STEPS. It covers a 1.2 m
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
# v1.2.2 reach limit: the robot-only reach prediction (kinematics.ArmFK.plan) stops
# iterating within REACH_PLAN_TOL_M, its own tolerance. An arm that stops making progress
# closer than the larger of that and its predicted residual (plus the stall resolution
# STALL_PROGRESS_M) has arrived as close as the arm can: r003's free-space stalls stopped
# 5-18 mm from targets whose prediction from the move start gave the same residual.
REACH_PLAN_TOL_M = 0.008
# v1.2.2 release: an object let go at the carry clearance lands within sqrt(2 h / g)
# (PICK_CLEARANCE_M, 9.81 m/s^2) at the 25 Hz control rate of RoboDojo
# (env_cfg/arx_x5.yml collect_freq), so release returns no earlier than that after the
# minimum gripper steps.
CONTROL_HZ = 25
RELEASE_MIN_STEPS = GRIPPER_MIN_STEPS + math.ceil(
    math.sqrt(2 * PICK_CLEARANCE_M / 9.81) * CONTROL_HZ
)
VLA_DEFAULT_ACTIONS = 50  # policy actions (one control step each) per vla_act call
VLA_MAX_ACTIONS = 100
# Phase interrupts & policy grip preservation (ToolBehavior.vla_phase_interrupts /
# vla_keep_policy_grip): run the policy in segments of one fast10 re-prediction (10
# actions), detect a lifted grasp at 4 cm, keep partial closes below 0.9 of the open
# range (Pi0.5 grasps at 0.52-0.73), and stop on no_motion after 3 consecutive still
# segments (< 1 cm motion on both hands).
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
# v1.2.3: after a release, the next move of that arm backs out along the gripper axis by
# at most DEPART_M first when the target lies at least DEPART_MIN_M behind the fingertips
# and DEPART_MIN_M to the side (the open fingers reach about 4.4 cm to each side and a few
# centimetres below the top of what they just held).
DEPART_M = 0.05
DEPART_MIN_M = 0.02
# v1.2.4: locate measures up to this many mark pairs in one call.
LOCATE_MAX_PAIRS = 4
# v1.2.4: the points of an outline must lie within this height of each other (one top face):
# three times the measurement error L1 accepts, well below a block's height.
OUTLINE_MAX_HEIGHT_SPREAD_M = 3 * LOCATE_AUTO_CORRECT_M


def _fmt(value: float) -> str:
    return f"{value:g}"


# ---------------------------------------------------------------------------
# Tool descriptions (v1.2.4 canonical contracts)
# ---------------------------------------------------------------------------

_A = PROFILES["approach"]
_P = PROFILES["precision"]
_A_SLOW_M = _fmt(MOVE_SLOW_ZONE_STEPS * _P["step_m"])
_A_SLOW_RAD = _fmt(MOVE_SLOW_ZONE_STEPS * _P["step_rad"])
_CONTACT_MM = _fmt(CONTACT_MIN_OPENING_M * 1000)

OBSERVE_DESCRIPTION = f"""Take RGB images and read the robot state at the current moment. Nothing moves and no
control steps are used. Results of move, grasp and release already attach the head
camera and the wrist camera of each arm that acted: call observe for a camera that
was not in the last result.

Call: {{"cameras": ["head", "left_wrist"]}}. Omit cameras to get all three
(head, left_wrist, right_wrist).

Returns one {IMAGE_WIDTH}x{IMAGE_HEIGHT} image per camera, and:
- arms.left / arms.right:
  - pose: [x, y, z, roll, pitch, yaw] of the grasp site, the same convention as move.
  - opening_m: measured gap between the finger pads, from 0 (closed) to {_fmt(GRIPPER_MAX_OPENING_M)} (open).
  - home_pose: the pose this arm had at the start of the episode.
- steps_remaining, seconds_remaining.

An image shows the scene at the moment it was taken. After any action, wrist images
from before that action are out of date, and locate refuses their pixels."""

_LOCATE_CORE = f"""Measure the 3D world position of one physical point by marking it in two cameras.
It triangulates from RGB and camera calibration. No control steps are used.

Call: {{"points": [{{"camera": "head", "x": 430, "y": 290}},
                  {{"camera": "left_wrist", "x": 185, "y": 400}}]}}
- x is the column (0 to {IMAGE_WIDTH - 1}, left to right), y is the row (0 to {IMAGE_HEIGHT - 1}, top to bottom).
- Both marks must be on the SAME physical point, for example the same corner of a
  block, and not just on the same object. Pick a corner, an edge crossing or a
  printed mark. A point on a plain surface without texture cannot be matched.
- The two cameras must be different, and both images must be from the latest result
  for that camera.

Returns:
- valid: true or false.
- point: [x, y, z] in metres. Present only when valid is true.
- reprojection_error_px: valid needs at most {_fmt(LOCATE_MAX_REPROJECTION_PX)} px in both cameras.
- Both images with your marks drawn on them. Check that each mark sits on the
  feature you meant.
- When the second mark is off the first mark's line of sight by at most
  {_fmt(LOCATE_AUTO_CORRECT_M)} m at the point, the tool uses the nearest pixel on that line instead
  (green ring in the marked image): valid is true, corrected is true, correction_m
  says how far it moved, and original holds your mark's result. Check that the ring
  is on the feature you meant.
- Otherwise, when valid is false, suggestion: that nearest pixel in the second camera.
  Look at it in the marked image. If it lies on the same feature, call locate again
  with it. If it does not, the first mark is on something else: choose another
  feature.
- When the second camera cannot see the first mark's point at all, there is no
  suggestion and the reason says so.
- The same marks on the same images always give the same result; such a repeat is
  reported with repeated and a note."""

_LOCATE_ONE_CAMERA_V1_2_4 = f"""One camera (1 to {2 * LOCATE_MAX_PAIRS} points in the same camera, prefer "head"):
  {{"points": [{{"camera": "head", "x": 430, "y": 290}}, {{"camera": "head", "x": 210, "y": 310}}]}}
- Depth comes from a monocular depth model on RGB, scaled by the table plane. Always
  prefer "head" (it sees the table plane; zoomed wrist views often lack table surface
  and fail). Batch multiple targets or destinations in "head" in one call; returns
  method: "single_view" (with points: [...] for 2+ marks; a pair of cameras: "two_view").
- Mark the middle of the visible top surface, not an edge. Typical error is ~1-2 cm
  (larger on small/thin objects, edges, or near the arm): use one-camera batching for
  destinations, bins, large targets and approach points; use two cameras (with outline
  when needed) for tight grasps on small/thin objects or after a missed grasp (contact: false)."""

_LOCATE_SEVERAL_V1_2_4 = f"""Several points: list up to {LOCATE_MAX_PAIRS} pairs of marks in points (each pair the same
physical point in two cameras, measured as above). Returns points: one result per
pair, in order, each with valid, point and, when needed, reason or suggestion.

Outline (optional, with two or more pairs on ONE object): add "outline": true and mark
the two ends of a long object, or three or four corners of its flat top face. When
every pair is valid and the points lie within {_fmt(OUTLINE_MAX_HEIGHT_SPREAD_M)} m in height, the result adds
outline: center [x, y, z] (z: the top face), long_axis_yaw (radians), length_m and,
from three or four corners, width_m (three corners are completed to a rectangle).
Otherwise outline_error says why. Two corners of one edge give that edge's direction,
not the object's long axis.

The point lies on a visible surface. It is not the centre of the object and it is not
a grasp pose. Never estimate coordinates from an image by eye."""

LOCATE_DESCRIPTION = f"{_LOCATE_CORE}\n\n{_LOCATE_SEVERAL_V1_2_4}"
LOCATE_SINGLE_VIEW_DESCRIPTION = (
    f"{_LOCATE_CORE}\n\n{_LOCATE_ONE_CAMERA_V1_2_4}\n\n{_LOCATE_SEVERAL_V1_2_4}"
)

MOVE_DESCRIPTION = f"""Move one or both grippers to absolute target poses. The motion is a straight-line
interpolation with no collision avoidance.

Call: {{"targets": [{{"arm": "left", "pose": [-0.34, -0.10, 0.94, 0, 1.5708, 1.1]}}],
       "profile": "approach"}}
- pose is [x, y, z, roll, pitch, yaw] of the grasp site in the world frame: metres,
  and fixed-axis XYZ angles in radians, R = Rz(yaw) Ry(pitch) Rx(roll). All six
  numbers are required.
- To move without turning, copy roll, pitch, yaw from the arm's current pose. To turn
  in place, copy x, y, z.
- pitch = 1.5708 points the fingers straight down. yaw then turns the gripper about
  the vertical axis.
- profile "approach" (default): steps of up to {_fmt(_A["step_m"])} m and {_fmt(_A["step_rad"])} rad, then steps of
  {_fmt(_P["step_m"])} m and {_fmt(_P["step_rad"])} rad for the last {_A_SLOW_M} m and {_A_SLOW_RAD} rad; arrives within {_fmt(_P["tol_m"])} m and
  {_fmt(_P["tol_rad"])} rad. Use it for every motion, including the last centimetres before contact.
- profile "precision": steps of up to {_fmt(_P["step_m"])} m the whole way, same arrival. Only for a
  motion that is in contact or near it along its whole path, such as a push.
- Two targets in one call move both arms at the same time. An arm that is not listed
  holds still. Grippers keep their current open or closed command.
- max_steps: optional, 1 to {MOVE_DISTANCE_MAX_STEPS}. By default the budget follows the distance and the
  turn ({_fmt(MOVE_BUDGET_FACTOR)} times the steps the profile needs, plus {STALL_WINDOW}); max_steps lowers it.

Returns for each listed arm: pose_reached, pose (measured), position_error_m,
orientation_error_rad; and for the call: steps_used, stop_reason.
- "reached": every listed arm arrived. After a release, a move of that arm whose target is
  behind the fingertips and to the side first backs straight out along the gripper axis
  (at most {_fmt(DEPART_M)} m, departed_m in the result) so the open fingers do not sweep what
  they let go; then it moves to the target. An arm that stopped within its predicted reach
  limit for that pose (as close as the arm gets there) also counts as arrived: it has
  at_reach_limit true and position_error_m says how far off it is.
- "max_steps": the budget ran out first. If the error got smaller, the same target
  can be sent again.
- "stalled": the arm stopped making progress. This does not prove contact and does
  not say what is in the way.
- "unreachable": no joint solution for this pose, and nothing moved.
- "episode_ended": the episode is over.

pose_reached means the gripper is at the pose. It does not mean that it touches or
holds anything."""

GRASP_DESCRIPTION = f"""Close the gripper of one or both arms. The arms do not move.

Call: {{"arms": ["left"]}}. The fingers close until they stop moving (stop_reason
"settled" after two steady steps, at least {GRIPPER_MIN_STEPS} control steps). Optional steps: the most control steps to use,
1 to {GRIPPER_MAX_STEPS} (default {GRIPPER_DEFAULT_STEPS}); stop_reason "completed" when they ran out.

Returns for each arm:
- opening_m: the measured gap after closing.
- contact: true when the fingers stopped more than {_CONTACT_MM} mm apart, so something is
  between them. false when they closed to {_CONTACT_MM} mm or less: either nothing was
  grasped, or the object is thinner than that (cloth, paper, a thin sheet). Only a
  short lift tells these apart.

contact = true does not prove a secure grasp. Only a short lift in which the object
leaves its support together with the gripper does."""

RELEASE_DESCRIPTION = f"""Open the gripper of one or both arms. The arms do not move.

Call: {{"arms": ["left"]}}. Optional opening_m (0 to {_fmt(GRIPPER_MAX_OPENING_M)}) opens only that far, for
tight places; omit it to open fully. The fingers open until they reach that opening or stop
moving (stop_reason "settled", at least {RELEASE_MIN_STEPS} control steps, the time a
released object needs to land). Optional steps: the most
control steps to use, 1 to {GRIPPER_MAX_STEPS} (default {GRIPPER_DEFAULT_STEPS}); stop_reason "completed" when they ran out.

Returns for each arm: opening_m, the measured gap after opening.

An open gripper does not prove that the object stayed where it was put."""

WAIT_DESCRIPTION = f"""Let time pass. The robot holds still for a number of control steps while the scene
keeps moving. The steps count against the episode's step limit, so it is only for
something that is still moving or settling.

Call: {{"steps": 20}}. 1 to {WAIT_MAX_STEPS} control steps.

Returns the head image after waiting, steps_used and stop_reason."""

FINISH_DESCRIPTION = """End the episode.

When to use: only after every requirement in the task description is confirmed by
current observations, the grippers are open and each arm is back at its home_pose.
Difficulty, partial completion and failed attempts are not reasons to finish.

Call: {"status": "success", "summary": "<the observations that confirm completion>"}.
status is "success", "failure" or "stuck".

The environment decides the official outcome. This call does not change it and
returns no result."""

VLA_ACT_GATED_DESCRIPTION = f"""Let the learned visuomotor policy (VLA) drive both arms for a bounded number of
control steps. It sees the current camera images and robot state, follows a language
instruction and re-plans from new images every few steps.

When to use: ONLY for continuous non-pick-and-place tasks such as pushing, pressing,
or manipulating soft, deformable material (cloth, fabric, flexible sheets) where the
whole task runs better as continuous closed-loop motion from images. Do NOT use
vla_act for rigid pick-and-place, sorting, stacking, or covering rigid objects — even
after an unreachable move or missed grasp, recover with locate, move, grasp and
release.

Call: {{"max_actions": {VLA_DEFAULT_ACTIONS}}}
- The policy always gets the task's own short instruction (you do not see it).
- max_actions: 1 to {VLA_MAX_ACTIONS} control steps (default {VLA_DEFAULT_ACTIONS}).

Returns: steps_used, stop_reason, the measured arm state (pose, opening_m) after the
call, and current images of all three cameras.
- "max_actions": this call's steps were used up. It says nothing about progress.
- "no_steps_left": the episode's control steps ran out.
- "episode_ended": the episode is over.
- "timeout": the time ran out.
- "holding": the policy closed holding_arm's gripper and raised that hand at least {round(VLA_HOLD_LIFT_M * 100)} cm
  since; check its wrist image for what it holds. Later moves keep the policy's grip.
- "no_motion": both hands moved less than 1 cm for {VLA_STALL_SEGMENTS * VLA_HOLD_CHECK_ACTIONS} steps; check the images to see whether the task is done, the policy paused between phases (call vla_act again), or an arm is stuck.

The policy may move either arm, open or close either gripper, and push or drop
objects. It does not know your plan and does not report what it achieved: look at
the images and measure with locate before you continue. In later move calls each
gripper keeps the open or closed command the policy left it with."""

_V1_SOURCE = "AlphaApollo RoboDojo default toolset v1"
_ARM = {"type": "string", "enum": list(ARMS)}
_ARMS = {"type": "array", "items": _ARM, "minItems": 1, "maxItems": 2}
_POSE = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6}


def _schema(properties: Mapping[str, Any], required: Sequence[str] = ()) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": dict(properties),
        "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    return schema


def _locate_parameters(*, min_items: int) -> dict[str, Any]:
    return _schema(
        {
            "points": {
                "type": "array",
                "minItems": min_items,
                "maxItems": 2 * LOCATE_MAX_PAIRS,
                "items": _schema(
                    {
                        "camera": {"type": "string", "enum": list(CAMERAS)},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    ("camera", "x", "y"),
                ),
            },
            "outline": {"type": "boolean"},
        },
        ("points",),
    )


TOOL_SPECS = (
    ToolSpec(
        tool_id="observe",
        description=OBSERVE_DESCRIPTION,
        parameters=_schema(
            {
                "cameras": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(CAMERAS)},
                    "minItems": 1,
                    "maxItems": 3,
                }
            }
        ),
        source=_V1_SOURCE,
    ),
    ToolSpec(
        tool_id="locate",
        description=LOCATE_DESCRIPTION,
        parameters=_locate_parameters(min_items=2),
        source=_V1_SOURCE,
    ),
    ToolSpec(
        tool_id="move",
        description=MOVE_DESCRIPTION,
        parameters=_schema(
            {
                "targets": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 2,
                    "items": _schema({"arm": _ARM, "pose": _POSE}, ("arm", "pose")),
                },
                "profile": {"type": "string", "enum": list(PROFILES)},
                "max_steps": {"type": "integer"},
            },
            ("targets",),
        ),
        source=_V1_SOURCE,
    ),
    ToolSpec(
        tool_id="grasp",
        description=GRASP_DESCRIPTION,
        parameters=_schema({"arms": _ARMS, "steps": {"type": "integer"}}, ("arms",)),
        source=_V1_SOURCE,
    ),
    ToolSpec(
        tool_id="release",
        description=RELEASE_DESCRIPTION,
        parameters=_schema(
            {"arms": _ARMS, "opening_m": {"type": "number"}, "steps": {"type": "integer"}},
            ("arms",),
        ),
        source=_V1_SOURCE,
    ),
    ToolSpec(
        tool_id="wait",
        description=WAIT_DESCRIPTION,
        parameters=_schema({"steps": {"type": "integer"}}, ("steps",)),
        source=_V1_SOURCE,
    ),
)
FINISH_SPEC = ToolSpec(
    tool_id="finish",
    description=FINISH_DESCRIPTION,
    parameters=_schema(
        {
            "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
            "summary": {"type": "string"},
        },
        ("status", "summary"),
    ),
    source=_V1_SOURCE,
    adaptations=("Handled by RobotEnvironment, not by a model provider.",),
)
SPECS_BY_ID = {spec.tool_id: spec for spec in (*TOOL_SPECS, FINISH_SPEC)}

VLA_ACT_GATED_SPEC = ToolSpec(
    tool_id=VLA_TOOL_ID,
    description=VLA_ACT_GATED_DESCRIPTION,
    parameters=_schema({"max_actions": {"type": "integer"}}),
    source=_V1_SOURCE,
)
_LOCATE_V1_2_4_SINGLE_VIEW_SPEC = ToolSpec(
    tool_id="locate",
    description=LOCATE_SINGLE_VIEW_DESCRIPTION,
    parameters=_locate_parameters(min_items=1),
    source=_V1_SOURCE,
)

SPECS_BY_TOOLSET: dict[str, dict[str, ToolSpec]] = {
    TOOLSET_V1_2_4_ID: SPECS_BY_ID,
    TOOLSET_V1_2_4_PROGRAMS_ID: SPECS_BY_ID,
    TOOLSET_GENERAL_V1_2_4_ID: SPECS_BY_ID,
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: {**SPECS_BY_ID, VLA_TOOL_ID: VLA_ACT_GATED_SPEC},
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: {
        **SPECS_BY_ID,
        "locate": _LOCATE_V1_2_4_SINGLE_VIEW_SPEC,
    },
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: {
        **SPECS_BY_ID,
        "locate": _LOCATE_V1_2_4_SINGLE_VIEW_SPEC,
        VLA_TOOL_ID: VLA_ACT_GATED_SPEC,
    },
}

# ---------------------------------------------------------------------------
# System prompts (identical for every task; built from the grant, never from a config)
# ---------------------------------------------------------------------------

TASK_PREFIX = "Task (official description):\n"

_V1_OPENING = {
    True: """You control one RoboDojo episode with a dual-arm ARX X5 robot at a table. You act
through the robot tools, and you have a workspace in which you can write and run
programs that call the same robot operations. Complete the task given by the user.
Be concise in your responses.""",
    False: """You control one RoboDojo episode with a dual-arm ARX X5 robot at a table. Act only
through the tools. Complete the task given by the user. Be concise in your responses.""",
}

_V1_ROBOT_AND_SCENE = f"""## Robot and scene
- World frame, metres: +x is the robot's right, +y is forward away from the robot,
  +z is up.
- Each arm is controlled at its grasp site, the midpoint between the two finger
  pads. A pose is [x, y, z, roll, pitch, yaw] of that site; the move tool defines
  the angle convention. The site's local +x points toward the fingertips and the
  fingers close along its local y.
- The initial orientation points the fingers forward. It is not a top-down grasp:
  pitch = 1.5708 points the fingers straight down.
- The left arm base is at x = {ARM_BASE_X_M["left"]:+.2f} and the right arm base at x = {ARM_BASE_X_M["right"]:+.2f}. Prefer
  the arm on the same side as the target.
- The gripper opens to {_fmt(GRIPPER_MAX_OPENING_M)} m.
- Cameras: head is fixed and looks down at the table from the robot's side.
  left_wrist and right_wrist move with their arms. Images are {IMAGE_WIDTH}x{IMAGE_HEIGHT}.
- Images from earlier turns may remain in your context. Each one shows the scene
  at the moment it was taken; after any action only the newest images are current."""

_V1_EVIDENCE = {
    True: """## Work from evidence
- A tool call or a program that ran is not a physical effect. Read stop_reason and
  the measured numbers, and look at the newest images, before the next action that
  depends on it.""",
    False: """## Work from evidence
- A tool call that ran is not a physical effect. Read stop_reason and the measured
  numbers, and look at the newest images, before the next action that depends on it.""",
}
_V1_EVIDENCE_RULES = """- Reaching a pose is not contact. Contact is not a secure grasp. Confirm a grasp by
  a short lift: the object must leave its support and follow the gripper.
- Do not estimate metric coordinates from an image by eye. Measure with locate.
- A measured point stays usable while the object and its support have not moved.
  After a slip, a push or a release, measure again.
- When the same check fails twice, question what you assumed (which object, which
  point, which arm) before you measure the same thing again."""
# With a workspace the record stays in workspace scripts/notes; without one it stays in replies.
_V1_RECORD = """- Keep a short record as you go: each object, where it must end up, whether that is
  confirmed, and the last measured positions."""

_V1_LOCATE = {
    True: """## Locate
- Locate the points that the next steps need, for example every object that one
  program will handle. Do not map objects you will not touch soon.""",
    False: """## Locate
- Locate the points that the next steps need. Do not map objects you will not touch
  soon.""",
}
_V1_LOCATE_RULES = """- A wrist camera sees only what is near its gripper. If the feature is not visible
  or too small in a wrist image, move a free arm for a clearer view and observe
  again."""

_V1_1_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed.
- Use write only for new files or complete rewrites.
- Use edit for targeted changes. Batch changes to one file in a single call.
- Use bash for file operations like ls, grep and find, and to run a program:
  python scripts/<name>.py. Files cannot be executed directly.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same arguments and the same results as the tools of
  the same names. Every call uses control steps and time exactly as the tool does.
  Run `python -c "import robot; help(robot)"` once to see the interface and its
  geometry helpers.
- A program sees numbers, not images. When it ends you receive what it printed
  and the newest camera images.
- Write a program only for three or more robot operations whose targets all come
  from locate results you already have, for example the same pick and place for
  several measured objects. For one or two operations, call the tools directly; a
  program costs a turn like a tool call. Never put coordinates estimated from an
  image, or a search over guessed positions, into a program. Results are the same
  dicts as the tool results, for example r["stop_reason"] and
  r["arms"]["left"]["contact"]. A program is stopped after the first grasp without
  contact or the first move that ends unreachable or stalled more than 1.5 cm from
  its target; then look at the images and measure again before you continue.
- Call the tools directly when you must look at the images before you can decide
  the next step."""

_V1_SKILLS = """## Skills
Skills are task-independent procedures with scripts that you can run or adapt.
Read a skill's SKILL.md before you use it for the first time."""

_V1_SKILLS_INLINE = """## Skills
Follow each skill below in your bash heredoc programs whenever its trigger applies
(already on PYTHONPATH). Keep P1's batched bash style: when the place target is known,
append carry, place, release, and retreat right after the lift check in the same
heredoc (or run carry + place + release + retreat as one bash heredoc instead of single
move/release turns)."""

_V1_2_1_PICK = """## Pick, carry, place
1. Open the gripper. Move above the object, about 0.10 m higher than the grasp
   height. Turn to the grasp orientation while still above the object, not during
   the descent.
2. Descend to the grasp height. Check that both fingers have room.
3. grasp. If contact is false and the images show the object between the fingers,
   lift 0.03 m and check whether it follows before you decide. If it does not
   follow, or nothing is between the fingers, release, locate again and correct
   the pose.
4. Lift 0.03 to 0.05 m and confirm that the object follows.
5. Carry at a height that clears everything on the table, including the other arm.
   The whole gripper and forearm need clearance, not only the grasp site.
6. Move above the destination, descend, release, then lift clear. Confirm that the
   object stayed in place.
Build the grasp pose from a located point yourself: the height to hold the object
at, and a yaw that closes the fingers across its narrow side. Pushing, pressing and
folding do not follow these steps. Choose the motion the task asks for."""

# Programs toolsets on v1.2.4 (V1_2_4_PROGRAMS_TOOLSET_IDS; P1 is the default since 11-26).
_V1_2_4_PROGRAMS_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed. Use write only for new files or
  complete rewrites. Use edit for targeted changes.
- Use bash for file operations like ls, grep and find, and to run programs. Run a
  short program in the same call, without a file:
    python - <<'EOF'
    from robot import move, grasp
    ...
    EOF
  Save a program under scripts/ only when you will run it again.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same keyword arguments as the tools of the same names.
  Each returns the tool's result as a dict, for example r["stop_reason"],
  r["arms"]["left"]["pose"], r["arms"]["left"]["opening_m"] and, after grasp,
  r["arms"]["left"]["contact"]. The module also has above(point, height),
  distance(a, b) and top_down_pose(point, yaw). numpy and scipy are installed.
  Every call uses control steps and time exactly as the tool does.
- A program sees numbers, not images. When it returns you get what it printed and
  the newest camera images, so the end of a program is a point where you look.
- One of your turns takes far longer than one robot operation. When the next three
  or more operations are fixed by points you have already measured, run them as
  one program instead of calling them one by one, also for a single object. End
  the program where you need to look: for a pick and place, one program for open,
  approach, descend, grasp and the short lift; after you have seen the object
  follow, one program for carry, descend, release and lift clear.
- In a program, check each result the next operation depends on and stop with a
  printed reason as soon as one is not what you planned. Never put coordinates
  estimated from an image into a program. A program is stopped after the first
  grasp without contact or the first move that ends unreachable or stalled more
  than 1.5 cm from its target; then look at the images and measure again.
- Call the tools directly when the next step depends on what you will see."""

_V1_2_4_PROGRAMS_PICK = """## Pick, carry, place
1. Open the gripper. Move above the object, about 0.10 m higher than the grasp
   height. Turn to the grasp orientation while still above the object, not during
   the descent.
2. Descend to the grasp height. Check that both fingers have room.
3. grasp. If contact is false and the images show the object between the fingers,
   lift 0.03 m and check whether it follows before you decide. If it does not
   follow, or nothing is between the fingers, release, locate again and correct
   the pose.
4. Lift 0.03 to 0.05 m and confirm that the object follows.
5. Carry at a height that clears everything on the table, including the other arm.
   The whole gripper and forearm need clearance, not only the grasp site.
6. Move above the destination, descend, release, then lift clear. Confirm that the
   object stayed in place.
Steps 1 to 4 fit one program and steps 5 and 6 another (see Workspace and programs).
Build the grasp pose from a located point yourself: the height to hold the object
at, and a yaw that closes the fingers across its narrow side. Pushing, pressing and
folding do not follow these steps. Choose the motion the task asks for."""

# General baselines' "Workspace and programs" (TOOLSET_GENERAL_V1_2_4_ID).
_GENERAL_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed. Use write only for new files or
  complete rewrites. Use edit for targeted changes.
- Use bash for file operations like ls, grep and find, and to run programs. Run a
  short program in the same call, without a file:
    python - <<'EOF'
    from robot import move, grasp
    ...
    EOF
  Save a program under scripts/ only when you will run it again.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same keyword arguments as the tools of the same names.
  Each returns the tool's result as a dict, for example r["stop_reason"],
  r["arms"]["left"]["pose"], r["arms"]["left"]["opening_m"] and, after grasp,
  r["arms"]["left"]["contact"]. The module also has above(point, height),
  distance(a, b) and top_down_pose(point, yaw). numpy and scipy are installed.
  Every call uses control steps and time exactly as the tool does.
- A program sees numbers, not images. When it returns you get what it printed and
  the newest camera images.
- A program is stopped after the first grasp without contact or the first move that
  ends unreachable or stalled more than 1.5 cm from its target."""

_VLA_LINES_GATED = """For continuous non-pick-and-place tasks (such as pushing, pressing or folding soft,
deformable material), delegate the task to vla_act from the initial state in
consecutive calls (max_actions: 100) and inspect the images after each call; do not
mix manual move/grasp on deformable material unless finishing or clearing. For rigid
pick-and-place tasks, do not call vla_act — stay on locate, move, grasp and release."""

_V1_RECOVER = """## Recover
- After "stalled" or "unreachable", do not push to a lower target and do not repeat
  the call. Move back to clear space, observe, and change the approach, the
  orientation or the arm.
- Never repeat an action that just failed without changing something."""

_V1_FINISH = """## Finish
- When the task is done and no further contact is needed, open the grippers and
  return each arm you used to its home_pose along a clear route. Check that both
  arms are clear of the result.
- Call finish only after every requirement is confirmed by current observations.
- Keep working until then, or until the steps or the time run out. Difficulty,
  partial completion and repeated failures are not reasons to stop: change the
  grasp, the route or the arm, or work on another object first. Do not spend steps
  on actions that change nothing."""

# Where the episode workspace mounts the read-only skills (relative to /workspace).
SKILLS_DIRECTORY = "skills"
_SKILL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class InlineSkill:
    """One skill rendered inline inside the ``## Skills`` system-prompt section."""

    name: str
    description: str
    content: str


SkillSpec = tuple[str, str] | InlineSkill


def normalize_skills(
    skills: Sequence[SkillSpec] | None,
) -> tuple[SkillSpec, ...]:
    """Validated pull ``(name, description)`` pairs or ``InlineSkill`` cards, in order."""

    entries: list[SkillSpec] = []
    inline_flags: set[bool] = set()
    for entry in skills or ():
        if isinstance(entry, InlineSkill):
            inline_flags.add(True)
            name, description, content = entry.name, entry.description, entry.content
            if not isinstance(name, str) or not _SKILL_NAME.fullmatch(name):
                raise ValueError(f"skill name {name!r} must be letters, digits, '_' or '-'")
            if (
                not isinstance(description, str)
                or not description.strip()
                or description != description.strip()
                or "\n" in description
                or "\r" in description
            ):
                raise ValueError(f"skill {name!r} needs a one-line description without padding")
            if (
                not isinstance(content, str)
                or not content.strip()
                or content != content.strip()
                or "\r" in content
                or content.startswith("## ")
                or "\n## " in content
            ):
                raise ValueError(
                    f"inline skill {name!r} needs non-empty content without H2 headings or padding"
                )
            entries.append(entry)
            continue
        inline_flags.add(False)
        if isinstance(entry, (str, bytes)) or len(entry) != 2:
            raise ValueError("each skill must be a (name, description) pair")
        name, description = entry
        if not isinstance(name, str) or not _SKILL_NAME.fullmatch(name):
            raise ValueError(f"skill name {name!r} must be letters, digits, '_' or '-'")
        if (
            not isinstance(description, str)
            or not description.strip()
            or description != description.strip()
            or "\n" in description
            or "\r" in description
        ):
            raise ValueError(f"skill {name!r} needs a one-line description without padding")
        entries.append((name, description))
    if len(inline_flags) > 1:
        raise ValueError("cannot mix pull and inline skills in one prompt")
    names = [entry.name if isinstance(entry, InlineSkill) else entry[0] for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError("skill names must be unique")
    return tuple(entries)


def skills_text(skills: Sequence[SkillSpec]) -> str:
    """Prompt body for pull skills (one index line each) or inline skill cards."""

    normalized = normalize_skills(skills)
    if not normalized:
        return ""
    if isinstance(normalized[0], InlineSkill):
        return "\n\n".join(
            f"### {entry.name}\n{entry.content}"
            for entry in normalized
            if isinstance(entry, InlineSkill)
        )
    return "\n".join(
        f"- {name} ({SKILLS_DIRECTORY}/{name}/SKILL.md): {description}"
        for name, description in normalized  # type: ignore[misc]
    )


def build_system_prompt_v1_2_1(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The v1.2.4 control system prompt."""

    return _build_prompt(_V1_1_WORKSPACE, skills, general_tools, pick=_V1_2_1_PICK)


def build_system_prompt_v1_2_4_programs(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
    vla: bool | str = False,
) -> str:
    """The P1 programs system prompt (and its composed VLA / single-view variants).

    Without the general tools there are no programs, so the prompt uses v1.2.4's
    pick steps (plus the vla_act lines when ``vla`` is set).
    """

    if general_tools is False:
        return _build_prompt(_V1_1_WORKSPACE, skills, False, vla=vla, pick=_V1_2_1_PICK)
    return _build_prompt(
        _V1_2_4_PROGRAMS_WORKSPACE,
        skills,
        general_tools,
        vla=vla,
        pick=_V1_2_4_PROGRAMS_PICK,
    )


def build_system_prompt_general(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The prompt of the general baselines (``TOOLSET_GENERAL_V1_2_4_ID``).

    P1's prompt for this grant without the method's workflow: no "Pick, carry, place"
    section, and with the general tools _GENERAL_WORKSPACE instead of P1's "Workspace and
    programs". Every other section is P1's, word for word. The baselines have no skills.
    """

    if skills:
        raise ValueError(f"toolset {TOOLSET_GENERAL_V1_2_4_ID!r} has no skills")
    return _build_prompt(_GENERAL_WORKSPACE, None, general_tools, pick=None)


def _vla_lines(toolset: str) -> str | bool:
    return _VLA_LINES_GATED if toolset in VLA_TOOLSET_IDS else False


def _build_prompt(
    workspace: str,
    skills: Sequence[SkillSpec] | None,
    general_tools: bool,
    *,
    vla: bool | str = False,
    pick: str | None = _V1_2_1_PICK,
) -> str:
    if type(general_tools) is not bool:
        raise TypeError("general_tools must be a boolean")
    if isinstance(vla, str):
        if not vla.strip() or vla != vla.strip():
            raise ValueError("vla lines must be non-empty without padding")
        vla_text = vla
    elif type(vla) is bool:
        vla_text = _VLA_LINES_GATED if vla else ""
    else:
        raise TypeError("vla must be a boolean or a non-empty string")
    normalized = normalize_skills(skills)
    listed = skills_text(normalized)
    if listed and not general_tools:
        raise ValueError("skills are read and run with the general tools; grant them too")
    sections = [
        _V1_OPENING[general_tools],
        _V1_ROBOT_AND_SCENE,
        "\n".join(
            [_V1_EVIDENCE[general_tools], _V1_EVIDENCE_RULES]
            + ([] if general_tools else [_V1_RECORD])
        ),
        f"{_V1_LOCATE[general_tools]}\n{_V1_LOCATE_RULES}",
    ]
    if general_tools:
        sections.append(workspace)
    if listed:
        if isinstance(normalized[0], InlineSkill):
            sections.append(f"{_V1_SKILLS_INLINE}\n\n{listed}")
        else:
            sections.append(f"{_V1_SKILLS}\n{listed}")
    if pick is not None:
        sections.append(f"{pick}\n{vla_text}" if vla_text else pick)
    sections += [_V1_RECOVER, _V1_FINISH]
    return "\n\n".join(sections)


def system_prompt(
    toolset: str,
    *,
    general_tools: bool = True,
    skills: Sequence[SkillSpec] | None = None,
) -> str:
    """The system prompt of one toolset under one grant."""

    if toolset == TOOLSET_GENERAL_V1_2_4_ID:
        return build_system_prompt_general(skills, general_tools=general_tools)
    if toolset in V1_2_4_PROGRAMS_TOOLSET_IDS:
        return build_system_prompt_v1_2_4_programs(
            skills,
            general_tools=general_tools,
            vla=_vla_lines(toolset),
        )
    if toolset == TOOLSET_V1_2_4_ID:
        return build_system_prompt_v1_2_1(skills, general_tools=general_tools)
    raise KeyError(toolset)


_SKILLS_SECTION = re.compile(re.escape(_V1_SKILLS) + r"(?:\n- [^\n]+)+\n\n")
_INLINE_SKILLS_SECTION = re.compile(
    re.escape(_V1_SKILLS_INLINE)
    + r"\n\n### [^\n]+(?:(?!\n## )[\s\S])*\n\n(?=## Pick, carry, place)"
)


def is_system_prompt(toolset: str, text: str) -> bool:
    """Whether ``text`` is a prompt this module builds for ``toolset``.

    A session takes the prompt from the caller that knows the grant, never from a
    configuration; this check is how it refuses any other text.
    """

    if toolset == TOOLSET_GENERAL_V1_2_4_ID:
        build = build_system_prompt_general
    elif toolset in V1_2_4_PROGRAMS_TOOLSET_IDS:
        build = partial(build_system_prompt_v1_2_4_programs, vla=_vla_lines(toolset))
    elif toolset == TOOLSET_V1_2_4_ID:
        build = build_system_prompt_v1_2_1
    else:
        raise KeyError(toolset)
    if text == build(general_tools=False):
        return True
    base = build()
    if toolset == TOOLSET_GENERAL_V1_2_4_ID:
        return text == base
    # Any pull or inline skill list is accepted: the skills live outside this module.
    if _SKILLS_SECTION.sub("", text, count=1) == base:
        return True
    return _INLINE_SKILLS_SECTION.sub("", text, count=1) == base


def validate_general_tool_ids(
    tool_ids: Sequence[str], toolset: str, *, available: Sequence[str]
) -> tuple[str, ...]:
    """The general tools a grant carries: all of ``GENERAL_TOOL_IDS`` or none.

    ``tool_ids`` is the whole runtime grant and ``available`` the tools the episode
    workspace of this build serves. The prompt names every general tool, so a
    partial grant, or one the workspace cannot serve, is refused by name.
    """

    if toolset not in TOOLSET_IDS:
        raise ValueError(f"toolset {toolset!r} does not own general tools")
    selected = set(tool_ids)
    ungranted = [tool_id for tool_id in UNGRANTED_GENERAL_TOOL_IDS if tool_id in selected]
    if ungranted:
        raise ValueError(
            f"toolset {toolset!r} does not grant {ungranted}: bash runs these commands"
        )
    if not selected & set(GENERAL_TOOL_IDS):
        return ()
    unavailable = [tool_id for tool_id in GENERAL_TOOL_IDS if tool_id not in set(available)]
    if unavailable:
        raise ValueError(
            f"toolset {toolset!r} needs the workspace tools {unavailable}, which the episode "
            f"workspace of this build does not provide (it serves {list(available)})"
        )
    missing = [tool_id for tool_id in GENERAL_TOOL_IDS if tool_id not in selected]
    if missing:
        raise ValueError(
            f"toolset {toolset!r} grants all of {list(GENERAL_TOOL_IDS)} or none of them; "
            f"missing {missing}"
        )
    return GENERAL_TOOL_IDS


def task_message(official_description: str) -> str:
    """The one user message: the official Detail Description, unmodified."""

    if not isinstance(official_description, str) or not official_description.strip():
        raise ValueError("the official task description must be a non-empty string")
    return TASK_PREFIX + official_description


def validate_tool_ids(
    tool_ids: Sequence[str], toolset: str = DEFAULT_TOOLSET_ID
) -> tuple[str, ...]:
    selected = tuple(tool_ids)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("the default toolset grant must be a non-empty list without duplicates")
    allowed = TOOL_IDS_BY_TOOLSET[toolset]
    unknown = sorted(set(selected) - set(allowed))
    if unknown:
        raise ValueError(f"the default toolset has no tools {unknown}; choose from {list(allowed)}")
    missing = [
        tool_id for tool_id in REQUIRED_TOOL_IDS_BY_TOOLSET[toolset] if tool_id not in selected
    ]
    if missing:
        raise ValueError(f"toolset {toolset!r} needs the tools {missing} in its grant")
    return selected


def toolset_identity(
    toolset: str = DEFAULT_TOOLSET_ID,
    *,
    general_tools: bool = True,
    skills: Sequence[SkillSpec] | None = None,
) -> dict[str, Any]:
    """Method identity: the exact descriptions, prompt, grant and version a run used."""

    import hashlib

    texts = {tool_id: spec.description for tool_id, spec in SPECS_BY_TOOLSET[toolset].items()}
    prompt = system_prompt(toolset, general_tools=general_tools, skills=skills)
    granted = list(GENERAL_TOOL_IDS) if general_tools else []
    normalized = normalize_skills(skills)
    listed = [
        {
            "mode": "inline",
            "name": entry.name,
            "description": entry.description,
            "content": entry.content,
        }
        if isinstance(entry, InlineSkill)
        else list(entry)
        for entry in normalized
    ]
    skill_names = [
        entry.name if isinstance(entry, InlineSkill) else entry[0] for entry in normalized
    ]
    version = V1_2_1_VERSION_BY_TOOLSET[toolset]
    content = {
        "tools": texts,
        "system_prompt": prompt,
        "general_tools": granted,
        "skills": listed,
        "version": version,
    }
    blob = json.dumps(content, sort_keys=True)
    return {
        "toolset": toolset,
        "version": version,
        "sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "general_tools": granted,
        "skills": skill_names,
    }


# ---------------------------------------------------------------------------
# Pose conventions
# ---------------------------------------------------------------------------


def _euler(rotation: Rotation) -> list[float]:
    """[roll, pitch, yaw] with R = Rz(yaw) Ry(pitch) Rx(roll).

    Near pitch = +-90 degrees the three angles are ill-conditioned: a tilt of a
    fraction of a degree swings roll and yaw together by large amounts, which
    reads as a large turn. When the fingers point within VERTICAL_SNAP_RAD of
    straight down or up (inside move's orientation tolerance), report the
    vertical pose exactly: roll = 0, pitch = +-90 degrees, and yaw = the heading
    of the closing direction, so yaw alone carries the turn about the vertical.
    """

    matrix = rotation.as_matrix()
    if abs(matrix[2, 0]) >= math.cos(VERTICAL_SNAP_RAD):
        pitch = math.copysign(math.pi / 2, -matrix[2, 0])
        return [0.0, pitch, math.atan2(-matrix[0, 1], matrix[1, 1])]
    pitch = math.asin(max(-1.0, min(1.0, -matrix[2, 0])))
    roll = math.atan2(matrix[2, 1], matrix[2, 2])
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return [roll, pitch, yaw]


def site_pose(position: Sequence[float], quaternion_xyzw: Sequence[float]) -> list[float]:
    """Grasp-site pose [x, y, z, roll, pitch, yaw] from the measured link6 pose."""

    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=float))
    site = np.asarray(position, dtype=float) + rotation.apply(GRASP_SITE_LOCAL_M)
    return [*map(float, site), *_euler(rotation)]


def site_rotation(pose: Sequence[float]) -> Rotation:
    from scipy.spatial.transform import Rotation

    roll, pitch, yaw = (float(v) for v in pose[3:6])
    return Rotation.from_euler("xyz", [roll, pitch, yaw])


def link_target(site_position: Sequence[float], rotation: Rotation) -> tuple[list, list]:
    """Link6 position and xyzw quaternion that put the grasp site at a pose."""

    position = np.asarray(site_position, dtype=float) - rotation.apply(GRASP_SITE_LOCAL_M)
    return position.tolist(), rotation.as_quat().tolist()


def _rounded(values: Sequence[float], digits: int = 3) -> list[float]:
    return [round(float(v), digits) + 0.0 for v in values]


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


def _profile_steps(distance: float, step: float, near_step: float | None) -> int:
    """Steps to cover ``distance``; with ``near_step`` the last zone uses that step (M2)."""

    def count(length: float, size: float) -> int:
        return math.ceil(length / size - 1e-9)  # 0.15 / 0.05 is three steps, not four

    if near_step is None:
        return count(max(0.0, distance), step)
    zone = MOVE_SLOW_ZONE_STEPS * near_step
    far = max(0.0, distance - zone)
    return count(far, step) + count(min(max(0.0, distance), zone), near_step)


def _slowdown_step(remaining: float, step: float, near_step: float) -> float:
    """M2: the step for ``remaining`` (a distance or an angle) with the slow zone."""

    outside = remaining - MOVE_SLOW_ZONE_STEPS * near_step
    if outside <= 1e-9:
        return near_step
    return max(near_step, min(step, outside))


def move_budget(
    errors: Iterable[tuple[float, float]], profile: Mapping[str, float], *, slowdown: bool
) -> int:
    """M1: control steps for a move whose arms start (position, angle) errors away.

    MOVE_BUDGET_FACTOR times the steps the profile needs for the larger of the distance
    and the turn of any arm, plus STALL_WINDOW, at most MOVE_DISTANCE_MAX_STEPS.
    """

    near = PROFILES["precision"] if slowdown else None
    needed = 0
    for position_error, angle_error in errors:
        needed = max(
            needed,
            _profile_steps(position_error, profile["step_m"], near and near["step_m"]),
            _profile_steps(angle_error, profile["step_rad"], near and near["step_rad"]),
        )
    return min(MOVE_DISTANCE_MAX_STEPS, MOVE_BUDGET_FACTOR * needed + STALL_WINDOW)


class ToolsetResponse(ToolResponse):
    """A model-visible receipt plus the images that go with it.

    ``public_receipt`` is the only tool text the model receives. ``cameras``
    names the current camera images to attach; ``annotated`` carries
    (label, PNG bytes) images drawn by the tool (locate marks) instead.
    """

    __slots__ = ("annotated", "cameras", "public_receipt")

    def __init__(
        self,
        request: ToolRequest,
        receipt: Mapping[str, Any],
        *,
        failed: bool = False,
        cameras: Sequence[str] = (),
        annotated: Sequence[tuple[str, bytes]] = (),
        private_error: str = "",
    ):
        super().__init__(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(receipt, sort_keys=True),
            exit_code=int(failed),
            stdout_format="json",
            stderr=private_error,
        )
        object.__setattr__(self, "public_receipt", json.loads(json.dumps(receipt)))
        object.__setattr__(self, "cameras", tuple(cameras))
        object.__setattr__(self, "annotated", tuple(annotated))


class _ModelError(ValueError):
    """A correctable mistake in the call: reported to the model, nothing moved."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class _EpisodeEnded(Exception):
    """The episode is over: no further control step may be sent."""


@dataclass
class _Marked:
    camera: str
    pixel: tuple[int, int]


@dataclass(frozen=True)
class ToolBehavior:
    """Execution choices for the v1.2.4 / P1 toolset and its gated VLA variants."""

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
    # v1.2.2: a move whose arms stop within their reach limit (REACH_PLAN_TOL_M or the
    # predicted residual) is "reached" with at_reach_limit, not "stalled".
    move_reach_limit: bool = True
    # v1.2.2: release returns no earlier than RELEASE_MIN_STEPS.
    release_fall_wait: bool = True
    # v1.2.2: grasp settles only after two consecutive steady steps.
    grasp_two_steady: bool = True
    # v1.2.3: after a release, a move that goes back and sideways backs out first.
    move_depart_after_release: bool = True
    # v1.2.4: locate takes up to LOCATE_MAX_PAIRS mark pairs and, with outline, returns the
    # outline of one object's top face.
    locate_several: bool = True
    # Keep a partial gripper close commanded by the policy for later move calls.
    vla_keep_policy_grip: bool = False
    # vla_act has no instruction: the policy always gets the task's own instruction.
    vla_native_instruction: bool = False
    # vla_act runs in segments and ends at a phase event: a hand holds something lifted
    # ("holding") or both hands stand still ("no_motion").
    vla_phase_interrupts: bool = False


V1_2_4_BEHAVIOR = ToolBehavior()
V1_2_4_VLA_GATED_BEHAVIOR = replace(
    V1_2_4_BEHAVIOR,
    vla_keep_policy_grip=True,
    vla_native_instruction=True,
    vla_phase_interrupts=True,
)
BEHAVIOR_BY_TOOLSET = {
    TOOLSET_V1_2_4_ID: V1_2_4_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_ID: V1_2_4_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: V1_2_4_VLA_GATED_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: V1_2_4_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: V1_2_4_VLA_GATED_BEHAVIOR,
    TOOLSET_GENERAL_V1_2_4_ID: V1_2_4_BEHAVIOR,
}


def toolset_behavior(toolset: str) -> ToolBehavior:
    """The execution behaviour of a toolset."""

    return BEHAVIOR_BY_TOOLSET.get(toolset, V1_2_4_BEHAVIOR)


# ---------------------------------------------------------------------------
# Episode-bound handler
# ---------------------------------------------------------------------------


class DefaultToolset:
    """One episode's tool handler, turn projection and image selection."""

    def __init__(
        self,
        episode: Any,
        *,
        frame: str = "environment_origin",
        single_view: Callable[..., Mapping[str, Any]] | None = None,
        single_view_faults: bool = True,
        provider: str = PROVENANCE_PROVIDER,
        vla: Any | None = None,
        vla_task_instruction: str | None = None,
        behavior: ToolBehavior | None = None,
        image_format: str = "png",
    ) -> None:
        self.episode = episode
        self.frame = frame
        self.behavior = V1_2_4_BEHAVIOR if behavior is None else behavior
        if image_format not in MODEL_IMAGE_FORMATS:
            raise ValueError(f"image_format must be one of {list(MODEL_IMAGE_FORMATS)}")
        # How camera and marked images are encoded for the model (not for the record).
        self.image_format = image_format
        # The toolset family recorded as the provenance of every action it sends.
        self.provider = provider
        # Single-view depth client (opt-in); None keeps locate two-view only.
        self._single_view = single_view
        self._single_view_faults = bool(single_view_faults)
        # vla_act: the common vla_act executor (a ToolExecutor bound to the deployed
        # policy) and the task's own policy instruction, never shown to the model.
        if (vla is None) != (vla_task_instruction is None):
            raise ValueError("vla and vla_task_instruction are given together")
        if vla_task_instruction is not None and (
            not isinstance(vla_task_instruction, str) or not vla_task_instruction.strip()
        ):
            raise ValueError("vla_task_instruction must be a non-empty string")
        self._vla = vla
        self._vla_task_instruction = vla_task_instruction
        self._home: dict[str, list[float]] = {}
        self._closed: dict[str, bool] = {}
        # Opening fraction (0 closed .. 1 open) an arm keeps after release(opening_m=...),
        # until that arm is grasped or fully released.
        self._partial: dict[str, float] = {}
        # Episode step at which each camera's image last reached the model.
        self._delivered: dict[str, int] = {}
        # (step, marks) of the last locate call and how often it was repeated unchanged.
        self._last_locate: tuple[Any, int] | None = None
        # Single-view calls of this episode. A service fault (no answer, or an answer
        # that is not the protocol) is not a measurement: it is counted here so that the
        # episode can be found and judged, never passed off as a two-view episode.
        self.single_view_audit: dict[str, Any] = {
            "calls": 0,
            "measured": 0,
            "not_measured": 0,
            "service_faults": 0,
            "faults": [],
        }
        self._closed_flag = False
        # v1.2.2: predicted residual (m) of each arm at the current move target.
        self._reach_residual: dict[str, float] = {}
        # v1.2.3: arms whose last action was a release and that have not moved since.
        self._released: set[str] = set()

    def _start(self) -> None:
        """Record home poses and gripper intent at the first post-reset use."""

        if self._home:
            return
        observation = self.episode.observe()
        self._home = {arm: self._arm_pose(observation, arm) for arm in ARMS}
        # Boolean gripper intent per arm, initialised from the measured opening.
        self._closed = {arm: float(observation.arms[arm].gripper_opening) < 0.5 for arm in ARMS}

    # -- ToolExecutor -------------------------------------------------------
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if self._closed_flag:
            raise RuntimeError("default toolset is closed")
        handler = {
            "observe": self._observe,
            "locate": self._locate,
            "move": self._move,
            "grasp": self._grasp,
            "release": self._release,
            "wait": self._wait,
        }.get(request.tool_id)
        if request.tool_id == VLA_TOOL_ID and self._vla is not None:
            # The common vla_act executor reads the step and time bounds from the context.
            self._start()
            try:
                return self._vla_act(request, context)
            except _ModelError as error:
                return ToolsetResponse(
                    request, {"executed": False, "error": str(error)}, failed=True
                )
        if handler is None:
            raise ValueError(f"the default toolset does not serve {request.tool_id!r}")
        self._start()
        timeout_s = getattr(context, "timeout_s", None)
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        max_steps = getattr(context, "max_steps", None)
        try:
            return handler(request, deadline=deadline, remaining_steps=max_steps)
        except _ModelError as error:
            return ToolsetResponse(request, {"executed": False, "error": str(error)}, failed=True)
        except _EpisodeEnded:
            # Every sending loop reports this itself; a finished episode must never
            # become a tool crash, whichever handler asked for one more step.
            return ToolsetResponse(request, {"executed": False, "stop_reason": "episode_ended"})

    def close(self) -> None:
        if self._closed_flag:
            return
        self._closed_flag = True
        close = getattr(self._vla, "close", None)
        if callable(close):
            close()

    # -- state ---------------------------------------------------------------
    @staticmethod
    def _arm_pose(observation: Any, arm: str) -> list[float]:
        state = observation.arms[arm]
        if state.end_effector_frame != "environment_origin":
            raise RuntimeError(f"{arm} arm pose is not in the environment_origin frame")
        return site_pose(state.end_effector_position_m, state.end_effector_quaternion_xyzw)

    @staticmethod
    def _opening(observation: Any, arm: str) -> float:
        value = float(observation.arms[arm].gripper_opening)
        return min(GRIPPER_MAX_OPENING_M, max(0.0, value * GRIPPER_MAX_OPENING_M))

    def _arms_block(self, observation: Any, *, home: bool = False) -> dict[str, Any]:
        block = {}
        for arm in ARMS:
            entry = {
                "pose": _rounded(self._arm_pose(observation, arm)),
                "opening_m": round(self._opening(observation, arm), 4),
            }
            if home:
                entry["home_pose"] = _rounded(self._home[arm])
            block[arm] = entry
        return block

    def _steps_used(self) -> int:
        return int(self.episode.status().episode_steps_used)

    def _episode_over(self) -> bool:
        return bool(getattr(self.episode.status(), "done", False))

    # -- observe ---------------------------------------------------------------
    def _observe(self, request, *, deadline, remaining_steps):
        cameras = request.arguments.get("cameras") or list(CAMERAS)
        if not isinstance(cameras, list) or any(c not in CAMERAS for c in cameras):
            raise _ModelError("bad_argument", f"cameras must be a list drawn from {list(CAMERAS)}")
        if len(set(cameras)) != len(cameras):
            raise _ModelError("bad_argument", "cameras contains duplicates")
        observation = self.episode.observe()
        receipt = {"arms": self._arms_block(observation, home=True)}
        return ToolsetResponse(request, receipt, cameras=cameras)

    # -- locate ----------------------------------------------------------------
    def _locate(self, request, *, deadline, remaining_steps):
        from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

        from alphaapollo.domains.robotics.runtime.locate_geometry import (
            CameraCalibration,
            _ray,
            project_point,
        )

        points = request.arguments.get("points")
        several = self.behavior.locate_several
        max_sv = 2 * LOCATE_MAX_PAIRS if several else 1
        if not isinstance(points, list) or not points:
            raise _ModelError(
                "bad_argument",
                f"points must list 1 to {max_sv} marks in one camera or one to "
                f"{LOCATE_MAX_PAIRS} pairs of marks"
                if several and self._single_view is not None
                else f"points must list one to {LOCATE_MAX_PAIRS} pairs of marks"
                if several
                else "points must list one or two marks"
                if self._single_view is not None
                else "points must list exactly two marks",
            )
        outline = request.arguments.get("outline", False) if several else False
        if type(outline) is not bool:
            raise _ModelError("bad_argument", "outline must be true or false")
        marks = []
        for index, point in enumerate(points):
            if not isinstance(point, Mapping):
                raise _ModelError("bad_argument", f"points[{index}] must be an object")
            camera = point.get("camera")
            if camera not in CAMERAS:
                raise _ModelError(
                    "bad_argument", f"points[{index}].camera must be one of {list(CAMERAS)}"
                )
            for axis, size in (("x", IMAGE_WIDTH), ("y", IMAGE_HEIGHT)):
                value = point.get(axis)
                if type(value) is not int:
                    raise _ModelError("bad_argument", f"points[{index}].{axis} must be an integer")
                if not 0 <= value < size:
                    side = "width" if axis == "x" else "height"
                    raise _ModelError(
                        "bad_argument",
                        f"points[{index}].{axis} = {value} is outside the image {side} "
                        f"(0 to {size - 1}).",
                    )
            marks.append(_Marked(camera, (point["x"], point["y"])))
        same_camera = len({mark.camera for mark in marks}) == 1
        single_view_batch = self._single_view is not None and (
            len(marks) == 1 or (several and same_camera and len(marks) <= max_sv)
        )
        if not single_view_batch:
            allowed = (
                tuple(range(2, 2 * LOCATE_MAX_PAIRS + 1, 2))
                if several
                else ((1, 2) if self._single_view is not None else (2,))
            )
            if len(marks) not in allowed:
                raise _ModelError(
                    "bad_argument",
                    f"points must list 1 to {max_sv} marks in one camera or one to "
                    f"{LOCATE_MAX_PAIRS} pairs of marks"
                    if several and self._single_view is not None
                    else f"points must list one to {LOCATE_MAX_PAIRS} pairs of marks"
                    if several
                    else "points must list one or two marks"
                    if self._single_view is not None
                    else "points must list exactly two marks",
                )
        if outline and (single_view_batch or len(marks) < 4):
            raise _ModelError("bad_argument", "outline needs two or more pairs of marks")
        if not single_view_batch:
            if len(marks) == 2 and marks[0].camera == marks[1].camera:
                raise _ModelError("bad_argument", "the two marks must be in two different cameras")
            if len(marks) > 2:
                for pair in range(0, len(marks), 2):
                    if marks[pair].camera == marks[pair + 1].camera:
                        raise _ModelError(
                            "bad_argument",
                            f"points[{pair}] and points[{pair + 1}] must be in two different cameras",
                        )
        step = self._steps_used()
        for mark in marks:
            if self._delivered.get(mark.camera) != step:
                raise _ModelError(
                    "stale_image",
                    f"the {mark.camera} image is from before the last action. Call observe, "
                    "then mark the point in the new image.",
                )
        if single_view_batch and len(marks) > 1:
            observation = self.episode.observe()
            views = {view.name: view for view in observation.rgb_views}
            metadata = self.episode.camera_metadata()
            return self._locate_single_view_many(request, marks, views, metadata, step, deadline)
        if len(marks) > 2:
            return self._locate_pairs(request, marks, outline=outline)
        key = (step, tuple((mark.camera, mark.pixel) for mark in marks))
        repeats = (
            self._last_locate[1] + 1 if self._last_locate and self._last_locate[0] == key else 0
        )
        self._last_locate = (key, repeats)
        observation = self.episode.observe()
        views = {view.name: view for view in observation.rgb_views}
        metadata = self.episode.camera_metadata()
        if len(marks) == 1:
            return self._locate_single_view(
                request, marks[0], views, metadata, step, repeats, deadline
            )
        calibrations, stored = [], []
        for mark in marks:
            view_name = CAMERAS[mark.camera]
            if view_name not in views or view_name not in metadata:
                raise RuntimeError(f"camera {mark.camera} has no current calibrated image")
            meta = metadata[view_name]
            if (meta["width"], meta["height"]) != (IMAGE_WIDTH, IMAGE_HEIGHT):
                raise RuntimeError("camera size differs from the published image size")
            calibrations.append(
                CameraCalibration(
                    camera=view_name,
                    width=meta["width"],
                    height=meta["height"],
                    intrinsics=meta["intrinsics"],
                    camera_to_world=meta["extrinsics"],
                    frame=self.frame,
                )
            )
            stored.append(
                transform_stored_visible_pixel(
                    pixel_x=mark.pixel[0],
                    pixel_y=mark.pixel[1],
                    image_width=meta["width"],
                    image_height=meta["height"],
                    orientation=views[view_name].orientation,
                )
            )
        result = triangulate_marks(calibrations, stored, _ray, project_point)
        original = None
        if (
            self.behavior.locate_auto_correct
            and not result["valid"]
            and result.get("suggestion") is not None
        ):
            corrected = auto_correct_marks(calibrations, stored, result["suggestion"])
            if corrected is not None:
                original, result = result, corrected
        receipt: dict[str, Any] = {"valid": result["valid"]}
        if result["valid"]:
            receipt["point"] = _rounded(result["point"], 4)
        errors = result["reprojection_error_px"]
        # Tool results must be finite JSON; a ray that misses a camera has no pixel error.
        if all(math.isfinite(v) for v in errors):
            receipt["reprojection_error_px"] = [round(v, 1) for v in errors]
        suggestion = None
        if original is not None:
            # L1: measured with the suggestion; the model's own result is kept beside it.
            suggestion = _visible_pixel(
                result["mark"],
                metadata[CAMERAS[marks[1].camera]],
                views[CAMERAS[marks[1].camera]].orientation,
            )
            receipt["corrected"] = True
            receipt["correction_m"] = round(result["correction_m"], 4)
            receipt["suggestion"] = {
                "camera": marks[1].camera,
                "x": suggestion[0],
                "y": suggestion[1],
            }
            receipt["original"] = {"valid": False, "reason": original["reason"]}
            if all(math.isfinite(v) for v in original["reprojection_error_px"]):
                receipt["original"]["reprojection_error_px"] = [
                    round(v, 1) for v in original["reprojection_error_px"]
                ]
        if not result["valid"]:
            receipt["reason"] = result["reason"]
            if result.get("suggestion") is not None:
                suggestion = _visible_pixel(
                    result["suggestion"],
                    metadata[CAMERAS[marks[1].camera]],
                    views[CAMERAS[marks[1].camera]].orientation,
                )
                receipt["suggestion"] = {
                    "camera": marks[1].camera,
                    "x": suggestion[0],
                    "y": suggestion[1],
                }
            else:
                first, second = marks[0].camera, marks[1].camera
                receipt["reason"] += (
                    f"; the line of sight of the {first} mark does not cross the {second} image, "
                    f"so the {second} camera cannot see that point. Mark it in a camera that sees "
                    "it, or move an arm so that its wrist camera sees it, then observe."
                )
        if self._single_view is not None:
            receipt["method"] = "two_view"
        if repeats:
            receipt["repeated"] = repeats
            receipt["note"] = (
                "Same marks on the same images as your previous locate call, so the result is "
                "the same. Change a mark or the camera, or act and observe first."
            )
        annotated = []
        for index, mark in enumerate(marks):
            view = views[CAMERAS[mark.camera]]
            extra = suggestion if index == 1 else None
            annotated.append(
                (
                    f"{mark.camera.upper()} (MARKED)",
                    _mark_image(self._load_view(view), mark.pixel, extra),
                )
            )
        return ToolsetResponse(request, receipt, annotated=annotated)

    def _locate_pairs(self, request, marks, *, outline):
        """v1.2.4: measure each mark pair as a two-view point; the outline on request."""

        from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

        from alphaapollo.domains.robotics.runtime.locate_geometry import (
            CameraCalibration,
            _ray,
            project_point,
        )

        observation = self.episode.observe()
        views = {view.name: view for view in observation.rgb_views}
        metadata = self.episode.camera_metadata()
        drawn: dict[str, list] = {}
        results, valid = [], []
        for pair in range(0, len(marks), 2):
            calibrations, stored = [], []
            for mark in marks[pair : pair + 2]:
                view_name = CAMERAS[mark.camera]
                if view_name not in views or view_name not in metadata:
                    raise RuntimeError(f"camera {mark.camera} has no current calibrated image")
                meta = metadata[view_name]
                if (meta["width"], meta["height"]) != (IMAGE_WIDTH, IMAGE_HEIGHT):
                    raise RuntimeError("camera size differs from the published image size")
                calibrations.append(
                    CameraCalibration(
                        camera=view_name,
                        width=meta["width"],
                        height=meta["height"],
                        intrinsics=meta["intrinsics"],
                        camera_to_world=meta["extrinsics"],
                        frame=self.frame,
                    )
                )
                stored.append(
                    transform_stored_visible_pixel(
                        pixel_x=mark.pixel[0],
                        pixel_y=mark.pixel[1],
                        image_width=meta["width"],
                        image_height=meta["height"],
                        orientation=views[view_name].orientation,
                    )
                )
            result = triangulate_marks(calibrations, stored, _ray, project_point)
            corrected = None
            if (
                self.behavior.locate_auto_correct
                and not result["valid"]
                and result.get("suggestion") is not None
            ):
                corrected = auto_correct_marks(calibrations, stored, result["suggestion"])
                if corrected is not None:
                    result = corrected
            entry: dict[str, Any] = {"valid": result["valid"]}
            if result["valid"]:
                entry["point"] = _rounded(result["point"], 4)
                valid.append(result["point"])
            else:
                entry["reason"] = result["reason"]
            second = marks[pair + 1]
            meta, view = metadata[CAMERAS[second.camera]], views[CAMERAS[second.camera]]
            ring = None
            if corrected is not None:
                ring = _visible_pixel(result["mark"], meta, view.orientation)
                entry.update(corrected=True, correction_m=round(result["correction_m"], 4))
            elif not result["valid"] and result.get("suggestion") is not None:
                ring = _visible_pixel(result["suggestion"], meta, view.orientation)
            if ring is not None:
                entry["suggestion"] = {"camera": second.camera, "x": ring[0], "y": ring[1]}
            label = str(pair // 2 + 1)
            drawn.setdefault(marks[pair].camera, []).append((marks[pair].pixel, None, label))
            drawn.setdefault(second.camera, []).append((second.pixel, ring, label))
            results.append(entry)
        receipt: dict[str, Any] = {"points": results}
        if self._single_view is not None:
            receipt["method"] = "two_view"
        if outline:
            if len(valid) < len(results):
                receipt["outline_error"] = "every pair must be valid; mark the invalid ones again"
            else:
                heights = [point[2] for point in valid]
                spread = max(heights) - min(heights)
                if spread > OUTLINE_MAX_HEIGHT_SPREAD_M:
                    receipt["outline_error"] = (
                        f"the points differ by {spread:.3f} m in height, more than "
                        f"{_fmt(OUTLINE_MAX_HEIGHT_SPREAD_M)} m: they are not on one flat top face"
                    )
                else:
                    receipt["outline"] = outline_from_points(valid)
        annotated = [
            (
                f"{camera.upper()} (MARKED)",
                _mark_image_many(self._load_view(views[CAMERAS[camera]]), items),
            )
            for camera, items in drawn.items()
        ]
        return ToolsetResponse(request, receipt, annotated=annotated)

    def _locate_single_view_many(self, request, marks, views, metadata, step, deadline=None):
        """Measure 2..2*LOCATE_MAX_PAIRS marks from one camera in a single call."""
        from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

        camera = marks[0].camera
        view_name = CAMERAS[camera]
        if view_name not in views or view_name not in metadata:
            raise RuntimeError(f"camera {camera} has no current calibrated image")
        view, meta = views[view_name], metadata[view_name]
        if self._load_artifact is None:
            raise RuntimeError("locate needs the episode artifact loader")
        image_png = self._load_artifact(view.artifact_ref)
        results: list[dict[str, Any]] = []
        drawn: list[tuple[tuple[int, int], tuple[int, int] | None, str]] = []
        audit = self.single_view_audit
        batch_deadline = time.monotonic() + SINGLE_VIEW_TIMEOUT_S
        if deadline is not None:
            batch_deadline = min(deadline, batch_deadline)
        aborted_fault: str | None = None
        for idx, mark in enumerate(marks, 1):
            stored = transform_stored_visible_pixel(
                pixel_x=mark.pixel[0],
                pixel_y=mark.pixel[1],
                image_width=meta["width"],
                image_height=meta["height"],
                orientation=view.orientation,
            )
            remaining = batch_deadline - time.monotonic()
            timeout_s = max(SINGLE_VIEW_MIN_TIMEOUT_S, min(SINGLE_VIEW_TIMEOUT_S, remaining))
            if aborted_fault is not None:
                point, reason, fault = None, "", aborted_fault
            elif remaining <= 0:
                point, reason, fault = None, "", "batch timeout exhausted"
                aborted_fault = fault
            else:
                try:
                    result = self._single_view(
                        image_png=image_png,
                        intrinsics=meta["intrinsics"],
                        extrinsics=meta["extrinsics"],
                        pixel=[int(stored[0]), int(stored[1])],
                        table_height_m=TABLE_HEIGHT_M,
                        cache_key=f"{camera}@{step}",
                        timeout_s=timeout_s,
                    )
                except Exception as error:  # noqa: BLE001 - service fault reported per point
                    if not self._single_view_faults:
                        raise
                    status = getattr(error, "code", None)
                    point, reason = None, ""
                    fault = (
                        f"HTTP status {status}"
                        if isinstance(status, int)
                        else f"no usable answer ({type(error).__name__})"
                    )
                else:
                    point, reason, fault = _single_view_point(result)
                    if fault is not None and not self._single_view_faults:
                        raise RuntimeError(f"single-view depth service failed: {fault}")
                audit["calls"] += 1
                if fault is not None:
                    aborted_fault = fault
                    audit["service_faults"] += 1
                    if len(audit["faults"]) < SINGLE_VIEW_FAULTS_KEPT:
                        audit["faults"].append(
                            {
                                "step": step,
                                "camera": camera,
                                "fault": fault,
                                "timeout_s": round(timeout_s, 1),
                            }
                        )
                elif point is not None:
                    audit["measured"] += 1
                else:
                    audit["not_measured"] += 1
            entry: dict[str, Any] = {"valid": point is not None}
            if point is not None:
                entry["point"] = _rounded(point, 4)
            elif fault is None:
                entry["reason"] = reason
            else:
                entry["error"] = "service_fault"
                entry["reason"] = (
                    f"the single-view depth service failed: {fault}. No measurement was made; "
                    "mark the same point in two cameras to locate it now."
                )
            results.append(entry)
            drawn.append((mark.pixel, None, str(idx)))
        receipt: dict[str, Any] = {"method": "single_view", "points": results}
        annotated = [(f"{camera.upper()} (MARKED)", _mark_image_many(self._load_view(view), drawn))]
        return ToolsetResponse(request, receipt, annotated=annotated)

    def _locate_single_view(self, request, mark, views, metadata, step, repeats, deadline=None):
        from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

        view_name = CAMERAS[mark.camera]
        if view_name not in views or view_name not in metadata:
            raise RuntimeError(f"camera {mark.camera} has no current calibrated image")
        view, meta = views[view_name], metadata[view_name]
        stored = transform_stored_visible_pixel(
            pixel_x=mark.pixel[0],
            pixel_y=mark.pixel[1],
            image_width=meta["width"],
            image_height=meta["height"],
            orientation=view.orientation,
        )
        if self._load_artifact is None:
            raise RuntimeError("locate needs the episode artifact loader")
        receipt: dict[str, Any] = {"method": "single_view"}
        timeout_s = SINGLE_VIEW_TIMEOUT_S
        if deadline is not None:
            timeout_s = max(SINGLE_VIEW_MIN_TIMEOUT_S, min(timeout_s, deadline - time.monotonic()))
        image_png = self._load_artifact(view.artifact_ref)
        try:
            # The stored image and pixel, with the calibration of the stored frame.
            result = self._single_view(
                image_png=image_png,
                intrinsics=meta["intrinsics"],
                extrinsics=meta["extrinsics"],
                pixel=[int(stored[0]), int(stored[1])],
                table_height_m=TABLE_HEIGHT_M,
                cache_key=f"{mark.camera}@{step}",
                timeout_s=timeout_s,
            )
        except Exception as error:  # noqa: BLE001 - a service fault, reported and recorded
            status = getattr(error, "code", None)
            point, reason = None, ""
            fault = (
                f"HTTP status {status}"
                if isinstance(status, int)
                else f"no usable answer ({type(error).__name__})"
            )
        else:
            point, reason, fault = _single_view_point(result)
        audit = self.single_view_audit
        audit["calls"] += 1
        receipt["valid"] = point is not None
        if point is not None:
            audit["measured"] += 1
            receipt["point"] = _rounded(point, 4)
        elif fault is None:
            audit["not_measured"] += 1
            receipt["reason"] = reason
        else:
            audit["service_faults"] += 1
            if len(audit["faults"]) < SINGLE_VIEW_FAULTS_KEPT:
                audit["faults"].append(
                    {
                        "step": step,
                        "camera": mark.camera,
                        "fault": fault,
                        "timeout_s": round(timeout_s, 1),
                    }
                )
            receipt["error"] = "service_fault"
            receipt["reason"] = (
                f"the single-view depth service failed: {fault}. No measurement was made; "
                "this is not caused by your mark. Mark the same point in two cameras to "
                "locate it now."
            )
        if repeats:
            receipt["repeated"] = repeats
            receipt["note"] = (
                "Same mark on the same image as your previous locate call, so the result is "
                "the same. Change the mark or the camera, or act and observe first."
            )
        marked = _mark_image(self._load_view(view), mark.pixel, None)
        return ToolsetResponse(
            request, receipt, annotated=[(f"{mark.camera.upper()} (MARKED)", marked)]
        )

    _load_artifact = None

    def bind_artifact_loader(self, load_artifact) -> None:
        self._load_artifact = load_artifact

    def _load_view(self, view) -> bytes:
        from alphaapollo.domains.robotics.environment.projection import _upright_png

        if self._load_artifact is None:
            raise RuntimeError("locate needs the episode artifact loader")
        data = self._load_artifact(view.artifact_ref)
        corrected = _upright_png(data, view.orientation)
        return corrected if corrected is not None else data

    # -- motion ----------------------------------------------------------------
    def _budget(self, requested: int, remaining_steps: int | None) -> int:
        if remaining_steps is None:
            return requested
        return max(0, min(requested, int(remaining_steps)))

    def _send(self, targets: Mapping[str, tuple[list, list]], *, deadline=None):
        """Send one control step; targets map arm -> (link position, link xyzw).

        Every step repeats each gripper's current command: closed or open, or the
        opening an arm was partly released to.
        """

        from alphaapollo.domains.robotics.runtime import RobotAction
        from alphaapollo.domains.robotics.runtime.episode import execute_with_dispatch_guard

        if deadline is not None and time.monotonic() >= deadline:
            return None
        # The simulator may end the episode on any step (success ends it at once). A
        # backend refuses actions after that, so nothing more is sent.
        if self._episode_over():
            raise _EpisodeEnded
        if not self._partial:
            arguments = {
                arm: {
                    "position": list(map(float, position)),
                    "quaternion_xyzw": list(map(float, quat)),
                    "gripper_closed": bool(self._closed[arm]),
                }
                for arm, (position, quat) in targets.items()
            }
            action = RobotAction(
                kind="eef_pose",
                arguments={"targets": arguments},
                provenance={"provider": self.provider},
            )
        else:
            from alphaapollo.domains.robotics.runtime.gripper_commands import (
                NUMERIC_GRIPPER_EEF_KIND,
            )

            arguments = {
                arm: {
                    "position": list(map(float, position)),
                    "quaternion_xyzw": list(map(float, quat)),
                    "gripper_command": self._partial.get(arm, 0.0 if self._closed[arm] else 1.0),
                }
                for arm, (position, quat) in targets.items()
            }
            action = RobotAction(
                kind=NUMERIC_GRIPPER_EEF_KIND,
                arguments={"targets": arguments},
                provenance={"provider": self.provider},
            )
        try:
            return execute_with_dispatch_guard(self.episode, action, None)
        except RuntimeError:
            # Only the backend's refusal of an action on a finished episode is absorbed.
            if self._episode_over():
                raise _EpisodeEnded from None
            raise

    def _hold_targets(self, observation: Any) -> dict[str, tuple[list, list]]:
        return {
            arm: (
                list(observation.arms[arm].end_effector_position_m),
                list(observation.arms[arm].end_effector_quaternion_xyzw),
            )
            for arm in ARMS
        }

    def _action_receipt(self, observation, *, executed, stop_reason, steps_used, extra=None):
        receipt = {
            "executed": executed,
            "stop_reason": stop_reason,
            "arms": self._arms_block(observation),
            "steps_used": steps_used,
        }
        if extra:
            receipt.update(extra)
        return receipt

    def _move(self, request, *, deadline, remaining_steps):
        args = request.arguments
        targets = args.get("targets")
        if not isinstance(targets, list) or not 1 <= len(targets) <= 2:
            raise _ModelError("bad_argument", "targets must list one or two arm targets")
        goals: dict[str, list[float]] = {}
        for index, target in enumerate(targets):
            if not isinstance(target, Mapping) or target.get("arm") not in ARMS:
                raise _ModelError("bad_argument", f"targets[{index}].arm must be left or right")
            pose = target.get("pose")
            if (
                not isinstance(pose, list)
                or len(pose) != 6
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in pose
                )
            ):
                raise _ModelError(
                    "bad_argument",
                    f"targets[{index}].pose must be six numbers [x, y, z, roll, pitch, yaw]",
                )
            if target["arm"] in goals:
                raise _ModelError("bad_argument", "each arm may appear only once in targets")
            goals[target["arm"]] = [float(v) for v in pose]
        profile_name = args.get("profile", "approach")
        if profile_name not in PROFILES:
            raise _ModelError("bad_argument", f"profile must be one of {list(PROFILES)}")
        profile = PROFILES[profile_name]
        # M2: "approach" ends in precision steps and arrives within the precision tolerance.
        slowdown = self.behavior.move_slowdown and profile_name == "approach"
        tolerance = PROFILES["precision"] if slowdown else profile
        if self.behavior.move_distance_budget:
            max_steps = args.get("max_steps")
            if max_steps is not None and (
                type(max_steps) is not int or not 1 <= max_steps <= MOVE_DISTANCE_MAX_STEPS
            ):
                raise _ModelError(
                    "bad_argument",
                    f"max_steps = {max_steps!r} must be an integer from 1 to "
                    f"{MOVE_DISTANCE_MAX_STEPS}, or omitted",
                )
        else:
            max_steps = args.get("max_steps", MOVE_MAX_STEPS)
            if type(max_steps) is not int or not 1 <= max_steps <= MOVE_MAX_STEPS:
                raise _ModelError(
                    "bad_argument",
                    f"max_steps = {max_steps!r} must be an integer from 1 to {MOVE_MAX_STEPS}",
                )
        start = self.episode.observe()
        goal_rotations = {arm: site_rotation(pose) for arm, pose in goals.items()}
        # v1.2.3: a just-released arm may back out first (a detour the budget includes).
        departure = self._departure(start, goals) if self.behavior.move_depart_after_release else {}
        if self.behavior.move_distance_budget:
            # M1: the budget follows the distance and the turn still to go.
            errors = self._errors(start, goals, goal_rotations)
            if departure:
                back = [
                    (
                        float(
                            np.linalg.norm(
                                np.subtract(departure[arm][:3], self._arm_pose(start, arm)[:3])
                            )
                        ),
                        0.0,
                    )
                    for arm in departure
                ]
                errors = {
                    arm: (
                        float(np.linalg.norm(np.subtract(goals[arm][:3], departure[arm][:3]))),
                        angle,
                    )
                    if arm in departure
                    else (distance, angle)
                    for arm, (distance, angle) in errors.items()
                }
                needed = move_budget(back, PROFILES["approach"], slowdown=False)
            else:
                needed = 0
            needed += move_budget(errors.values(), profile, slowdown=slowdown)
            needed = min(needed, MOVE_DISTANCE_MAX_STEPS)
            max_steps = needed if max_steps is None else min(needed, max_steps)
        budget = self._budget(max_steps, remaining_steps)
        unreachable = self._unreachable(goals, goal_rotations)
        if unreachable:
            arm = unreachable[0]
            message = (
                f"unreachable: no joint solution for the {arm} arm at this pose. Nothing moved. "
                "Try the other arm, a pose closer to that arm's base, or a different orientation."
            )
            return ToolsetResponse(
                request,
                self._action_receipt(
                    start,
                    executed=False,
                    stop_reason="unreachable",
                    steps_used=0,
                    extra={"error": message, "unreachable_arms": unreachable},
                ),
                failed=True,
                cameras=self._action_cameras(goals),
            )
        used = 0
        stop_reason = "max_steps"
        departed: dict[str, float] = {}
        if departure:
            # The back-out point only needs clearing, not precise arrival; a stop on the
            # way (something behind the hand) still goes on to the target.
            stop_reason, used = self._drive(
                departure,
                {arm: site_rotation(pose) for arm, pose in departure.items()},
                PROFILES["approach"],
                PROFILES["approach"],
                budget=budget,
                deadline=deadline,
                reach_limit=False,
            )
            after = self.episode.observe()
            for arm in departure:
                departed[arm] = round(
                    float(
                        np.linalg.norm(
                            np.asarray(self._arm_pose(after, arm)[:3])
                            - np.asarray(self._arm_pose(start, arm)[:3])
                        )
                    ),
                    3,
                )
        self._released -= set(goals)
        if stop_reason not in ("episode_ended", "timeout"):
            stop_reason, more = self._drive(
                goals,
                goal_rotations,
                profile,
                tolerance,
                budget=budget - used,
                deadline=deadline,
                slowdown=slowdown,
            )
            used += more
        final = self.episode.observe()
        errors = self._errors(final, goals, goal_rotations)
        per_arm = {
            arm: {
                "pose_reached": errors[arm][0] <= tolerance["tol_m"]
                and errors[arm][1] <= tolerance["tol_rad"],
                "position_error_m": round(errors[arm][0], 4),
                "orientation_error_rad": round(errors[arm][1], 3),
            }
            for arm in goals
        }
        if stop_reason == "reached" and self.behavior.move_reach_limit:
            for values in per_arm.values():
                if not values["pose_reached"]:
                    values.update(pose_reached=True, at_reach_limit=True)
        for arm, distance in departed.items():
            per_arm[arm]["departed_m"] = distance
        receipt = self._action_receipt(
            final, executed=used > 0, stop_reason=stop_reason, steps_used=used
        )
        for arm, values in per_arm.items():
            receipt["arms"][arm].update(values)
        return ToolsetResponse(request, receipt, cameras=self._action_cameras(goals))

    def _departure(self, observation, goals) -> dict[str, list[float]]:
        """v1.2.3: straight back-out poses for just-released arms whose target needs one.

        The back-out runs along the gripper axis (from the fingertips toward the wrist),
        at most DEPART_M and no further than the target lies in that direction, and only
        when the target is at least DEPART_MIN_M behind the fingertips and DEPART_MIN_M to
        the side, the case where a straight line drags the open fingers sideways.
        A back-out the robot-only reach prediction places beyond REACH_PLAN_TOL_M (the
        edge of the arm's reach, where the elbow straightens) is halved, then dropped:
        backing out must not push the arm into a pose it cannot leave.
        """

        poses = {}
        for arm, goal in goals.items():
            if arm not in self._released:
                continue
            pose = self._arm_pose(observation, arm)
            axis = site_rotation(pose).apply([1.0, 0.0, 0.0])
            offset = np.asarray(goal[:3]) - np.asarray(pose[:3])
            back = float(-offset @ axis)
            side = float(np.linalg.norm(offset + back * axis))
            if back < DEPART_MIN_M or side < DEPART_MIN_M:
                continue
            distance = min(back, DEPART_M)
            while distance >= DEPART_MIN_M:
                point = [*(np.asarray(pose[:3]) - axis * distance).tolist(), *pose[3:6]]
                if self._within_reach(arm, point):
                    poses[arm] = point
                    break
                distance /= 2
        return poses

    def _within_reach(self, arm: str, pose) -> bool:
        """v1.2.3: the robot-only reach prediction gets this arm within REACH_PLAN_TOL_M of pose."""

        check = getattr(self.episode, "reach_check", None)
        if not callable(check):
            return True
        position, quat = link_target(pose[:3], site_rotation(pose))
        try:
            (result,) = check(arm=arm, waypoints=[{"position": position, "quaternion_xyzw": quat}])
        except RuntimeError:
            return True
        except ValueError:
            return False
        return float(result.get("position_error_m", 0.0)) <= REACH_PLAN_TOL_M

    def _drive(
        self,
        goals,
        goal_rotations,
        profile,
        tolerance,
        *,
        budget,
        deadline,
        slowdown=False,
        reach_limit=True,
    ) -> tuple[str, int]:
        """Step every arm in ``goals`` toward its pose; the others hold. (stop_reason, steps)."""

        hold = self._hold_targets(self.episode.observe())
        used = 0
        stop_reason = "max_steps"
        best: dict[str, tuple[float, float]] = {}
        last_progress = 0
        while True:
            observation = self.episode.observe()
            errors = self._errors(observation, goals, goal_rotations)
            if all(
                p <= tolerance["tol_m"] and r <= tolerance["tol_rad"] for p, r in errors.values()
            ):
                stop_reason = "reached"
                break
            improved = False
            for arm, (p, r) in errors.items():
                bp, br = best.get(arm, (math.inf, math.inf))
                if p < bp - STALL_PROGRESS_M or r < br - STALL_PROGRESS_RAD:
                    improved = True
                best[arm] = (min(p, bp), min(r, br))
            if improved:
                last_progress = used
            elif used - last_progress >= STALL_WINDOW:
                stop_reason = "stalled"
                if (
                    reach_limit
                    and self.behavior.move_reach_limit
                    and all(
                        p <= self._reach_limit(arm) and r <= tolerance["tol_rad"]
                        for arm, (p, r) in errors.items()
                    )
                ):
                    # v1.2.2: as close as the arm gets here, nothing in the way.
                    stop_reason = "reached"
                break
            if used >= budget:
                stop_reason = "max_steps"
                break
            step_targets = dict(hold)
            for arm in goals:
                step_targets[arm] = self._interpolate(
                    observation, arm, goals[arm], goal_rotations[arm], profile, slowdown=slowdown
                )
            try:
                transition = self._send(step_targets, deadline=deadline)
            except _EpisodeEnded:
                stop_reason = "episode_ended"
                break
            if transition is None:
                stop_reason = "timeout"
                break
            used += int(transition.simulator_steps_executed)
            if transition.done:
                stop_reason = "episode_ended"
                break
        return stop_reason, used

    @staticmethod
    def _action_cameras(arms: Sequence[str]) -> list[str]:
        return ["head", *(f"{arm}_wrist" for arm in ARMS if arm in arms)]

    def _errors(self, observation, goals, goal_rotations):
        from scipy.spatial.transform import Rotation

        errors = {}
        for arm, goal in goals.items():
            pose = self._arm_pose(observation, arm)
            current = Rotation.from_quat(
                np.asarray(observation.arms[arm].end_effector_quaternion_xyzw, dtype=float)
            )
            errors[arm] = (
                float(np.linalg.norm(np.asarray(goal[:3]) - np.asarray(pose[:3]))),
                float((goal_rotations[arm] * current.inv()).magnitude()),
            )
        return errors

    def _interpolate(self, observation, arm, goal, goal_rotation, profile, *, slowdown=False):
        """Next link target: at most one profile step from the measured site pose.

        With ``slowdown`` (M2) the translation and the turn each take precision steps once
        they are within MOVE_SLOW_ZONE_STEPS precision steps of the goal.
        """

        from scipy.spatial.transform import Rotation

        state = observation.arms[arm]
        current = Rotation.from_quat(np.asarray(state.end_effector_quaternion_xyzw, dtype=float))
        site = np.asarray(self._arm_pose(observation, arm)[:3])
        delta = np.asarray(goal[:3]) - site
        distance = float(np.linalg.norm(delta))
        turn = (goal_rotation * current.inv()).as_rotvec()
        angle = float(np.linalg.norm(turn))
        step_m, step_rad = profile["step_m"], profile["step_rad"]
        if slowdown:
            # Fast steps stop at the edge of the slow zone; inside it, precision steps.
            near = PROFILES["precision"]
            step_m = _slowdown_step(distance, step_m, near["step_m"])
            step_rad = _slowdown_step(angle, step_rad, near["step_rad"])
        if distance > step_m:
            delta *= step_m / distance
        if angle > step_rad:
            turn *= step_rad / angle
        rotation = Rotation.from_rotvec(turn) * current
        return link_target(site + delta, rotation)

    def _unreachable(self, goals, goal_rotations) -> list[str]:
        """Arms whose target the robot-only reach prediction cannot get to."""

        self._reach_residual = {}
        check = getattr(self.episode, "reach_check", None)
        if not callable(check):
            return []
        failed = []
        for arm, goal in goals.items():
            position, quat = link_target(goal[:3], goal_rotations[arm])
            try:
                (result,) = check(
                    arm=arm, waypoints=[{"position": position, "quaternion_xyzw": quat}]
                )
            except RuntimeError:
                return []
            except ValueError:
                failed.append(arm)
                continue
            self._reach_residual[arm] = float(result.get("position_error_m", 0.0))
            if (
                float(result.get("position_error_m", 0.0)) > UNREACHABLE_M
                or float(result.get("orientation_error_rad", 0.0)) > UNREACHABLE_RAD
            ):
                failed.append(arm)
        return failed

    def _reach_limit(self, arm: str) -> float:
        """v1.2.2: how close this arm is predicted to get to the current move target."""

        return max(REACH_PLAN_TOL_M, self._reach_residual.get(arm, 0.0) + STALL_PROGRESS_M)

    def _arms_argument(self, request) -> list[str]:
        arms = request.arguments.get("arms")
        if (
            not isinstance(arms, list)
            or not 1 <= len(arms) <= 2
            or any(arm not in ARMS for arm in arms)
            or len(set(arms)) != len(arms)
        ):
            raise _ModelError("bad_argument", "arms must list left and/or right once each")
        return arms

    def _gripper_steps(self, request) -> int:
        steps = request.arguments.get("steps", GRIPPER_DEFAULT_STEPS)
        if type(steps) is not int or not 1 <= steps <= GRIPPER_MAX_STEPS:
            raise _ModelError(
                "bad_argument",
                f"steps = {steps!r} must be an integer from 1 to {GRIPPER_MAX_STEPS}",
            )
        return steps

    def _hold_steps(
        self, requested, remaining_steps, *, deadline, settle=None, min_steps=None, steady=1
    ):
        """Hold both arms still for ``requested`` steps, or fewer if the episode ends.

        ``settle`` (G1) maps arms to a target opening in metres (or None): the hold then
        also ends, as "settled", once after at least GRIPPER_MIN_STEPS steps every listed
        arm's opening changed by at most GRIPPER_SETTLED_M in the last step or is that
        close to its target.
        """

        steps = self._budget(requested, remaining_steps)
        start = self.episode.observe()
        hold = self._hold_targets(start)
        last = None if settle is None else {arm: self._opening(start, arm) for arm in settle}
        least = GRIPPER_MIN_STEPS if min_steps is None else min_steps
        calm = 0  # consecutive steps that met the settle condition
        used, stop_reason = 0, "completed"
        while used < steps:
            try:
                transition = self._send(hold, deadline=deadline)
            except _EpisodeEnded:
                stop_reason = "episode_ended"
                break
            if transition is None:
                stop_reason = "timeout"
                break
            used += int(transition.simulator_steps_executed)
            if transition.done:
                stop_reason = "episode_ended"
                break
            if settle is not None:
                now = self.episode.observe()
                openings = {arm: self._opening(now, arm) for arm in settle}
                calm = (
                    calm + 1
                    if all(
                        abs(openings[arm] - last[arm]) <= GRIPPER_SETTLED_M
                        or (target is not None and abs(openings[arm] - target) <= GRIPPER_SETTLED_M)
                        for arm, target in settle.items()
                    )
                    else 0
                )
                if used >= least and calm >= steady:
                    stop_reason = "settled"
                    break
                last = openings
        if stop_reason == "completed" and steps < requested:
            # The episode had fewer steps left than requested and they are now used up.
            stop_reason = "episode_ended"
        return used, stop_reason

    def _partial_opening_supported(self) -> bool:
        """Whether this episode's robot interface takes a numeric gripper opening."""

        read = getattr(self.episode, "gripper_command_specs", None)
        if not callable(read):
            return False
        try:
            return bool(read())
        except ValueError:  # the adapter declares no numeric gripper channel
            return False

    def _grasp(self, request, *, deadline, remaining_steps):
        arms = self._arms_argument(request)
        steps = self._gripper_steps(request)
        for arm in arms:
            self._closed[arm] = True
            self._partial.pop(arm, None)
            self._released.discard(arm)
        settle = dict.fromkeys(arms) if self.behavior.gripper_settle else None
        used, stop_reason = self._hold_steps(
            steps,
            remaining_steps,
            deadline=deadline,
            settle=settle,
            steady=2 if self.behavior.grasp_two_steady else 1,
        )
        observation = self.episode.observe()
        receipt = self._action_receipt(
            observation, executed=used > 0, stop_reason=stop_reason, steps_used=used
        )
        for arm in arms:
            receipt["arms"][arm]["contact"] = (
                self._opening(observation, arm) > CONTACT_MIN_OPENING_M
            )
        return ToolsetResponse(request, receipt, cameras=self._action_cameras(arms))

    def _release(self, request, *, deadline, remaining_steps):
        arms = self._arms_argument(request)
        steps = self._gripper_steps(request)
        opening = request.arguments.get("opening_m")
        if opening is not None:
            if (
                isinstance(opening, bool)
                or not isinstance(opening, (int, float))
                or not math.isfinite(opening)
                or not 0 <= opening <= GRIPPER_MAX_OPENING_M
            ):
                raise _ModelError(
                    "bad_argument",
                    f"opening_m = {opening!r} must be from 0 to {_fmt(GRIPPER_MAX_OPENING_M)}",
                )
            if not self._partial_opening_supported():
                raise _ModelError(
                    "bad_argument",
                    "opening_m is not available in this episode: the gripper can only open "
                    "fully or close. Nothing moved. Omit opening_m to open fully.",
                )
        for arm in arms:
            self._closed[arm] = False
            self._released.add(arm)
            if opening is None:
                self._partial.pop(arm, None)
            else:
                self._partial[arm] = float(opening) / GRIPPER_MAX_OPENING_M
        settle = None
        if self.behavior.gripper_settle:
            target = GRIPPER_MAX_OPENING_M if opening is None else float(opening)
            settle = dict.fromkeys(arms, target)
        used, stop_reason = self._hold_steps(
            steps,
            remaining_steps,
            deadline=deadline,
            settle=settle,
            min_steps=RELEASE_MIN_STEPS if self.behavior.release_fall_wait else None,
        )
        observation = self.episode.observe()
        receipt = self._action_receipt(
            observation, executed=used > 0, stop_reason=stop_reason, steps_used=used
        )
        return ToolsetResponse(request, receipt, cameras=self._action_cameras(arms))

    # -- vla_act -----------------------------------------------------------------
    _VLA_STOP_REASONS = {
        "action_limit": "max_actions",
        "step_limit": "no_steps_left",
        "episode_terminal": "episode_ended",
        "timeout": "timeout",
    }

    def _vla_act(self, request, context):
        args = request.arguments
        instruction = args.get("instruction")
        if instruction is not None:
            raise _ModelError(
                "bad_argument",
                "vla_act takes no instruction in this toolset; the policy always gets the "
                "task's own instruction",
            )
        max_actions = args.get("max_actions", VLA_DEFAULT_ACTIONS)
        if type(max_actions) is not int or not 1 <= max_actions <= VLA_MAX_ACTIONS:
            raise _ModelError(
                "bad_argument",
                f"max_actions = {max_actions!r} must be an integer from 1 to {VLA_MAX_ACTIONS}",
            )
        return self._vla_hold_act(request, context, self._vla_task_instruction, max_actions)

    def _vla_hold_act(self, request, context, instruction: str, max_actions: int):
        total_timeout = (
            context.effective_timeout_s() if hasattr(context, "effective_timeout_s") else None
        )
        step_budget = (
            context.effective_max_steps()
            if hasattr(context, "effective_max_steps")
            else getattr(context, "max_steps", None)
        )
        deadline = None if total_timeout is None else time.monotonic() + float(total_timeout)
        used, reason, holding = 0, "max_actions", None
        lowest: dict[str, float] = {}
        observation = self.episode.observe()
        self._note_holds(observation, lowest)
        hands = {arm: tuple(observation.arms[arm].end_effector_position_m) for arm in ARMS}
        still = 0
        while used < max_actions:
            rem_steps = None if step_budget is None else step_budget - used
            if rem_steps is not None and rem_steps <= 0:
                reason = "no_steps_left"
                break
            rem_timeout = None if deadline is None else deadline - time.monotonic()
            if rem_timeout is not None and rem_timeout <= 0:
                reason = "timeout"
                break
            segment = min(VLA_HOLD_CHECK_ACTIONS, max_actions - used)
            if rem_steps is not None:
                segment = min(segment, rem_steps)
            sub = ToolRequest(
                call_id=request.call_id,
                tool_id=VLA_TOOL_ID,
                arguments={"instruction": instruction, "max_actions": segment},
            )
            sub_context = context
            if isinstance(context, ExecutionContext):
                sub_context = replace(
                    context,
                    timeout_s=rem_timeout if deadline is not None else context.timeout_s,
                    max_steps=rem_steps if step_budget is not None else context.max_steps,
                )
            response = self._vla.execute(sub, sub_context)
            try:
                raw = json.loads(response.stdout or "{}")
            except ValueError:
                raw = {}
            raw = raw if isinstance(raw, Mapping) else {}
            if response.exit_code != 0:
                steps = raw.get("actions_executed", raw.get("simulator_steps_executed"))
                error = str(raw.get("error") or "the policy call failed").splitlines()[0][:200]
                if (
                    used > 0
                    and not raw.get("progress_uncertain")
                    and (steps is None or steps == 0)
                    and deadline is not None
                    and (
                        "timeout budget exhausted" in error.lower()
                        or (time.monotonic() >= deadline and "timeout" in error.lower())
                    )
                ):
                    reason = "timeout"
                    break
                self._resync_gripper_intent()
                observation = self.episode.observe()
                receipt: dict[str, Any] = {
                    "error": f"policy_failed: {error}",
                    "arms": self._arms_block(observation),
                }
                if raw.get("progress_uncertain") or type(steps) is not int:
                    receipt["executed"] = "unknown"
                    receipt["note"] = "Some policy steps may have run. Observe before acting again."
                else:
                    receipt["executed"] = used + steps > 0
                    receipt["steps_used"] = used + steps
                return ToolsetResponse(
                    request,
                    receipt,
                    failed=True,
                    cameras=list(CAMERAS),
                    private_error=response.stdout or response.stderr or "",
                )
            steps = int(raw.get("actions_executed") or 0)
            used += steps
            sub_reason = str(raw.get("stop_reason"))
            observation = self.episode.observe()
            if sub_reason == "episode_terminal":
                reason = "episode_ended"
                break
            holding = self._note_holds(observation, lowest)
            if holding is not None:
                reason = "holding"
                break
            if sub_reason != "action_limit" or steps < segment:
                reason = self._VLA_STOP_REASONS.get(sub_reason, sub_reason)
                break
            if steps == VLA_HOLD_CHECK_ACTIONS:
                now = {arm: tuple(observation.arms[arm].end_effector_position_m) for arm in ARMS}
                moved = max(math.dist(now[arm], hands[arm]) for arm in ARMS)
                hands = now
                still = still + 1 if moved < VLA_STALL_SEGMENT_M else 0
                if still >= VLA_STALL_SEGMENTS:
                    reason = "no_motion"
                    break
        self._resync_gripper_intent()
        observation = self.episode.observe()
        receipt = self._action_receipt(
            observation, executed=used > 0, stop_reason=reason, steps_used=used
        )
        if holding is not None:
            receipt["holding_arm"] = holding
        return ToolsetResponse(request, receipt, cameras=list(CAMERAS))

    def _note_holds(self, observation: Any, lowest: dict[str, float]) -> str | None:
        commands: Mapping[str, float] = {}
        specs: dict[str, Any] = {}
        try:
            commands = dict(self.episode.native_gripper_commands())
            specs = {spec.end_effector: spec for spec in self.episode.gripper_command_specs()}
        except Exception:  # noqa: BLE001 - without commands nothing counts as held
            return None
        held = None
        for arm in ARMS:
            fraction = self._command_fraction(specs.get(arm), commands.get(arm))
            closed = fraction is not None and fraction < VLA_GRIP_CLOSING_FRACTION
            if not closed or self._opening(observation, arm) <= CONTACT_MIN_OPENING_M:
                lowest.pop(arm, None)
                continue
            z = float(observation.arms[arm].end_effector_position_m[2])
            lowest[arm] = min(lowest.get(arm, z), z)
            if held is None and z - lowest[arm] >= VLA_HOLD_LIFT_M:
                held = arm
        return held

    @staticmethod
    def _command_fraction(spec: Any, value: float | None) -> float | None:
        if spec is None or value is None or not getattr(spec, "fractional", False):
            return None
        span = spec.raw_open - spec.raw_closed
        return None if span == 0 else (float(value) - spec.raw_closed) / span

    def _resync_gripper_intent(self) -> None:
        """Keep each gripper as the policy last commanded it, for later move calls.

        The last acknowledged native gripper command decides; without one, the
        measured opening does (the same rule as at the start of the episode). A
        partial opening set by release no longer applies after the policy ran,
        unless ``vla_keep_policy_grip`` preserves a partial close commanded by the
        policy.
        """

        commands: Mapping[str, float] = {}
        specs: dict[str, Any] = {}
        try:
            commands = dict(self.episode.native_gripper_commands())
            specs = {spec.end_effector: spec for spec in self.episode.gripper_command_specs()}
        except Exception:  # noqa: BLE001 - fall back to the measured opening
            commands = {}
        observation = self.episode.observe()
        for arm in ARMS:
            spec, value = specs.get(arm), commands.get(arm)
            if spec is not None and value is not None:
                self._closed[arm] = abs(value - spec.raw_closed) < abs(value - spec.raw_open)
            else:
                self._closed[arm] = float(observation.arms[arm].gripper_opening) < 0.5
            self._partial.pop(arm, None)
            if self.behavior.vla_keep_policy_grip:
                # Keep a partial close the policy commanded, so later moves hold it as is.
                fraction = self._command_fraction(spec, value)
                if fraction is not None and 0 < fraction < VLA_GRIP_CLOSING_FRACTION:
                    self._closed[arm] = True
                    self._partial[arm] = fraction

    def _wait(self, request, *, deadline, remaining_steps):
        steps = request.arguments.get("steps")
        if type(steps) is not int or not 1 <= steps <= WAIT_MAX_STEPS:
            raise _ModelError(
                "bad_argument", f"steps = {steps!r} must be an integer from 1 to {WAIT_MAX_STEPS}"
            )
        used, stop_reason = self._hold_steps(steps, remaining_steps, deadline=deadline)
        return ToolsetResponse(
            request,
            {"executed": used > 0, "stop_reason": stop_reason, "steps_used": used},
            cameras=["head"],
        )

    # -- turn projection (called by RobotEnvironment) --------------------------
    def initial_text(self, observation: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
        """The first state the model reads: the result of a full observe."""

        self._start()
        return {
            "arms": self._arms_block(observation, home=True),
            "steps_remaining": payload.get("remaining_steps"),
            "seconds_remaining": payload.get("remaining_time_s"),
        }

    def project(self, payload: Mapping[str, Any], outcome: Any) -> dict[str, Any]:
        """Reduce the environment payload to the state block the model reads."""

        text: dict[str, Any] = {}
        tool = payload.get("tool")
        if isinstance(outcome, ToolsetResponse):
            text.update(outcome.public_receipt)
        elif isinstance(tool, Mapping) and tool.get("advisory"):
            text["finish"] = "recorded"
        elif (
            isinstance(tool, Mapping)
            and not tool.get("isError")
            and isinstance(tool.get("result"), Mapping)
            and "text" in tool["result"]
        ):
            # An episode-workspace file tool (read, ls, grep, find, write) answered.
            text["result"] = tool["result"]["text"]
        elif outcome is not None:
            text["executed"] = False
            message = getattr(outcome, "message", None)
            code = getattr(outcome, "code", None)
            if code == "invalid_arguments" and message:
                text["error"] = f"bad_argument: {message}"
            elif isinstance(tool, Mapping) and tool.get("error"):
                text["error"] = str(tool["error"])
            else:
                text["error"] = "the call failed; nothing is known to have moved"
        text["steps_remaining"] = payload.get("remaining_steps")
        text["seconds_remaining"] = payload.get("remaining_time_s")
        if payload.get("environment_terminated"):
            text["episode_ended"] = True
        return text

    def image_blocks(self, observation: Any, outcome: Any, load_artifact) -> tuple:
        """Images for this turn: tool-drawn images, or the named current cameras."""

        self._start()
        step = self._steps_used()
        if isinstance(outcome, ToolsetResponse) and outcome.annotated:
            for label, _ in outcome.annotated:
                camera = label.split(" ", 1)[0].lower()
                if camera in CAMERAS:
                    self._delivered[camera] = step
            return tuple(
                block
                for label, data in outcome.annotated
                for block in _blocks(label, data, self.image_format)
            )
        if outcome is None:
            cameras = list(CAMERAS)
        elif isinstance(outcome, ToolsetResponse):
            cameras = list(outcome.cameras)
        else:
            cameras = []
        return self.camera_blocks(observation, cameras, load_artifact, step)

    def camera_blocks(self, observation, cameras, load_artifact, step=None) -> tuple:
        from alphaapollo.domains.robotics.environment.projection import _upright_png

        if step is None:
            step = self._steps_used()
        views = {view.name: view for view in observation.rgb_views}
        blocks: list[Mapping[str, Any]] = []
        for camera in cameras:
            view = views.get(CAMERAS[camera])
            if view is None:
                continue
            data = load_artifact(view.artifact_ref)
            corrected = _upright_png(data, view.orientation)
            blocks.extend(
                _blocks(
                    camera.upper(),
                    corrected if corrected is not None else data,
                    self.image_format,
                )
            )
            self._delivered[camera] = step
        return tuple(blocks)


def _blocks(label: str, png: bytes, image_format: str = "png") -> tuple[Mapping[str, Any], ...]:
    if image_format == "jpeg" and png[:8] == b"\x89PNG\r\n\x1a\n":
        png = _jpeg(png)
    encoded = base64.b64encode(png).decode("ascii")
    media = "image/png" if png[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    return (
        {"type": "text", "text": label},
        {"type": "image_url", "image_url": {"url": f"data:{media};base64,{encoded}"}},
    )


def _jpeg(png: bytes) -> bytes:
    """The same image as a JPEG at MODEL_JPEG_QUALITY (alpha dropped)."""

    from PIL import Image

    out = io.BytesIO()
    with Image.open(io.BytesIO(png)) as image:
        image.convert("RGB").save(out, format="JPEG", quality=MODEL_JPEG_QUALITY)
    return out.getvalue()


def _visible_pixel(
    stored: Sequence[float], meta: Mapping[str, Any], orientation
) -> tuple[int, int]:
    """Inverse of transform_stored_visible_pixel for the supported orientations."""

    from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

    x = int(round(min(max(stored[0], 0), meta["width"] - 1)))
    y = int(round(min(max(stored[1], 0), meta["height"] - 1)))
    # The orientation maps are involutions (identity, flips, 180 degree turn),
    # so applying the visible->stored map to a stored pixel inverts it.
    vx, vy = transform_stored_visible_pixel(
        pixel_x=x,
        pixel_y=y,
        image_width=meta["width"],
        image_height=meta["height"],
        orientation=orientation,
    )
    return int(vx), int(vy)


def _single_view_point(result: Any) -> tuple[list[float] | None, str, str | None]:
    """``(point, reason, fault)`` of a single-view service reply.

    The reply comes from another process. An object with ``valid`` true and three
    finite coordinates inside the workspace box is a point; ``valid`` false with a
    reason, or a point outside the box, is a measurement that failed (``reason``).
    Anything else breaks the protocol: ``fault`` says how, and the call is a service
    fault, not a measurement.
    """

    if not isinstance(result, Mapping):
        return None, "", "a reply that is not a JSON object"
    valid = result.get("valid")
    if valid is False:
        reason = result.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return None, "", "a failed measurement without a reason"
        return None, reason, None
    if valid is not True:
        return None, "", "a reply without valid true or false"
    point = result.get("point")
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 3
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in point
        )
    ):
        return None, "", "a valid reply without a finite 3D point"
    low, high = SINGLE_VIEW_Z_RANGE_M
    if max(abs(point[0]), abs(point[1])) > SINGLE_VIEW_MAX_XY_M or not low <= point[2] <= high:
        return (
            None,
            "the single-view depth result lies outside the workspace, so it is not a "
            "measurement of this point; use two cameras",
            None,
        )
    return [float(v) for v in point], "", None


def triangulate_marks(calibrations, pixels, ray, project) -> dict[str, Any]:
    """Two-view midpoint triangulation with a per-camera reprojection check.

    On failure, ``suggestion`` is the point of the first mark's epipolar line in
    the second camera that is closest to the second mark (stored pixels).
    """

    first, second = calibrations
    a, u = ray(first, pixels[0])
    b, v = ray(second, pixels[1])
    sine = float(np.linalg.norm(np.cross(u, v)))
    result: dict[str, Any] = {"valid": False, "reprojection_error_px": [math.inf, math.inf]}
    if sine < math.sin(math.radians(LOCATE_MIN_RAY_ANGLE_DEG)):
        result["reason"] = "the two camera rays are almost parallel"
        return result
    distances = np.linalg.lstsq(np.column_stack((u, -v)), b - a, rcond=None)[0]
    point = None
    if min(distances) > 0:
        point = (a + distances[0] * u + b + distances[1] * v) / 2
        errors = []
        for calibration, pixel in ((first, pixels[0]), (second, pixels[1])):
            try:
                projected = project(calibration, point)
                errors.append(float(np.hypot(projected[0] - pixel[0], projected[1] - pixel[1])))
            except ValueError:
                errors.append(math.inf)
        result["reprojection_error_px"] = errors
        if max(errors) <= LOCATE_MAX_REPROJECTION_PX:
            result.update(valid=True, point=point.tolist())
            return result
        result["reason"] = "the two marks are not on the same physical point"
    else:
        result["reason"] = "the two rays meet behind a camera"
    result["suggestion"] = _epipolar_suggestion(first, a, u, second, pixels[1], project)
    return result


def auto_correct_marks(calibrations, pixels, suggestion) -> dict[str, Any] | None:
    """L1: the triangulation with the second mark moved to its epipolar suggestion.

    Returns the valid result with ``mark`` (the stored second pixel used) and
    ``correction_m`` (how far the second camera's line of sight moved at the measured
    point), or None when that is more than LOCATE_AUTO_CORRECT_M or still not valid.
    """

    from alphaapollo.domains.robotics.runtime.locate_geometry import _ray, project_point

    second = calibrations[1]
    mark = (
        int(round(min(max(suggestion[0], 0), second.width - 1))),
        int(round(min(max(suggestion[1], 0), second.height - 1))),
    )
    result = triangulate_marks(calibrations, [pixels[0], mark], _ray, project_point)
    if not result["valid"]:
        return None
    origin, direction = _ray(second, pixels[1])
    offset = np.asarray(result["point"]) - origin
    correction = float(np.linalg.norm(offset - (offset @ direction) * direction))
    if correction > LOCATE_AUTO_CORRECT_M:
        return None
    return {**result, "mark": mark, "correction_m": correction}


def _epipolar_suggestion(first, origin, direction, second, pixel, project):
    """Closest pixel to ``pixel`` on the image of the first ray in the second camera."""

    samples = []
    for depth in np.geomspace(0.05, 5.0, 400):
        try:
            x, y = project(second, origin + depth * direction)
        except ValueError:
            continue
        if 0 <= x < second.width and 0 <= y < second.height:
            samples.append((x, y))
    if not samples:
        return None
    points = np.asarray(samples)
    # Refine on the segment between the two nearest samples (the line is straight).
    distances = np.hypot(points[:, 0] - pixel[0], points[:, 1] - pixel[1])
    best = int(np.argmin(distances))
    candidates = [points[best]]
    for neighbour in (best - 1, best + 1):
        if 0 <= neighbour < len(points):
            p, q = points[best], points[neighbour]
            segment = q - p
            length = float(segment @ segment)
            if length > 0:
                t = float(np.clip((np.asarray(pixel) - p) @ segment / length, 0, 1))
                candidates.append(p + t * segment)
    chosen = min(candidates, key=lambda c: math.hypot(c[0] - pixel[0], c[1] - pixel[1]))
    return float(chosen[0]), float(chosen[1])


def _mark_image(png: bytes, pixel: tuple[int, int], suggestion: tuple[int, int] | None) -> bytes:
    """Draw the model's mark (red cross in a circle) and a suggestion (green ring)."""

    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(png)).convert("RGB")
    draw = ImageDraw.Draw(image)
    x, y = pixel
    draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(255, 0, 0), width=2)
    draw.line((x - 14, y, x - 4, y), fill=(255, 0, 0), width=2)
    draw.line((x + 4, y, x + 14, y), fill=(255, 0, 0), width=2)
    draw.line((x, y - 14, x, y - 4), fill=(255, 0, 0), width=2)
    draw.line((x, y + 4, x, y + 14), fill=(255, 0, 0), width=2)
    if suggestion is not None:
        sx, sy = suggestion
        draw.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), outline=(0, 255, 0), width=2)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _mark_image_many(png: bytes, items) -> bytes:
    """Several numbered marks on one image: (pixel, suggestion or None, label) each."""

    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(_mark_image(png, items[0][0], items[0][1]))).convert("RGB")
    for pixel, suggestion, _ in items[1:]:
        image = Image.open(io.BytesIO(_mark_image(_png_bytes(image), pixel, suggestion)))
    draw = ImageDraw.Draw(image)
    for (x, y), _, label in items:
        draw.text((x + 11, y - 22), label, fill=(255, 0, 0))
    return _png_bytes(image)


def _png_bytes(image) -> bytes:
    out = io.BytesIO()
    image.convert("RGB").save(out, format="PNG")
    return out.getvalue()


def outline_from_points(points: Sequence[Sequence[float]]) -> dict[str, Any]:
    """v1.2.4: the outline of one top face from two to four measured points.

    Two points are the ends of a long object: center between them, long axis along them.
    Three points are corners: the fourth corner completes the parallelogram at the
    corner whose angle is closest to a right angle. Four corners give the smallest
    rectangle around them (its sides follow one of the corner-to-corner directions).
    z is the points' mean height (the top face). long_axis_yaw is in (-pi/2, pi/2].
    """

    pts = np.asarray(points, dtype=float)
    z = float(pts[:, 2].mean())
    xy = pts[:, :2]
    if len(xy) == 2:
        delta = xy[1] - xy[0]
        center, length, width = xy.mean(axis=0), float(np.linalg.norm(delta)), None
        yaw = math.atan2(delta[1], delta[0])
    else:
        if len(xy) == 3:
            e1, e2 = xy[1] - xy[0], xy[2] - xy[0]
            if abs(float(e1[0] * e2[1] - e1[1] * e2[0])) > 1e-9:

                def _cos(i: int) -> float:
                    a, b = xy[(i + 1) % 3] - xy[i], xy[(i + 2) % 3] - xy[i]
                    return abs(float(a @ b)) / max(
                        float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9
                    )

                corner = min(range(3), key=_cos)
                xy = np.vstack([xy, xy[(corner + 1) % 3] + xy[(corner + 2) % 3] - xy[corner]])
        best = None
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                d = xy[j] - xy[i]
                if np.linalg.norm(d) < 1e-9:
                    continue
                u = d / np.linalg.norm(d)
                v = np.asarray([-u[1], u[0]])
                a, b = xy @ u, xy @ v
                area = (a.max() - a.min()) * (b.max() - b.min())
                if best is None or area < best[0] - 1e-12:
                    best = (area, u, v, a, b)
        if best is None:
            center, length, width, yaw = xy.mean(axis=0), 0.0, 0.0, 0.0
        else:
            _, u, v, a, b = best
            extent_u, extent_v = float(a.max() - a.min()), float(b.max() - b.min())
            mid_u, mid_v = (a.max() + a.min()) / 2, (b.max() + b.min()) / 2
            center = mid_u * u + mid_v * v
            axis = u if extent_u >= extent_v else v
            length, width = max(extent_u, extent_v), min(extent_u, extent_v)
            yaw = math.atan2(axis[1], axis[0])
    if yaw <= -math.pi / 2:
        yaw += math.pi
    elif yaw > math.pi / 2:
        yaw -= math.pi
    outline: dict[str, Any] = {
        "center": _rounded([float(center[0]), float(center[1]), z], 4),
        "long_axis_yaw": round(yaw, 3),
        "length_m": round(length, 4),
    }
    if width is not None:
        outline["width_m"] = round(width, 4)
    return outline


class SingleViewClient:
    """HTTP client of a single-view locate service (``examples/robotics/services``).

    The service receives one RGB image with its calibration, one pixel and the table
    height, and returns the world point on the line of sight of that pixel. It sees
    nothing else of the episode.
    """

    def __init__(self, url: str, *, timeout_s: float = SINGLE_VIEW_TIMEOUT_S) -> None:
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError("the single-view locate service needs an http(s) URL")
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def __call__(
        self,
        *,
        image_png,
        intrinsics,
        extrinsics,
        pixel,
        table_height_m,
        cache_key,
        timeout_s: float | None = None,
    ):
        """``timeout_s`` (the episode's remaining time) only shortens the client's own."""

        import urllib.request

        body = json.dumps(
            {
                "image_png_b64": base64.b64encode(image_png).decode("ascii"),
                "intrinsics": np.asarray(intrinsics, dtype=float).tolist(),
                "extrinsics": np.asarray(extrinsics, dtype=float).tolist(),
                "pixel": list(pixel),
                "table_height_m": float(table_height_m),
                "cache_key": cache_key,
            }
        ).encode()
        request = urllib.request.Request(
            self.url + "/locate", data=body, headers={"Content-Type": "application/json"}
        )
        timeout = self.timeout_s if timeout_s is None else min(self.timeout_s, timeout_s)
        # The service is addressed directly: an http_proxy in the environment must not
        # receive the image, and cannot reach a loopback service anyway.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read())

    def health(self, *, timeout_s: float = SINGLE_VIEW_HEALTH_TIMEOUT_S) -> dict[str, str]:
        """The service's model identity from ``GET /health``; raise if it has none.

        Checked at run start (the identity goes into the method identity, the URL does
        not) and at every episode start (an episode against a dead or swapped service is
        infrastructure-invalid, not a model failure).
        """

        import urllib.request

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(self.url + "/health", timeout=timeout_s) as response:
                reply = json.loads(response.read())
        except Exception as error:
            raise SingleViewServiceError(
                f"single-view locate service {self.url} did not answer /health: "
                f"{type(error).__name__}: {error}"
            ) from error
        return service_identity(reply, url=self.url)


class SingleViewServiceError(RuntimeError):
    """The single-view locate service is unreachable or does not speak its protocol."""


_SHA256 = re.compile(r"[0-9a-f]{64}")


def service_identity(reply: Any, *, url: str = "the single-view locate service") -> dict[str, str]:
    """``{model, weights_sha256, code_sha256}`` of a ``/health`` reply, or raise."""

    if not isinstance(reply, Mapping) or reply.get("ok") is not True:
        raise SingleViewServiceError(f"{url} /health is not ok: {reply!r:.200}")
    model = reply.get("model")
    if not isinstance(model, str) or not model.strip():
        raise SingleViewServiceError(f"{url} /health names no model")
    identity = {"model": model}
    for key in ("weights_sha256", "code_sha256"):
        value = reply.get(key)
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise SingleViewServiceError(f"{url} /health has no {key} (64 hex digits)")
        identity[key] = value
    return identity
