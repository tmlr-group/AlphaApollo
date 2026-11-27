"""RoboDojo default agent toolset v0: observe, locate, move, grasp, release, wait, finish.

The toolset is opt-in (``driver.options.toolset``) and owns, for one episode:

* seven tool descriptions written to one template (what, when, call, returns,
  limits, what a result does not prove), with every number generated from the
  constants below so the text and the implementation cannot disagree;
* the per-turn text the model reads (a short state block, see ``project``) and
  the images attached to it (``image_blocks``);
* the one system prompt shared by every task (``system_prompt``).

Only public observations reach the model: RGB, the official 14-dim robot state
(and the grasp-site pose computed from it), camera calibration and the measured
effect of actions. No result carries task success, a score or an object pose.
Existing tools, catalogs and configurations are untouched.

``robodojo_default_v1`` keeps the seven tools (names, schemas, behaviour) and changes
what the model reads: shorter descriptions that state one tool's contract, and a
system prompt built by ``build_system_prompt`` that also covers the general tools
(``GENERAL_TOOL_IDS``, served by the episode workspace) and the installed skills. The
v0 texts, and therefore the v0 identities, do not change.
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

TOOLSET_ID = "robodojo_default_v0"
# Ablation: locate also measures one marked pixel from a single camera (monocular metric
# depth from RGB, scaled by the table plane). Everything else is the default toolset.
TOOLSET_SINGLE_VIEW_ID = "robodojo_default_v0_single_view"
# Ablation: one pick_and_place call runs approach, descent, grasp, lift check, carry,
# placement and release with the same motion and gripper handlers.
TOOLSET_PICK_PLACE_ID = "robodojo_default_v0_pick_place"
V0_TOOLSET_IDS = (TOOLSET_ID, TOOLSET_SINGLE_VIEW_ID, TOOLSET_PICK_PLACE_ID)
# v1: the same seven robot tools with de-duplicated descriptions, the general tools of a
# coding agent next to them and a system prompt that covers both. Its single-view
# variant changes locate exactly as the v0 one does.
TOOLSET_V1_ID = "robodojo_default_v1"
TOOLSET_V1_SINGLE_VIEW_ID = "robodojo_default_v1_single_view"
V1_TOOLSET_IDS = (TOOLSET_V1_ID, TOOLSET_V1_SINGLE_VIEW_ID)
# v1.1: v1's tools and descriptions; its prompt writes a program only for operations
# on measured targets, says that a program is stopped at its first failed grasp or
# move (the relay's robot_cli.stop_after_failure), and drops the notes/ line.
TOOLSET_V1_1_ID = "robodojo_default_v1_1"
TOOLSET_V1_1_SINGLE_VIEW_ID = "robodojo_default_v1_1_single_view"
V1_1_TOOLSET_IDS = (TOOLSET_V1_1_ID, TOOLSET_V1_1_SINGLE_VIEW_ID)
# v1.1 + vla_act: the deployed RoboDojo VLA policy (Pi0.5) drives both arms for a bounded
# number of control steps. The v1.1 prompt gains two lines; everything else, including
# what programs can call through the robot module (not vla_act), is v1.1.
TOOLSET_V1_1_VLA_ID = "robodojo_default_v1_1_vla"
# Toolsets whose prompt is the v1.1 one (with the vla_act lines for TOOLSET_V1_1_VLA_ID).
V1_1_PROMPT_TOOLSET_IDS = (*V1_1_TOOLSET_IDS, TOOLSET_V1_1_VLA_ID)
# v1.2: v1.1 with three task-independent changes from the r001 analysis (GPT, fast10):
# "precision" only for the last centimetres before contact and the grasp-check lift
# (move description and the pick steps), and contact = false explained as "nothing, or
# an object thinner than CONTACT_MIN_OPENING_M" with a short lift to tell them apart
# (grasp description and the pick steps). Everything else is v1.1's.
TOOLSET_V1_2_ID = "robodojo_default_v1_2"
# v1.2.1: v1.1 with execution changes that need no new parameter (distance-based move
# budget M1, automatic slowdown M2, gripper stops when settled G1, small locate
# corrections applied L1) and v1.2's thin-object contact text (B). v1.2's profile
# advice (A) is not kept.
TOOLSET_V1_2_1_ID = "robodojo_default_v1_2_1"
# v1.2.2: v1.2.1 with three fixes of its measured regressions (r003): a move that stops
# within the arm's predicted reach limit is reached, not stalled; release waits for a
# released object to land; a grasp settles only after two steady steps.
TOOLSET_V1_2_2_ID = "robodojo_default_v1_2_2"
# v1.2.3: v1.2.2 plus a straight departure after a release: the next move of that arm that
# goes back and sideways first backs out along the gripper axis, so the open fingers do
# not sweep the object just let go (r003/r006/r010 T10 sweeps, G-4 and M-6).
TOOLSET_V1_2_3_ID = "robodojo_default_v1_2_3"
# v1.2.4: v1.2.3 plus several points per locate call (L3) and, on request, the outline of
# one object's top face from them (L7 without a grasp suggestion; geo ablation r007).
TOOLSET_V1_2_4_ID = "robodojo_default_v1_2_4"
# Experiment on v1.2.4 (skills and programs goal, C6), never a default: while an arm holds
# an object its results say how far the fingers closed since the grasp and flag a suspected
# slip, and a move result gives the signed residual to its target (ToolBehavior.grip_watch),
# so that a program can check these without images. One sentence in "Work from evidence"
# names them; tools and descriptions are v1.2.4's.
TOOLSET_V1_2_4_GRIPWATCH_ID = "robodojo_default_v1_2_4_gripwatch"
# Ablation on v1.2.4: the state block says when, at the episode's own pace, the time left
# ends before the steps left (ToolBehavior.time_pace). Tools and prompt as in v1.2.4.
TOOLSET_V1_2_4_TIME_PACE_ID = "robodojo_default_v1_2_4_time_pace"
# Skills and programs goal on v1.2.4: tools, descriptions and execution as in v1.2.4; only the
# prompt's "Workspace and programs" section and one line of "Pick, carry, place" change.
# "programs" (P1, the default since 11-26) runs fixed sequences of three or more operations
# on measured points as one program, with the robot interface inline and short programs as
# heredocs; "programs_forced" (P3, diagnostic only, never a default) runs every move, grasp,
# release and wait in a program (prompt-forced; the tools stay granted).
TOOLSET_V1_2_4_PROGRAMS_ID = "robodojo_default_v1_2_4_programs"
TOOLSET_V1_2_4_PROGRAMS_FORCED_ID = "robodojo_default_v1_2_4_programs_forced"
# Composed toolsets on P1 (programs on v1.2.4): opt-in VLA policy and/or single-view locate.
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
    TOOLSET_V1_2_4_PROGRAMS_FORCED_ID,
    *V1_2_4_PROGRAMS_COMPOSED_TOOLSET_IDS,
)
VLA_TOOLSET_IDS = (
    TOOLSET_V1_1_VLA_ID,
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
V1_2_TOOLSET_IDS = (TOOLSET_V1_2_ID,)
V1_2_1_TOOLSET_IDS = (
    TOOLSET_V1_2_1_ID,
    TOOLSET_V1_2_2_ID,
    TOOLSET_V1_2_3_ID,
    TOOLSET_V1_2_4_ID,
    TOOLSET_V1_2_4_GRIPWATCH_ID,
    TOOLSET_V1_2_4_TIME_PACE_ID,
    *V1_2_4_PROGRAMS_TOOLSET_IDS,
    TOOLSET_GENERAL_V1_2_4_ID,
)
# Toolsets whose prompt states the relay's stop after a failed grasp or move.
PROGRAM_STOP_TOOLSET_IDS = (*V1_1_PROMPT_TOOLSET_IDS, *V1_2_TOOLSET_IDS, *V1_2_1_TOOLSET_IDS)
# Toolsets whose prompt is built from the grant (general tools, skills).
V1_FAMILY_TOOLSET_IDS = (
    *V1_TOOLSET_IDS,
    *V1_1_PROMPT_TOOLSET_IDS,
    *V1_2_TOOLSET_IDS,
    *V1_2_1_TOOLSET_IDS,
)
SINGLE_VIEW_TOOLSET_IDS = (
    TOOLSET_SINGLE_VIEW_ID,
    TOOLSET_V1_SINGLE_VIEW_ID,
    TOOLSET_V1_1_SINGLE_VIEW_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID,
)
TOOLSET_IDS = (
    *V0_TOOLSET_IDS,
    *V1_TOOLSET_IDS,
    *V1_1_PROMPT_TOOLSET_IDS,
    *V1_2_TOOLSET_IDS,
    *V1_2_1_TOOLSET_IDS,
)
TOOL_IDS = ("observe", "locate", "move", "grasp", "release", "wait", "finish")
PICK_PLACE_TOOL_ID = "pick_and_place"
VLA_TOOL_ID = "vla_act"
# General tools of v1: Pi's own four, served by the episode workspace (which owns their
# descriptions and execution). A v1 grant carries all of them or none (robot tools only).
GENERAL_TOOL_IDS = ("read", "bash", "edit", "write")
# Not granted with v1: bash runs these commands in the episode container.
UNGRANTED_GENERAL_TOOL_IDS = ("grep", "find", "ls")
TOOL_IDS_BY_TOOLSET = {
    TOOLSET_ID: TOOL_IDS,
    TOOLSET_SINGLE_VIEW_ID: TOOL_IDS,
    TOOLSET_PICK_PLACE_ID: (*TOOL_IDS[:-1], PICK_PLACE_TOOL_ID, "finish"),
    TOOLSET_V1_ID: TOOL_IDS,
    TOOLSET_V1_SINGLE_VIEW_ID: TOOL_IDS,
    TOOLSET_V1_1_ID: TOOL_IDS,
    TOOLSET_V1_1_SINGLE_VIEW_ID: TOOL_IDS,
    TOOLSET_V1_1_VLA_ID: (*TOOL_IDS[:-1], VLA_TOOL_ID, "finish"),
    TOOLSET_V1_2_ID: TOOL_IDS,
    TOOLSET_V1_2_1_ID: TOOL_IDS,
    TOOLSET_V1_2_2_ID: TOOL_IDS,
    TOOLSET_V1_2_3_ID: TOOL_IDS,
    TOOLSET_V1_2_4_ID: TOOL_IDS,
    TOOLSET_V1_2_4_GRIPWATCH_ID: TOOL_IDS,
    TOOLSET_V1_2_4_TIME_PACE_ID: TOOL_IDS,
    TOOLSET_V1_2_4_PROGRAMS_ID: TOOL_IDS,
    TOOLSET_V1_2_4_PROGRAMS_FORCED_ID: TOOL_IDS,
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: (*TOOL_IDS[:-1], VLA_TOOL_ID, "finish"),
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: TOOL_IDS,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: (*TOOL_IDS[:-1], VLA_TOOL_ID, "finish"),
    TOOLSET_GENERAL_V1_2_4_ID: TOOL_IDS,
}
EXECUTABLE_TOOL_IDS = (*TOOL_IDS[:-1], PICK_PLACE_TOOL_ID, VLA_TOOL_ID)
# The tool an ablation is about. Its variant cannot be granted without it: the prompt and
# the method identity would then name a tool the model does not have.
REQUIRED_TOOL_IDS_BY_TOOLSET = {
    TOOLSET_ID: (),
    TOOLSET_SINGLE_VIEW_ID: ("locate",),
    TOOLSET_PICK_PLACE_ID: (PICK_PLACE_TOOL_ID,),
    TOOLSET_V1_ID: (),
    TOOLSET_V1_SINGLE_VIEW_ID: ("locate",),
    TOOLSET_V1_1_ID: (),
    TOOLSET_V1_1_SINGLE_VIEW_ID: ("locate",),
    TOOLSET_V1_1_VLA_ID: (VLA_TOOL_ID,),
    TOOLSET_V1_2_ID: (),
    TOOLSET_V1_2_1_ID: (),
    TOOLSET_V1_2_2_ID: (),
    TOOLSET_V1_2_3_ID: (),
    TOOLSET_V1_2_4_ID: (),
    TOOLSET_V1_2_4_GRIPWATCH_ID: (),
    TOOLSET_V1_2_4_TIME_PACE_ID: (),
    TOOLSET_V1_2_4_PROGRAMS_ID: (),
    TOOLSET_V1_2_4_PROGRAMS_FORCED_ID: (),
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: (VLA_TOOL_ID,),
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: ("locate",),
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: ("locate", VLA_TOOL_ID),
    TOOLSET_GENERAL_V1_2_4_ID: (),
}
TOOLSET_VERSION = "v0"
TOOLSET_V1_VERSION = "v1"
TOOLSET_V1_1_VERSION = "v1.1"
TOOLSET_V1_2_VERSION = "v1.2"
TOOLSET_V1_2_1_VERSION = "v1.2.1"
V1_2_1_VERSION_BY_TOOLSET = {
    TOOLSET_V1_2_1_ID: "v1.2.1",
    TOOLSET_V1_2_2_ID: "v1.2.2",
    TOOLSET_V1_2_3_ID: "v1.2.3",
    TOOLSET_V1_2_4_ID: "v1.2.4",
    TOOLSET_V1_2_4_GRIPWATCH_ID: "v1.2.4",
    TOOLSET_V1_2_4_TIME_PACE_ID: "v1.2.4",
    TOOLSET_V1_2_4_PROGRAMS_ID: "v1.2.4",
    TOOLSET_V1_2_4_PROGRAMS_FORCED_ID: "v1.2.4",
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: "v1.2.4",
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: "v1.2.4",
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: "v1.2.4",
    TOOLSET_GENERAL_V1_2_4_ID: "v1.2.4",
}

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
# grip_watch (C6): a held object is suspected to slip once the fingers have closed this
# much since the grasp. A rigid object between the pads holds them where the grasp
# settled (GRIPPER_SETTLED_M, 0.2 mm per step, at 0.1 mm resolution); when it slides out
# the fingers close further. Half of CONTACT_MIN_OPENING_M: ten times that settle step,
# twenty units of the reported opening, and flagged before an empty close. Offline on r015-r027 (GPT, 449 lifted holds,
# 41 drops in simulator truth) it flagged all 41 drops, 18 of them one to five actions
# before the drop; 55 of 408 holds without a drop were flagged, 34 of them with the object
# moved at least 1 cm or turned at least 15 degrees in the hand (1 mm: 82 flagged, 20
# early; 3 mm: 28 flagged, 13 early).
SLIP_SUSPECT_CLOSING_M = CONTACT_MIN_OPENING_M / 2
WAIT_MAX_STEPS = 40
PICK_CLEARANCE_M = 0.10  # approach and retreat height above the pick and place points
PICK_DEFAULT_DEPTH_M = 0.02  # grasp site below the measured top surface
PICK_MAX_DEPTH_M = 0.08
PICK_LIFT_M = 0.05
PICK_MOVE_CALLS = 3  # move calls per stage while it stops at max_steps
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
VLA_INSTRUCTION_MAX_CHARS = 300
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
# Tool descriptions (template: what / when / call / returns / limits / not-proof)
# ---------------------------------------------------------------------------

_A = PROFILES["approach"]
_P = PROFILES["precision"]

OBSERVE_DESCRIPTION = f"""Take RGB images and read the robot state at the current moment. Nothing moves and no
control steps are used.

When to use: at the start of the episode, and whenever the camera you need was not in
the last result (action results attach only the head camera and the wrist camera of
each arm that acted). Do not call it to re-read numbers that the last result already
gave you.

Call: {{"cameras": ["head", "left_wrist"]}}. Omit cameras to get all three
(head, left_wrist, right_wrist).

Returns one {IMAGE_WIDTH}x{IMAGE_HEIGHT} image per camera, and:
- arms.left / arms.right:
  - pose: [x, y, z, roll, pitch, yaw] of the grasp site in the world frame, metres and
    radians, the same convention as move.
  - opening_m: measured gap between the finger pads, from 0 (closed) to {_fmt(GRIPPER_MAX_OPENING_M)} (open).
  - home_pose: the pose this arm had at the start of the episode.
- steps_remaining, seconds_remaining.

After any action, wrist images from before that action are out of date. locate
refuses pixels from an out-of-date image and tells you to observe again."""

LOCATE_DESCRIPTION = f"""Measure the 3D world position of one physical point by marking it in two cameras.
It triangulates from RGB and camera calibration. No control steps are used.

When to use: before any move that depends on where something is. Never estimate
coordinates from an image by eye.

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
- When valid is false, suggestion: the pixel in the second camera that agrees with
  your first mark and is closest to your second mark. Look at that pixel in the
  marked image. If it lies on the same feature, call locate again with it. If it does
  not, the first mark is on something else: choose another feature.
- When the second camera cannot see the first mark's point at all, there is no
  suggestion and the reason says so: use a camera that sees the point.
- The same marks on the same images always give the same result; such a repeat is
  reported with repeated and a note.

The point lies on a visible surface. It is not the centre of the object and it is not
a grasp pose. Add your own offset for the size of the object."""

LOCATE_SINGLE_VIEW_DESCRIPTION = f"""Measure the 3D world position of one physical point. Mark it in one camera, or in
two cameras for a triangulated measurement. No control steps are used.

When to use: before any move that depends on where something is. Never estimate
coordinates from an image by eye.

One camera: {{"points": [{{"camera": "head", "x": 430, "y": 290}}]}}
- The depth along that pixel comes from a monocular depth model on the RGB image,
  scaled so that the table top lies at its known height. Typical error is about 1 cm,
  a few cm at object edges and on thin or tall objects.
- Mark the middle of the object's visible top surface, not an edge.
Two cameras: {{"points": [{{"camera": "head", "x": 430, "y": 290}},
                         {{"camera": "left_wrist", "x": 185, "y": 400}}]}}
- Both marks must be on the SAME physical point (a corner, an edge crossing or a
  printed mark). Use this when the one-camera result looks wrong.
- x is the column (0 to {IMAGE_WIDTH - 1}, left to right), y is the row (0 to {IMAGE_HEIGHT - 1}, top to bottom).
- Images must be from the latest result for that camera.

Returns:
- valid: true or false; method: "single_view" or "two_view".
- point: [x, y, z] in metres. Present only when valid is true.
- Two cameras: reprojection_error_px (valid needs at most {_fmt(LOCATE_MAX_REPROJECTION_PX)} px in both) and,
  when valid is false, a suggestion in the second camera, as before.
- The marked image(s). Check that each mark sits on the feature you meant.

The point lies on a visible surface. It is not the centre of the object and it is not
a grasp pose. Add your own offset for the size of the object."""

MOVE_DESCRIPTION = f"""Move one or both grippers to absolute target poses. The motion is a straight-line
interpolation with no collision avoidance.

When to use: for every arm motion (approach above a target, descend, lift, carry,
return home). Use separate calls when the next part depends on what the first part
did, for example lift, check the images, then carry.

Call: {{"targets": [{{"arm": "left", "pose": [-0.34, -0.10, 0.94, 0, 1.5708, 1.1]}}],
       "profile": "approach"}}
- pose is [x, y, z, roll, pitch, yaw] of the grasp site (the midpoint between the two
  finger pads) in the world frame: metres, and fixed-axis XYZ angles in radians,
  R = Rz(yaw) Ry(pitch) Rx(roll). All six numbers are required.
- To move without turning, copy roll, pitch, yaw from the arm's current pose. To turn
  in place, copy x, y, z.
- pitch = 1.5708 points the fingers straight down. yaw then turns the gripper about
  the vertical axis.
- profile "approach" (default): steps of up to {_fmt(_A["step_m"])} m, arrives within {_fmt(_A["tol_m"])} m and
  {_fmt(_A["tol_rad"])} rad. Use it in free space.
- profile "precision": steps of up to {_fmt(_P["step_m"])} m, arrives within {_fmt(_P["tol_m"])} m. Use it for
  the last few centimetres before contact and for the first lift with a load.
- Two targets in one call move both arms at the same time. An arm that is not listed
  holds still. Grippers keep their current open or closed command.
- max_steps: 1 to {MOVE_MAX_STEPS} control steps (default {MOVE_MAX_STEPS}).

Returns for each listed arm: pose_reached, pose (measured), position_error_m,
orientation_error_rad; and for the call: steps_used, stop_reason.
- "reached": every listed arm arrived.
- "max_steps": the budget ran out first. If the error got smaller, call again with
  the same target.
- "stalled": the arm stopped making progress, so something may be in the way. Do not
  push harder. Move back to clear space, look, and change the route.
- "unreachable": no joint solution for this pose, and nothing moved. Try the other
  arm, a pose closer to that arm's base, or a different orientation.
- "episode_ended": the episode is over.

pose_reached means the gripper is at the pose. It does not mean that it touches or
holds anything."""

GRASP_DESCRIPTION = f"""Close the gripper of one or both arms. The arms do not move.

When to use: when the open fingers are on both sides of the object, at the height
where you want to hold it.

Call: {{"arms": ["left"]}}. Optional steps: 1 to {GRIPPER_MAX_STEPS} control steps (default {GRIPPER_DEFAULT_STEPS}).

Returns for each arm:
- opening_m: the measured gap after closing.
- contact: true when the fingers stopped before closing fully, so something is
  between them; false when they closed fully and nothing was grasped.

contact = true does not prove a secure grasp. Next, lift 0.03 to 0.05 m with
move profile "precision" and check in the images that the object left its support
together with the gripper. If contact is false, release, locate the object again
and correct the pose."""

RELEASE_DESCRIPTION = f"""Open the gripper of one or both arms. The arms do not move.

When to use: to let go of an object once it is in place and supported, and to open
the gripper before approaching an object.

Call: {{"arms": ["left"]}}. Optional opening_m (0 to {_fmt(GRIPPER_MAX_OPENING_M)}) opens only that far, for
tight places; omit it to open fully. Optional steps: 1 to {GRIPPER_MAX_STEPS} (default {GRIPPER_DEFAULT_STEPS}).

Returns for each arm: opening_m, the measured gap after opening.

After releasing, move the gripper clear and check in the images that the object
stayed where you put it."""

WAIT_DESCRIPTION = f"""Let time pass. The robot holds still for a number of control steps while the scene
keeps moving.

When to use: only when the task requires waiting, for example while another arm or
a conveyor is moving, or until an object or liquid has settled. Do not use it when
there is nothing to wait for: it uses up control steps.

Call: {{"steps": 20}}. 1 to {WAIT_MAX_STEPS} control steps.

Returns the head image after waiting, steps_used and stop_reason."""

PICK_PLACE_DESCRIPTION = f"""Pick up one object and put it down somewhere else in a single call, with one arm.
The fingers point straight down for the whole call.

Call: {{"arm": "left", "pick": [x, y, z], "place": [x, y, z], "yaw": 1.57}}
- pick: a measured point on the top surface of the object (from locate).
- place: a measured point on the surface the object should stand on (from locate).
- yaw: the gripper heading in radians; the fingers close along the gripper's local y,
  so choose the yaw that closes them across the object's narrow side.
- Optional: grasp_depth_m (default {_fmt(PICK_DEFAULT_DEPTH_M)}, at most {_fmt(PICK_MAX_DEPTH_M)}): how far below the
  pick point to hold the object. object_height_m: height of the object; by default the
  pick point's height above the table. place_yaw: heading at the destination
  (default yaw).

What it does: open; move {_fmt(PICK_CLEARANCE_M)} m above the pick point; descend; close; lift {_fmt(PICK_LIFT_M)} m and
check that the fingers still hold something; carry {_fmt(PICK_CLEARANCE_M)} m above the place point; descend
until the object would touch the surface; open; rise {_fmt(PICK_CLEARANCE_M)} m.

Returns: result ("placed" or the stage that failed: approach_pick, descend_pick,
grasp, lift, carry, descend_place, release, retreat), reason, each stage's stop_reason
and steps, steps_used, the measured arm state, and current images of the head and that
arm's wrist camera. On a failed grasp or lift it opens the gripper and rises again
before returning. It does not check where the object ended up: look at the images."""

FINISH_DESCRIPTION = """End the episode.

When to use: only after every requirement in the task description is confirmed by
current observations, the grippers are open and each arm is back at its home_pose.
Difficulty, partial completion and failed attempts are not reasons to finish.

Call: {"status": "success", "summary": "<the observations that confirm completion>"}.
status is "success", "failure" or "stuck".

The environment decides the official outcome. This call does not change it and
returns no result."""

_SOURCE = "AlphaApollo RoboDojo default toolset v0"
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
        source=_SOURCE,
    ),
    ToolSpec(
        tool_id="locate",
        description=LOCATE_DESCRIPTION,
        parameters=_schema(
            {
                "points": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": _schema(
                        {
                            "camera": {"type": "string", "enum": list(CAMERAS)},
                            "x": {"type": "integer"},
                            "y": {"type": "integer"},
                        },
                        ("camera", "x", "y"),
                    ),
                }
            },
            ("points",),
        ),
        source=_SOURCE,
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
        source=_SOURCE,
    ),
    ToolSpec(
        tool_id="grasp",
        description=GRASP_DESCRIPTION,
        parameters=_schema({"arms": _ARMS, "steps": {"type": "integer"}}, ("arms",)),
        source=_SOURCE,
    ),
    ToolSpec(
        tool_id="release",
        description=RELEASE_DESCRIPTION,
        parameters=_schema(
            {"arms": _ARMS, "opening_m": {"type": "number"}, "steps": {"type": "integer"}},
            ("arms",),
        ),
        source=_SOURCE,
    ),
    ToolSpec(
        tool_id="wait",
        description=WAIT_DESCRIPTION,
        parameters=_schema({"steps": {"type": "integer"}}, ("steps",)),
        source=_SOURCE,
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
    source=_SOURCE,
    adaptations=("Handled by RobotEnvironment, not by a model provider.",),
)
SPECS_BY_ID = {spec.tool_id: spec for spec in (*TOOL_SPECS, FINISH_SPEC)}


def _single_view_locate_spec() -> ToolSpec:
    base = SPECS_BY_ID["locate"]

    def thaw(value):
        if isinstance(value, Mapping):
            return {key: thaw(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [thaw(item) for item in value]
        return value

    parameters = thaw(base.parameters)
    parameters["properties"]["points"]["minItems"] = 1
    return ToolSpec(
        tool_id="locate",
        description=LOCATE_SINGLE_VIEW_DESCRIPTION,
        parameters=parameters,
        source=_SOURCE,
    )


_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
PICK_PLACE_SPEC = ToolSpec(
    tool_id=PICK_PLACE_TOOL_ID,
    description=PICK_PLACE_DESCRIPTION,
    parameters=_schema(
        {
            "arm": _ARM,
            "pick": _POINT,
            "place": _POINT,
            "yaw": {"type": "number"},
            "place_yaw": {"type": "number"},
            "grasp_depth_m": {"type": "number"},
            "object_height_m": {"type": "number"},
        },
        ("arm", "pick", "place", "yaw"),
    ),
    source=_SOURCE,
)

# ---------------------------------------------------------------------------
# v1 tool descriptions: one tool's contract each
# ---------------------------------------------------------------------------
# A v1 description states what the tool does, its parameters, what it returns and what
# that result does not prove. Procedure across tools and facts about the robot and the
# scene are in the v1 system prompt only. Four rules that models break most stay in
# both places on purpose: a call that ran is not a physical effect (every "does not
# prove" paragraph), reaching is not contact and contact is not a secure grasp (move,
# grasp), no coordinates by eye (locate), and pitch = 1.5708 points the fingers down
# (move). Schemas and behaviour are those of v0.

OBSERVE_V1_DESCRIPTION = f"""Take RGB images and read the robot state at the current moment. Nothing moves and no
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

LOCATE_V1_DESCRIPTION = f"""Measure the 3D world position of one physical point by marking it in two cameras.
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
- When valid is false, suggestion: the pixel in the second camera that agrees with
  your first mark and is closest to your second mark. Look at that pixel in the
  marked image. If it lies on the same feature, call locate again with it. If it does
  not, the first mark is on something else: choose another feature.
- When the second camera cannot see the first mark's point at all, there is no
  suggestion and the reason says so.
- The same marks on the same images always give the same result; such a repeat is
  reported with repeated and a note.

The point lies on a visible surface. It is not the centre of the object and it is not
a grasp pose. Never estimate coordinates from an image by eye."""

LOCATE_V1_SINGLE_VIEW_DESCRIPTION = f"""Measure the 3D world position of one physical point. Mark it in one camera, or in
two cameras for a triangulated measurement. No control steps are used.

One camera: {{"points": [{{"camera": "head", "x": 430, "y": 290}}]}}
- The depth along that pixel comes from a monocular depth model on the RGB image,
  scaled so that the table top lies at its known height. Typical error is about 1 cm,
  a few cm at object edges and on thin or tall objects.
- Mark the middle of the object's visible top surface, not an edge.
Two cameras: {{"points": [{{"camera": "head", "x": 430, "y": 290}},
                         {{"camera": "left_wrist", "x": 185, "y": 400}}]}}
- Both marks must be on the SAME physical point (a corner, an edge crossing or a
  printed mark). Use this when the one-camera result looks wrong.
- x is the column (0 to {IMAGE_WIDTH - 1}, left to right), y is the row (0 to {IMAGE_HEIGHT - 1}, top to bottom).
- Images must be from the latest result for that camera.

Returns:
- valid: true or false; method: "single_view" or "two_view".
- point: [x, y, z] in metres. Present only when valid is true.
- Two cameras: reprojection_error_px (valid needs at most {_fmt(LOCATE_MAX_REPROJECTION_PX)} px in both) and, when
  valid is false, suggestion: the pixel in the second camera that agrees with your
  first mark and is closest to your second mark.
- The marked image(s). Check that each mark sits on the feature you meant.

The point lies on a visible surface. It is not the centre of the object and it is not
a grasp pose. Never estimate coordinates from an image by eye."""

MOVE_V1_DESCRIPTION = f"""Move one or both grippers to absolute target poses. The motion is a straight-line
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
- profile "approach" (default): steps of up to {_fmt(_A["step_m"])} m, arrives within {_fmt(_A["tol_m"])} m and
  {_fmt(_A["tol_rad"])} rad. For free space.
- profile "precision": steps of up to {_fmt(_P["step_m"])} m, arrives within {_fmt(_P["tol_m"])} m. For motion
  close to contact or with a load.
- Two targets in one call move both arms at the same time. An arm that is not listed
  holds still. Grippers keep their current open or closed command.
- max_steps: 1 to {MOVE_MAX_STEPS} control steps (default {MOVE_MAX_STEPS}).

Returns for each listed arm: pose_reached, pose (measured), position_error_m,
orientation_error_rad; and for the call: steps_used, stop_reason.
- "reached": every listed arm arrived.
- "max_steps": the budget ran out first. If the error got smaller, the same target
  can be sent again.
- "stalled": the arm stopped making progress. This does not prove contact and does
  not say what is in the way.
- "unreachable": no joint solution for this pose, and nothing moved.
- "episode_ended": the episode is over.

pose_reached means the gripper is at the pose. It does not mean that it touches or
holds anything."""

GRASP_V1_DESCRIPTION = f"""Close the gripper of one or both arms. The arms do not move.

Call: {{"arms": ["left"]}}. Optional steps: 1 to {GRIPPER_MAX_STEPS} control steps (default {GRIPPER_DEFAULT_STEPS}).

Returns for each arm:
- opening_m: the measured gap after closing.
- contact: true when the fingers stopped before closing fully, so something is
  between them; false when they closed fully and nothing was grasped.

contact = true does not prove a secure grasp. Only a short lift in which the object
leaves its support together with the gripper does."""

RELEASE_V1_DESCRIPTION = f"""Open the gripper of one or both arms. The arms do not move.

Call: {{"arms": ["left"]}}. Optional opening_m (0 to {_fmt(GRIPPER_MAX_OPENING_M)}) opens only that far, for
tight places; omit it to open fully. Optional steps: 1 to {GRIPPER_MAX_STEPS} (default {GRIPPER_DEFAULT_STEPS}).

Returns for each arm: opening_m, the measured gap after opening.

An open gripper does not prove that the object stayed where it was put."""

WAIT_V1_DESCRIPTION = f"""Let time pass. The robot holds still for a number of control steps while the scene
keeps moving. The steps count against the episode's step limit, so it is only for
something that is still moving or settling.

Call: {{"steps": 20}}. 1 to {WAIT_MAX_STEPS} control steps.

Returns the head image after waiting, steps_used and stop_reason."""

# The one deliberate duplicate in v1: the condition for finish repeats the prompt's
# Finish rule, because ending the episode early was a frequent failure.
FINISH_V1_DESCRIPTION = """End the episode.

When to use: only after every requirement in the task description is confirmed by
current observations, the grippers are open and each arm is back at its home_pose.
Difficulty, partial completion and failed attempts are not reasons to finish.

Call: {"status": "success", "summary": "<the observations that confirm completion>"}.
status is "success", "failure" or "stuck".

The environment decides the official outcome. This call does not change it and
returns no result."""

_V1_SOURCE = "AlphaApollo RoboDojo default toolset v1"
V1_DESCRIPTIONS = {
    "observe": OBSERVE_V1_DESCRIPTION,
    "locate": LOCATE_V1_DESCRIPTION,
    "move": MOVE_V1_DESCRIPTION,
    "grasp": GRASP_V1_DESCRIPTION,
    "release": RELEASE_V1_DESCRIPTION,
    "wait": WAIT_V1_DESCRIPTION,
    "finish": FINISH_V1_DESCRIPTION,
}


def _v1_spec(base: ToolSpec, description: str) -> ToolSpec:
    """The v0 tool (id, schema, adaptations) under its v1 description."""

    return replace(base, description=description, source=_V1_SOURCE)


V1_SPECS_BY_ID = {
    tool_id: _v1_spec(SPECS_BY_ID[tool_id], description)
    for tool_id, description in V1_DESCRIPTIONS.items()
}

SPECS_BY_TOOLSET = {
    TOOLSET_ID: SPECS_BY_ID,
    TOOLSET_SINGLE_VIEW_ID: {**SPECS_BY_ID, "locate": _single_view_locate_spec()},
    TOOLSET_PICK_PLACE_ID: {**SPECS_BY_ID, PICK_PLACE_TOOL_ID: PICK_PLACE_SPEC},
    TOOLSET_V1_ID: V1_SPECS_BY_ID,
    TOOLSET_V1_SINGLE_VIEW_ID: {
        **V1_SPECS_BY_ID,
        "locate": _v1_spec(_single_view_locate_spec(), LOCATE_V1_SINGLE_VIEW_DESCRIPTION),
    },
}
# v1.1 keeps v1's tools and descriptions.
SPECS_BY_TOOLSET[TOOLSET_V1_1_ID] = SPECS_BY_TOOLSET[TOOLSET_V1_ID]
SPECS_BY_TOOLSET[TOOLSET_V1_1_SINGLE_VIEW_ID] = SPECS_BY_TOOLSET[TOOLSET_V1_SINGLE_VIEW_ID]

VLA_ACT_DESCRIPTION = f"""Let the learned visuomotor policy (VLA) drive both arms for a bounded number of
control steps. It sees the current camera images and robot state, follows a language
instruction and re-plans from new images every few steps.

When to use: for a manipulation that the policy can do from the images alone, for
example the whole task or one step of it, when doing it with move, grasp and release
takes many calls or keeps failing. For a precise placement at a measured point, use
move, grasp and release.

Call: {{"max_actions": {VLA_DEFAULT_ACTIONS}}} or {{"instruction": "<one short step>", "max_actions": {VLA_DEFAULT_ACTIONS}}}
- instruction: optional. Omit it to give the policy the task's own short instruction,
  the wording it runs with on its own (you do not see it). Or write one short
  imperative sentence (at most {VLA_INSTRUCTION_MAX_CHARS} characters) for one step; the policy may not
  follow wording it was not trained on.
- max_actions: 1 to {VLA_MAX_ACTIONS} control steps (default {VLA_DEFAULT_ACTIONS}).

Returns: steps_used, stop_reason, the measured arm state (pose, opening_m) after the
call, and current images of all three cameras.
- "max_actions": this call's steps were used up. It says nothing about progress.
- "no_steps_left": the episode's control steps ran out.
- "episode_ended": the episode is over.
- "timeout": the time ran out.

The policy may move either arm, open or close either gripper, and push or drop
objects. It does not know your plan and does not report what it achieved: look at
the images and measure with locate before you continue. In later move calls each
gripper keeps the open or closed command the policy left it with."""

VLA_ACT_SPEC = ToolSpec(
    tool_id=VLA_TOOL_ID,
    description=VLA_ACT_DESCRIPTION,
    parameters=_schema({"instruction": {"type": "string"}, "max_actions": {"type": "integer"}}),
    source=_V1_SOURCE,
)
_VLA_WHEN = """When to use: for a manipulation that the policy can do from the images alone, for
example the whole task or one step of it, when doing it with move, grasp and release
takes many calls or keeps failing. For a precise placement at a measured point, use
move, grasp and release."""
_VLA_CALL = f"""Call: {{"max_actions": {VLA_DEFAULT_ACTIONS}}} or {{"instruction": "<one short step>", "max_actions": {VLA_DEFAULT_ACTIONS}}}"""
_VLA_TIMEOUT_LINE = '- "timeout": the time ran out.'
_VLA_HOLDING_LINE = (
    '\n- "holding": the policy closed holding_arm\'s gripper and raised that hand at least'
    + f" {round(VLA_HOLD_LIFT_M * 100)} cm"
    "\n  since; check its wrist image for what it holds. Later moves keep the policy's grip."
)
_VLA_WHEN_GATED = """When to use: ONLY for continuous non-pick-and-place tasks such as pushing, pressing,
or manipulating soft, deformable material (cloth, fabric, flexible sheets) where the
whole task runs better as continuous closed-loop motion from images. Do NOT use
vla_act for rigid pick-and-place, sorting, stacking, or covering rigid objects — even
after an unreachable move or missed grasp, recover with locate, move, grasp and
release."""
_VLA_INSTRUCTION_BULLET = VLA_ACT_DESCRIPTION[
    VLA_ACT_DESCRIPTION.index("- instruction: optional.") : VLA_ACT_DESCRIPTION.index(
        "- max_actions:"
    )
]
assert _VLA_WHEN in VLA_ACT_DESCRIPTION and _VLA_CALL in VLA_ACT_DESCRIPTION
assert _VLA_TIMEOUT_LINE in VLA_ACT_DESCRIPTION
VLA_ACT_GATED_SPEC = ToolSpec(
    tool_id=VLA_TOOL_ID,
    description=VLA_ACT_DESCRIPTION.replace(_VLA_WHEN, _VLA_WHEN_GATED)
    .replace(_VLA_CALL, f'Call: {{"max_actions": {VLA_DEFAULT_ACTIONS}}}')
    .replace(
        _VLA_INSTRUCTION_BULLET,
        "- The policy always gets the task's own short instruction (you do not see it).\n",
    )
    .replace(
        _VLA_TIMEOUT_LINE,
        _VLA_TIMEOUT_LINE
        + _VLA_HOLDING_LINE
        + '\n- "no_motion": both hands moved less than 1 cm for '
        + f"{VLA_STALL_SEGMENTS * VLA_HOLD_CHECK_ACTIONS} steps; check the images to see"
        + " whether the task is done, the policy paused between phases (call vla_act again),"
        + " or an arm is stuck.",
    ),
    parameters=_schema({"max_actions": {"type": "integer"}}),
    source=_V1_SOURCE,
)
SPECS_BY_TOOLSET[TOOLSET_V1_1_VLA_ID] = {**V1_SPECS_BY_ID, VLA_TOOL_ID: VLA_ACT_SPEC}

# v1.2: move and grasp keep v1's text except one paragraph each.
_PRECISION_V1 = f"""- profile "precision": steps of up to {_fmt(_P["step_m"])} m, arrives within {_fmt(_P["tol_m"])} m. For motion
  close to contact or with a load."""
_PRECISION_V1_2 = f"""- profile "precision": steps of up to {_fmt(_P["step_m"])} m, arrives within {_fmt(_P["tol_m"])} m. Use it
  only for the last few centimetres before contact and for the short lift that checks
  a grasp. Every other motion, including carrying a held object and moving between
  targets, uses "approach": "precision" needs {_fmt(_A["step_m"] / _P["step_m"])} times as many control steps
  for the same distance."""
_CONTACT_V1 = """- contact: true when the fingers stopped before closing fully, so something is
  between them; false when they closed fully and nothing was grasped."""
_CONTACT_MM = _fmt(CONTACT_MIN_OPENING_M * 1000)
_CONTACT_V1_2 = f"""- contact: true when the fingers stopped more than {_CONTACT_MM} mm apart, so something is
  between them. false when they closed to {_CONTACT_MM} mm or less: either nothing was
  grasped, or the object is thinner than that (cloth, paper, a thin sheet). Only a
  short lift tells these apart."""


def _v1_2_text(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError("the v1 text that v1.2 replaces has changed")
    return text.replace(old, new)


MOVE_V1_2_DESCRIPTION = _v1_2_text(MOVE_V1_DESCRIPTION, _PRECISION_V1, _PRECISION_V1_2)
GRASP_V1_2_DESCRIPTION = _v1_2_text(GRASP_V1_DESCRIPTION, _CONTACT_V1, _CONTACT_V1_2)
SPECS_BY_TOOLSET[TOOLSET_V1_2_ID] = {
    **V1_SPECS_BY_ID,
    "move": _v1_spec(SPECS_BY_ID["move"], MOVE_V1_2_DESCRIPTION),
    "grasp": _v1_spec(SPECS_BY_ID["grasp"], GRASP_V1_2_DESCRIPTION),
}

# v1.2.1: v1.1's descriptions with the four execution changes (M1, M2, G1, L1) stated
# where they change a contract, and v1.2's contact paragraph (B).
_A_SLOW_M = _fmt(MOVE_SLOW_ZONE_STEPS * _P["step_m"])
_A_SLOW_RAD = _fmt(MOVE_SLOW_ZONE_STEPS * _P["step_rad"])
_PROFILES_V1 = f"""- profile "approach" (default): steps of up to {_fmt(_A["step_m"])} m, arrives within {_fmt(_A["tol_m"])} m and
  {_fmt(_A["tol_rad"])} rad. For free space.
{_PRECISION_V1}"""
_PROFILES_V1_2_1 = f"""- profile "approach" (default): steps of up to {_fmt(_A["step_m"])} m and {_fmt(_A["step_rad"])} rad, then steps of
  {_fmt(_P["step_m"])} m and {_fmt(_P["step_rad"])} rad for the last {_A_SLOW_M} m and {_A_SLOW_RAD} rad; arrives within {_fmt(_P["tol_m"])} m and
  {_fmt(_P["tol_rad"])} rad. Use it for every motion, including the last centimetres before contact.
- profile "precision": steps of up to {_fmt(_P["step_m"])} m the whole way, same arrival. Only for a
  motion that is in contact or near it along its whole path, such as a push."""
_MAX_STEPS_V1 = f"""- max_steps: 1 to {MOVE_MAX_STEPS} control steps (default {MOVE_MAX_STEPS})."""
_MAX_STEPS_V1_2_1 = f"""- max_steps: optional, 1 to {MOVE_DISTANCE_MAX_STEPS}. By default the budget follows the distance and the
  turn ({_fmt(MOVE_BUDGET_FACTOR)} times the steps the profile needs, plus {STALL_WINDOW}); max_steps lowers it."""
_LOCATE_SUGGESTION_V1 = """- When valid is false, suggestion: the pixel in the second camera that agrees with
  your first mark and is closest to your second mark. Look at that pixel in the
  marked image. If it lies on the same feature, call locate again with it. If it does
  not, the first mark is on something else: choose another feature."""
_LOCATE_SUGGESTION_V1_2_1 = f"""- When the second mark is off the first mark's line of sight by at most
  {_fmt(LOCATE_AUTO_CORRECT_M)} m at the point, the tool uses the nearest pixel on that line instead
  (green ring in the marked image): valid is true, corrected is true, correction_m
  says how far it moved, and original holds your mark's result. Check that the ring
  is on the feature you meant.
- Otherwise, when valid is false, suggestion: that nearest pixel in the second camera.
  Look at it in the marked image. If it lies on the same feature, call locate again
  with it. If it does not, the first mark is on something else: choose another
  feature."""
_GRIPPER_STEPS_V1 = (
    f"""Optional steps: 1 to {GRIPPER_MAX_STEPS} control steps (default {GRIPPER_DEFAULT_STEPS})."""
)
_GRIPPER_STEPS_V1_2_1 = f"""The fingers close until they stop moving (stop_reason
"settled", at least {GRIPPER_MIN_STEPS} control steps). Optional steps: the most control steps to use,
1 to {GRIPPER_MAX_STEPS} (default {GRIPPER_DEFAULT_STEPS}); stop_reason "completed" when they ran out."""
_RELEASE_STEPS_V1 = (
    f"""Optional steps: 1 to {GRIPPER_MAX_STEPS} (default {GRIPPER_DEFAULT_STEPS})."""
)
_RELEASE_STEPS_V1_2_1 = f"""The fingers open until they reach that opening or stop
moving (stop_reason "settled", at least {GRIPPER_MIN_STEPS} control steps). Optional steps: the most
control steps to use, 1 to {GRIPPER_MAX_STEPS} (default {GRIPPER_DEFAULT_STEPS}); stop_reason "completed" when they ran out."""


def _v1_2_1_text(text: str, *pairs: tuple[str, str]) -> str:
    for old, new in pairs:
        text = _v1_2_text(text, old, new)
    return text


MOVE_V1_2_1_DESCRIPTION = _v1_2_1_text(
    MOVE_V1_DESCRIPTION,
    (_PROFILES_V1, _PROFILES_V1_2_1),
    (_MAX_STEPS_V1, _MAX_STEPS_V1_2_1),
)
LOCATE_V1_2_1_DESCRIPTION = _v1_2_1_text(
    LOCATE_V1_DESCRIPTION, (_LOCATE_SUGGESTION_V1, _LOCATE_SUGGESTION_V1_2_1)
)
GRASP_V1_2_1_DESCRIPTION = _v1_2_1_text(
    GRASP_V1_DESCRIPTION,
    (_CONTACT_V1, _CONTACT_V1_2),
    (_GRIPPER_STEPS_V1, _GRIPPER_STEPS_V1_2_1),
)
RELEASE_V1_2_1_DESCRIPTION = _v1_2_1_text(
    RELEASE_V1_DESCRIPTION, (_RELEASE_STEPS_V1, _RELEASE_STEPS_V1_2_1)
)
# The schemas are v1's: max_steps was already a plain integer, checked by the handler.
SPECS_BY_TOOLSET[TOOLSET_V1_2_1_ID] = {
    **V1_SPECS_BY_ID,
    "locate": _v1_spec(SPECS_BY_ID["locate"], LOCATE_V1_2_1_DESCRIPTION),
    "move": _v1_spec(SPECS_BY_ID["move"], MOVE_V1_2_1_DESCRIPTION),
    "grasp": _v1_spec(SPECS_BY_ID["grasp"], GRASP_V1_2_1_DESCRIPTION),
    "release": _v1_spec(SPECS_BY_ID["release"], RELEASE_V1_2_1_DESCRIPTION),
}

# v1.2.2: the three contracts its fixes change.
_REACHED_V1 = """- "reached": every listed arm arrived."""
_REACHED_V1_2_2 = """- "reached": every listed arm arrived. An arm that stopped within its predicted reach
  limit for that pose (as close as the arm gets there) also counts as arrived: it has
  at_reach_limit true and position_error_m says how far off it is."""
_GRASP_SETTLED_V1_2_1 = """(stop_reason
"settled", at least"""
_GRASP_SETTLED_V1_2_2 = """(stop_reason
"settled" after two steady steps, at least"""
_RELEASE_SETTLED_V1_2_1 = (
    f"""moving (stop_reason "settled", at least {GRIPPER_MIN_STEPS} control steps)."""
)
_RELEASE_SETTLED_V1_2_2 = f"""moving (stop_reason "settled", at least {RELEASE_MIN_STEPS} control steps, the time a
released object needs to land)."""
_DEPART_V1_2_3 = f"""- "reached": every listed arm arrived. After a release, a move of that arm whose target is
  behind the fingertips and to the side first backs straight out along the gripper axis
  (at most {_fmt(DEPART_M)} m, departed_m in the result) so the open fingers do not sweep what
  they let go; then it moves to the target."""
SPECS_BY_TOOLSET[TOOLSET_V1_2_2_ID] = {
    **SPECS_BY_TOOLSET[TOOLSET_V1_2_1_ID],
    "move": _v1_spec(
        SPECS_BY_ID["move"],
        _v1_2_1_text(MOVE_V1_2_1_DESCRIPTION, (_REACHED_V1, _REACHED_V1_2_2)),
    ),
    "grasp": _v1_spec(
        SPECS_BY_ID["grasp"],
        _v1_2_1_text(GRASP_V1_2_1_DESCRIPTION, (_GRASP_SETTLED_V1_2_1, _GRASP_SETTLED_V1_2_2)),
    ),
    "release": _v1_spec(
        SPECS_BY_ID["release"],
        _v1_2_1_text(
            RELEASE_V1_2_1_DESCRIPTION, (_RELEASE_SETTLED_V1_2_1, _RELEASE_SETTLED_V1_2_2)
        ),
    ),
}
SPECS_BY_TOOLSET[TOOLSET_V1_2_3_ID] = {
    **SPECS_BY_TOOLSET[TOOLSET_V1_2_2_ID],
    "move": _v1_spec(
        SPECS_BY_ID["move"],
        _v1_2_1_text(
            MOVE_V1_2_1_DESCRIPTION,
            (
                _REACHED_V1,
                _REACHED_V1_2_2.replace('- "reached": every listed arm arrived.', _DEPART_V1_2_3),
            ),
        ),
    ),
}

# v1.2.4: several pairs in one locate call, and an outline on request.
_LOCATE_TAIL_V1 = """The point lies on a visible surface. It is not the centre of the object and it is not
a grasp pose. Never estimate coordinates from an image by eye."""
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

{_LOCATE_TAIL_V1}"""


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _locate_v1_2_4_parameters() -> dict[str, Any]:
    parameters = _thaw(SPECS_BY_ID["locate"].parameters)
    parameters["properties"]["points"]["maxItems"] = 2 * LOCATE_MAX_PAIRS
    parameters["properties"]["outline"] = {"type": "boolean"}
    return parameters


SPECS_BY_TOOLSET[TOOLSET_V1_2_4_ID] = {
    **SPECS_BY_TOOLSET[TOOLSET_V1_2_3_ID],
    "locate": replace(
        _v1_spec(
            SPECS_BY_ID["locate"],
            _v1_2_1_text(LOCATE_V1_2_1_DESCRIPTION, (_LOCATE_TAIL_V1, _LOCATE_SEVERAL_V1_2_4)),
        ),
        parameters=_locate_v1_2_4_parameters(),
    ),
}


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


def _locate_v1_2_4_single_view_parameters() -> dict[str, Any]:
    parameters = _locate_v1_2_4_parameters()
    parameters["properties"]["points"]["minItems"] = 1
    return parameters


_LOCATE_V1_2_4_SINGLE_VIEW_SPEC = replace(
    _v1_spec(
        SPECS_BY_ID["locate"],
        _v1_2_1_text(
            LOCATE_V1_2_1_DESCRIPTION,
            (_LOCATE_TAIL_V1, f"{_LOCATE_ONE_CAMERA_V1_2_4}\n\n{_LOCATE_SEVERAL_V1_2_4}"),
        ),
    ),
    parameters=_locate_v1_2_4_single_view_parameters(),
)

SPECS_BY_TOOLSET[TOOLSET_V1_2_4_GRIPWATCH_ID] = SPECS_BY_TOOLSET[TOOLSET_V1_2_4_ID]
SPECS_BY_TOOLSET[TOOLSET_V1_2_4_TIME_PACE_ID] = SPECS_BY_TOOLSET[TOOLSET_V1_2_4_ID]
for _toolset in (
    TOOLSET_V1_2_4_PROGRAMS_ID,
    TOOLSET_V1_2_4_PROGRAMS_FORCED_ID,
    TOOLSET_GENERAL_V1_2_4_ID,
):
    SPECS_BY_TOOLSET[_toolset] = SPECS_BY_TOOLSET[TOOLSET_V1_2_4_ID]
SPECS_BY_TOOLSET[TOOLSET_V1_2_4_PROGRAMS_VLA_ID] = {
    **SPECS_BY_TOOLSET[TOOLSET_V1_2_4_ID],
    VLA_TOOL_ID: VLA_ACT_GATED_SPEC,
}
SPECS_BY_TOOLSET[TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID] = {
    **SPECS_BY_TOOLSET[TOOLSET_V1_2_4_ID],
    "locate": _LOCATE_V1_2_4_SINGLE_VIEW_SPEC,
}
SPECS_BY_TOOLSET[TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID] = {
    **SPECS_BY_TOOLSET[TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID],
    VLA_TOOL_ID: VLA_ACT_GATED_SPEC,
}

# ---------------------------------------------------------------------------
# System prompt (identical for every task)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You control one RoboDojo episode with a dual-arm ARX X5 robot at a table. Act only
through the tools. Complete the task given by the user.

## Frames and robot
- World frame, metres: +x is the robot's right, +y is forward away from the robot,
  +z is up.
- Each arm is controlled at its grasp site, the midpoint between the two finger
  pads. A pose is [x, y, z, roll, pitch, yaw] with fixed-axis XYZ angles in radians,
  R = Rz(yaw) Ry(pitch) Rx(roll). The site's local +x points toward the fingertips
  and the fingers close along its local y.
- The initial orientation points the fingers forward. It is not a top-down grasp:
  pitch = 1.5708 points the fingers straight down. Turn to the grasp orientation
  while still above the object, not during the descent.
- The left arm base is at x = {ARM_BASE_X_M["left"]:+.2f} and the right arm base at x = {ARM_BASE_X_M["right"]:+.2f}. Prefer
  the arm on the same side as the target.
- The gripper opens to {_fmt(GRIPPER_MAX_OPENING_M)} m.
- Cameras: head is fixed and looks down at the table from the robot's side.
  left_wrist and right_wrist move with their arms. Images are {IMAGE_WIDTH}x{IMAGE_HEIGHT}.

## Work from evidence
- A tool call that ran is not a physical effect. After every action read stop_reason
  and the measured numbers, and look at the returned images, before the next action
  that depends on it.
- Reaching a pose is not contact. Contact is not a secure grasp. Confirm a grasp by
  a short lift: the object must leave its support and follow the gripper.
- Do not estimate metric coordinates from an image by eye. Measure with locate.
- Keep a short record as you go: each object, where it must end up, whether that is
  confirmed, and the last measured positions.

## Locate targets in the current scene
- Locate the next object and its destination when you need them. Do not map the
  whole scene in advance.
- A measured point stays usable while the object and its support have not moved.
  After a slip, a push or a release, measure again.
- A wrist camera sees only what is near its gripper. If the feature is not visible
  or too small in a wrist image, move a free arm for a clearer view and observe again.
- A located point is on a visible surface. Build the grasp pose from it yourself:
  the height to hold the object at, and a yaw that closes the fingers across its
  narrow side.

## Pick, carry, place
1. Open the gripper. Move above the object with the grasp orientation, about 0.10 m
   higher than the grasp height.
2. Descend with profile "precision". Check that both fingers have room.
3. grasp. If contact is false, release, locate again and correct the pose.
4. Lift 0.03 to 0.05 m with profile "precision" and confirm in the images that the
   object follows.
5. Carry at a height that clears everything on the table, including the other arm.
6. Move above the destination, descend, release, then lift clear. Confirm in the
   images that the object stayed in place.
Pushing, pressing and folding do not follow these steps. Choose the motion the task
asks for.

## Recover
- "stalled" does not prove contact and does not say what is in the way. Do not push
  to a lower target. Move back to clear space, observe, and change the approach, the
  orientation or the arm.
- "unreachable" moved nothing. Change the arm, the orientation or the position.
- Never repeat an action that just failed without changing something.

## Finish
- When the task is done and no further contact is needed, open the grippers and
  return each arm you used to its home_pose, position and orientation, along a clear
  route. Check that both arms are clear of the result.
- Call finish only after every requirement is confirmed by current observations.
- Keep working until then, or until the steps or the time run out. Difficulty,
  partial completion and repeated failures are not reasons to stop: change the
  grasp, the route or the arm, or work on another object first. Do not spend steps
  on actions that change nothing."""

TASK_PREFIX = "Task (official description):\n"

SYSTEM_PROMPT_BY_TOOLSET = {
    TOOLSET_ID: SYSTEM_PROMPT,
    # The prompt is unchanged; only the locate description differs.
    TOOLSET_SINGLE_VIEW_ID: SYSTEM_PROMPT,
    # One added line: the macro is the default for ordinary pick-and-place.
    TOOLSET_PICK_PLACE_ID: SYSTEM_PROMPT.replace(
        "Pushing, pressing and folding do not follow these steps.",
        "pick_and_place runs steps 1 to 6 in one call for an ordinary pick-and-place; use\n"
        "move, grasp and release yourself when it fails or the motion is different.\n"
        "Pushing, pressing and folding do not follow these steps.",
    ),
}


# ---------------------------------------------------------------------------
# v1 system prompt (identical for every task; built from the grant, never from a config)
# ---------------------------------------------------------------------------
# The text is the reviewed design draft. Two sections depend on what the episode
# grants: "Workspace and programs" exists only with the general tools, "Skills" only
# with installed skills. Without the general tools the opening, two sentences that
# mention programs and the record-keeping line use the wording below instead.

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
# With a workspace the record goes to notes/ (see _V1_WORKSPACE); without one it stays
# in the replies, as in v0.
_V1_RECORD = """- Keep a short record as you go: each object, where it must end up, whether that is
  confirmed, and the last measured positions."""
# robodojo_default_v1_2_4_gripwatch: the one sentence it adds after _V1_EVIDENCE_RULES.
# Its "2 mm" is SLIP_SUSPECT_CLOSING_M (checked by the tests).
_GRIPWATCH_EVIDENCE = """- slip_suspected true for an arm that holds an object means its fingers closed
  2 mm or more since the grasp (opening_change_since_grasp_m), so the object may
  be slipping; a move's position_residual_m is where the arm ended minus its target,
  [dx, dy, dz] in the world frame."""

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

_V1_WORKSPACE = """## Workspace and programs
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
- One of your turns takes far longer than one robot operation, and the episode has
  a time limit as well as a step limit. When the next several operations are
  already decided by what you have measured, write them as one program instead of
  calling them one by one: the same pick and place for several objects, another
  attempt after a failed grasp, a sequence whose branches you can state as
  conditions on the results.
- In a program, check the result of every operation that the next one depends on,
  and stop and print what you found as soon as a result is not what the plan
  assumed. Do not write the whole task as one program that never checks.
- Call the tools directly when you must look at the images before you can decide
  the next step.
- Keep a short record in notes/ as you go: each object, where it must end up,
  whether that is confirmed, and the last measured positions."""

# v1.1: the two paragraphs on when and how to write a program become one rule that
# matches the relay's stop after a failed grasp or move, and the notes/ line goes.
_V1_1_PROGRAMS = """- Write a program only for three or more robot operations whose targets all come
  from locate results you already have, for example the same pick and place for
  several measured objects. For one or two operations, call the tools directly; a
  program costs a turn like a tool call. Never put coordinates estimated from an
  image, or a search over guessed positions, into a program. Results are the same
  dicts as the tool results, for example r["stop_reason"] and
  r["arms"]["left"]["contact"]. A program is stopped after the first grasp without
  contact or the first move that ends unreachable or stalled more than 1.5 cm from
  its target; then look at the images and measure again before you continue.
"""
_V1_1_WORKSPACE = (
    _V1_WORKSPACE[: _V1_WORKSPACE.index("- One of your turns")]
    + _V1_1_PROGRAMS
    + _V1_WORKSPACE[
        _V1_WORKSPACE.index("- Call the tools directly") : _V1_WORKSPACE.index(
            "\n- Keep a short record in notes/"
        )
    ]
)

_V1_SKILLS = """## Skills
Skills are task-independent procedures with scripts that you can run or adapt.
Read a skill's SKILL.md before you use it for the first time."""

_V1_SKILLS_INLINE = """## Skills
Follow each skill below in your bash heredoc programs whenever its trigger applies
(already on PYTHONPATH). Keep P1's batched bash style: when the place target is known,
append carry, place, release, and retreat right after the lift check in the same
heredoc (or run carry + place + release + retreat as one bash heredoc instead of single
move/release turns)."""

_V1_PICK = """## Pick, carry, place
1. Open the gripper. Move above the object, about 0.10 m higher than the grasp
   height. Turn to the grasp orientation while still above the object, not during
   the descent.
2. Descend with profile "precision". Check that both fingers have room.
3. grasp. If contact is false, release, locate again and correct the pose.
4. Lift 0.03 to 0.05 m with profile "precision" and confirm that the object
   follows.
5. Carry at a height that clears everything on the table, including the other arm.
   The whole gripper and forearm need clearance, not only the grasp site.
6. Move above the destination, descend, release, then lift clear. Confirm that the
   object stayed in place.
Build the grasp pose from a located point yourself: the height to hold the object
at, and a yaw that closes the fingers across its narrow side. Pushing, pressing and
folding do not follow these steps. Choose the motion the task asks for."""

# v1.2: steps 1 to 6 use "approach" except the last centimetres before contact and the
# grasp-check lift, and a grasp without contact may still hold a thin object.
_V1_2_PICK = """## Pick, carry, place
1. Open the gripper. Move above the object, about 0.10 m higher than the grasp
   height. Turn to the grasp orientation while still above the object, not during
   the descent.
2. Descend with profile "approach" to about 0.03 m above the grasp height, then
   with profile "precision" for the rest. Check that both fingers have room.
3. grasp. If contact is false and the images show the object between the fingers,
   lift 0.03 m with profile "precision" and check whether it follows before you
   decide. If it does not follow, or nothing is between the fingers, release,
   locate again and correct the pose.
4. Lift 0.03 to 0.05 m with profile "precision" and confirm that the object
   follows.
5. Carry with profile "approach" at a height that clears everything on the table,
   including the other arm. The whole gripper and forearm need clearance, not only
   the grasp site.
6. Move above the destination with profile "approach", descend with "approach" to
   a few centimetres above the placement and with "precision" for the rest,
   release, then lift clear. Confirm that the object stayed in place.
""" + _V1_PICK[_V1_PICK.index("Build the grasp pose") :]

# v1.2.1: v1.1's steps without profile advice ("approach", the default, now ends with
# precision steps) and with v1.2's check of a grasp without contact (B).
_V1_2_1_PICK = _v1_2_1_text(
    _V1_PICK,
    (
        """2. Descend with profile "precision". Check that both fingers have room.
3. grasp. If contact is false, release, locate again and correct the pose.
4. Lift 0.03 to 0.05 m with profile "precision" and confirm that the object
   follows.""",
        """2. Descend to the grasp height. Check that both fingers have room.
3. grasp. If contact is false and the images show the object between the fingers,
   lift 0.03 m and check whether it follows before you decide. If it does not
   follow, or nothing is between the fingers, release, locate again and correct
   the pose.
4. Lift 0.03 to 0.05 m and confirm that the object follows.""",
    ),
)

# Programs toolsets on v1.2.4 (V1_2_4_PROGRAMS_TOOLSET_IDS; P1 is the default since 11-26).
# P1 replaces the whole "Workspace and programs" section (v1.1's) and adds one line to
# v1.2.1's "Pick, carry, place"; P3 is P1 with two bullets of that section replaced. Every
# other text is v1.2.4's.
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
_V1_2_4_PROGRAMS_PICK = _v1_2_1_text(
    _V1_2_1_PICK,
    (
        "\nBuild the grasp pose from a located point yourself:",
        "\nSteps 1 to 4 fit one program and steps 5 and 6 another (see Workspace and programs)."
        "\nBuild the grasp pose from a located point yourself:",
    ),
)
_V1_2_4_PROGRAMS_FORCED_WORKSPACE = _v1_2_1_text(
    _V1_2_4_PROGRAMS_WORKSPACE,
    (
        """- One of your turns takes far longer than one robot operation. When the next three
  or more operations are fixed by points you have already measured, run them as
  one program instead of calling them one by one, also for a single object. End
  the program where you need to look: for a pick and place, one program for open,
  approach, descend, grasp and the short lift; after you have seen the object
  follow, one program for carry, descend, release and lift clear.""",
        """- Run every move, grasp, release and wait in a program, never as a direct tool
  call; call observe and locate directly when you need to look or measure. End
  each program where you need to look: for a pick and place, one program for open,
  approach, descend, grasp and the short lift; after you have seen the object
  follow, one program for carry, descend, release and lift clear.""",
    ),
    (
        "- Call the tools directly when the next step depends on what you will see.",
        "- Look at the images a program returns before you decide the next program.",
    ),
)
# The general baselines' "Workspace and programs" (TOOLSET_GENERAL_V1_2_4_ID): P1's section
# without its advice on when to run operations as one program, where to end a program and
# what to check in it (the method's workflow). It keeps how the workspace, heredoc
# programs, the robot module and the relay's stop after a failed grasp or move work.
_GENERAL_WORKSPACE = _v1_2_1_text(
    _V1_2_4_PROGRAMS_WORKSPACE,
    (
        """  the newest camera images, so the end of a program is a point where you look.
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
- Call the tools directly when the next step depends on what you will see.""",
        """  the newest camera images.
- A program is stopped after the first grasp without contact or the first move that
  ends unreachable or stalled more than 1.5 cm from its target.""",
    ),
)
_V1_2_4_PROGRAMS_WORKSPACE_BY_TOOLSET = {
    TOOLSET_V1_2_4_PROGRAMS_ID: _V1_2_4_PROGRAMS_WORKSPACE,
    TOOLSET_V1_2_4_PROGRAMS_FORCED_ID: _V1_2_4_PROGRAMS_FORCED_WORKSPACE,
}

# The two lines a vla_act toolset adds, at the end of "## Pick, carry, place" (as in v0).
_VLA_LINES = """vla_act lets a learned policy attempt the task or one step of it; it reports no
result, so check the images and measure again before you continue by hand."""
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


def build_system_prompt(
    skills: Sequence[tuple[str, str]] | None = None, *, general_tools: bool = True
) -> str:
    """The v1 system prompt, the same for every task.

    ``skills`` lists the installed skills as (name, one-line description); when it is
    None or empty the "## Skills" section is left out. ``general_tools`` says whether
    the episode grants ``GENERAL_TOOL_IDS``; without them the "## Workspace and
    programs" section is left out and nothing else mentions programs or files.
    """

    return _build_prompt(_V1_WORKSPACE, skills, general_tools)


def build_system_prompt_v1_1(
    skills: Sequence[tuple[str, str]] | None = None,
    *,
    general_tools: bool = True,
    vla: bool = False,
) -> str:
    """The v1.1 system prompt: v1's with the v1.1 "Workspace and programs" section.

    Without the general tools it is v1's prompt (that section is left out). ``vla``
    adds the two vla_act lines at the end of "## Pick, carry, place".
    """

    return _build_prompt(_V1_1_WORKSPACE, skills, general_tools, vla=vla)


def build_system_prompt_v1_2(
    skills: Sequence[tuple[str, str]] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The v1.2 system prompt: v1.1's with the v1.2 "Pick, carry, place" steps."""

    return _build_prompt(_V1_1_WORKSPACE, skills, general_tools, pick=_V1_2_PICK)


def build_system_prompt_v1_2_1(
    skills: Sequence[tuple[str, str]] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The v1.2.1 system prompt: v1.1's with the v1.2.1 "Pick, carry, place" steps."""

    return _build_prompt(_V1_1_WORKSPACE, skills, general_tools, pick=_V1_2_1_PICK)


def build_system_prompt_v1_2_4_programs(
    skills: Sequence[tuple[str, str]] | None = None,
    *,
    general_tools: bool = True,
    forced: bool = False,
    vla: bool | str = False,
) -> str:
    """The prompt of a toolset in V1_2_4_PROGRAMS_TOOLSET_IDS (P1, or P3 when ``forced``).

    v1.2.4's prompt with the P1 or P3 "Workspace and programs" section and the line that
    splits the pick steps into two programs. ``vla`` adds the vla_act lines at the end of
    "## Pick, carry, place" (True for the plain lines, or an explicit text block). Without
    the general tools there are no programs, so the prompt is v1.2.4's (plus the vla_act
    lines when ``vla`` is set).
    """

    if general_tools is False:
        return _build_prompt(_V1_1_WORKSPACE, skills, False, vla=vla, pick=_V1_2_1_PICK)
    toolset = TOOLSET_V1_2_4_PROGRAMS_FORCED_ID if forced else TOOLSET_V1_2_4_PROGRAMS_ID
    return _build_prompt(
        _V1_2_4_PROGRAMS_WORKSPACE_BY_TOOLSET[toolset],
        skills,
        general_tools,
        vla=vla,
        pick=_V1_2_4_PROGRAMS_PICK,
    )


def build_system_prompt_general(
    skills: Sequence[tuple[str, str]] | None = None,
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
    if general_tools is False:
        prompt = build_system_prompt_v1_2_4_programs(general_tools=False)
        return _v1_2_1_text(prompt, (f"\n\n{_V1_2_1_PICK}", ""))
    prompt = build_system_prompt_v1_2_4_programs(general_tools=general_tools)
    return _v1_2_1_text(
        prompt,
        (_V1_2_4_PROGRAMS_WORKSPACE, _GENERAL_WORKSPACE),
        (f"\n\n{_V1_2_4_PROGRAMS_PICK}", ""),
    )


def _vla_lines(toolset: str) -> bool | str:
    if toolset in (
        TOOLSET_V1_2_4_PROGRAMS_VLA_ID,
        TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID,
    ):
        return _VLA_LINES_GATED
    return toolset in VLA_TOOLSET_IDS


def _build_prompt(
    workspace: str,
    skills: Sequence[SkillSpec] | None,
    general_tools: bool,
    *,
    vla: bool | str = False,
    pick: str = _V1_PICK,
) -> str:
    if type(general_tools) is not bool:
        raise TypeError("general_tools must be a boolean")
    if isinstance(vla, str):
        if not vla.strip() or vla != vla.strip():
            raise ValueError("vla lines must be non-empty without padding")
        vla_text = vla
    elif type(vla) is bool:
        vla_text = _VLA_LINES if vla else ""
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
    sections += [f"{pick}\n{vla_text}" if vla_text else pick, _V1_RECOVER, _V1_FINISH]
    return "\n\n".join(sections)


def build_system_prompt_v1_2_4_gripwatch(
    skills: Sequence[tuple[str, str]] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """v1.2.4's prompt (``build_system_prompt_v1_2_1``) with _GRIPWATCH_EVIDENCE at the end
    of the "Work from evidence" rules."""

    prompt = build_system_prompt_v1_2_1(skills, general_tools=general_tools)
    return _v1_2_1_text(
        prompt, (_V1_EVIDENCE_RULES, f"{_V1_EVIDENCE_RULES}\n{_GRIPWATCH_EVIDENCE}")
    )


def system_prompt(
    toolset: str,
    *,
    general_tools: bool = True,
    skills: Sequence[tuple[str, str]] | None = None,
) -> str:
    """The system prompt of one toolset under one grant.

    The v0 prompts are fixed texts: the grant does not change them and they have no
    skills. A v1 prompt is ``build_system_prompt`` for this grant, a v1.1 prompt
    ``build_system_prompt_v1_1``, a v1.2 prompt ``build_system_prompt_v1_2``, a v1.2.1
    prompt ``build_system_prompt_v1_2_1`` and a programs experiment's prompt
    ``build_system_prompt_v1_2_4_programs``.
    """

    if toolset in V1_TOOLSET_IDS:
        return build_system_prompt(skills, general_tools=general_tools)
    if toolset in V1_1_PROMPT_TOOLSET_IDS:
        return build_system_prompt_v1_1(
            skills, general_tools=general_tools, vla=toolset in VLA_TOOLSET_IDS
        )
    if toolset == TOOLSET_V1_2_4_GRIPWATCH_ID:
        return build_system_prompt_v1_2_4_gripwatch(skills, general_tools=general_tools)
    if toolset in V1_2_TOOLSET_IDS:
        return build_system_prompt_v1_2(skills, general_tools=general_tools)
    if toolset == TOOLSET_GENERAL_V1_2_4_ID:
        return build_system_prompt_general(skills, general_tools=general_tools)
    if toolset in V1_2_4_PROGRAMS_TOOLSET_IDS:
        return build_system_prompt_v1_2_4_programs(
            skills,
            general_tools=general_tools,
            forced=toolset == TOOLSET_V1_2_4_PROGRAMS_FORCED_ID,
            vla=_vla_lines(toolset),
        )
    if toolset in V1_2_1_TOOLSET_IDS:
        return build_system_prompt_v1_2_1(skills, general_tools=general_tools)
    if skills:
        raise ValueError(f"toolset {toolset!r} has no skills; use {TOOLSET_V1_ID!r}")
    return SYSTEM_PROMPT_BY_TOOLSET[toolset]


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

    if toolset not in V1_FAMILY_TOOLSET_IDS:
        return text == SYSTEM_PROMPT_BY_TOOLSET[toolset]
    if toolset in V1_TOOLSET_IDS:
        build = build_system_prompt
    elif toolset == TOOLSET_V1_2_4_GRIPWATCH_ID:
        build = build_system_prompt_v1_2_4_gripwatch
    elif toolset in V1_2_TOOLSET_IDS:
        build = build_system_prompt_v1_2
    elif toolset == TOOLSET_GENERAL_V1_2_4_ID:
        build = build_system_prompt_general
    elif toolset in V1_2_4_PROGRAMS_TOOLSET_IDS:
        build = partial(
            build_system_prompt_v1_2_4_programs,
            forced=toolset == TOOLSET_V1_2_4_PROGRAMS_FORCED_ID,
            vla=_vla_lines(toolset),
        )
    elif toolset in V1_2_1_TOOLSET_IDS:
        build = build_system_prompt_v1_2_1
    else:
        build = partial(build_system_prompt_v1_1, vla=toolset in VLA_TOOLSET_IDS)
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
    """The general tools a v1 grant carries: all of ``GENERAL_TOOL_IDS`` or none.

    ``tool_ids`` is the whole runtime grant and ``available`` the tools the episode
    workspace of this build serves. The v1 prompt names every general tool, so a
    partial grant, or one the workspace cannot serve, is refused by name.
    """

    if toolset not in V1_FAMILY_TOOLSET_IDS:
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


def validate_tool_ids(tool_ids: Sequence[str], toolset: str = TOOLSET_ID) -> tuple[str, ...]:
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
    toolset: str = TOOLSET_ID,
    *,
    general_tools: bool = True,
    skills: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Method identity: the exact descriptions, prompt and constants a run used.

    A v0 identity covers its fixed texts only, whatever the grant. A v1 identity also
    covers the grant: whether the general tools are granted and which skills the
    prompt lists (the workspace identity covers the general tools' own descriptions).
    A v1.1 identity is built like a v1 one and also names its version, so it differs
    from v1 even where the texts agree (without the general tools).
    """

    import hashlib

    texts = {tool_id: spec.description for tool_id, spec in SPECS_BY_TOOLSET[toolset].items()}
    prompt = system_prompt(toolset, general_tools=general_tools, skills=skills)
    if toolset not in V1_FAMILY_TOOLSET_IDS:
        blob = json.dumps({"tools": texts, "system_prompt": prompt}, sort_keys=True)
        return {
            "toolset": toolset,
            "version": TOOLSET_VERSION,
            "sha256": hashlib.sha256(blob.encode()).hexdigest(),
        }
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
    if toolset in V1_TOOLSET_IDS:
        version = TOOLSET_V1_VERSION
    elif toolset in V1_2_TOOLSET_IDS:
        version = TOOLSET_V1_2_VERSION
    elif toolset in V1_2_1_TOOLSET_IDS:
        version = V1_2_1_VERSION_BY_TOOLSET[toolset]
    else:
        version = TOOLSET_V1_1_VERSION
    content = {"tools": texts, "system_prompt": prompt, "general_tools": granted, "skills": listed}
    if version != TOOLSET_V1_VERSION:
        content["version"] = version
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
    """Execution choices that differ between toolset versions; the defaults are v1.1's.

    One flag per change so that an ablation turns exactly one of them on or off.
    """

    # M1: without max_steps a move's budget follows its distance and turn (up to
    # MOVE_DISTANCE_MAX_STEPS) instead of the fixed MOVE_MAX_STEPS.
    move_distance_budget: bool = False
    # M2: profile "approach" takes precision steps in the last MOVE_SLOW_ZONE_STEPS
    # precision steps and arrives within the precision tolerance.
    move_slowdown: bool = False
    # G1: grasp and release stop once the opening has settled (steps is the most).
    gripper_settle: bool = False
    # L1: a failed two-view mark within LOCATE_AUTO_CORRECT_M of its suggestion is
    # measured with the suggestion and reported as corrected.
    locate_auto_correct: bool = False
    # v1.2.2: a move whose arms stop within their reach limit (REACH_PLAN_TOL_M or the
    # predicted residual) is "reached" with at_reach_limit, not "stalled".
    move_reach_limit: bool = False
    # v1.2.2: release returns no earlier than RELEASE_MIN_STEPS.
    release_fall_wait: bool = False
    # v1.2.2: grasp settles only after two consecutive steady steps.
    grasp_two_steady: bool = False
    # v1.2.3: after a release, a move that goes back and sideways backs out first.
    move_depart_after_release: bool = False
    # v1.2.4: locate takes up to LOCATE_MAX_PAIRS mark pairs and, with outline, returns the
    # outline of one object's top face.
    locate_several: bool = False
    # Ablation on v1.2.4: the state block carries time_pace when, at the episode's own
    # pace (steps used against seconds used since the first state), the seconds left
    # hold fewer steps than are left (see DefaultToolset._pace).
    time_pace: bool = False
    # Experiment on v1.2.4 (C6): every arms block of an arm that holds an object (after a
    # grasp with contact, until its release) gives opening_change_since_grasp_m and
    # slip_suspected, and every move result gives position_residual_m per moved arm.
    grip_watch: bool = False
    # Keep a partial gripper close commanded by the policy for later move calls.
    vla_keep_policy_grip: bool = False
    # vla_act has no instruction: the policy always gets the task's own instruction.
    vla_native_instruction: bool = False
    # vla_act runs in segments and ends at a phase event: a hand holds something lifted
    # ("holding") or both hands stand still ("no_motion").
    vla_phase_interrupts: bool = False


V1_2_1_BEHAVIOR = ToolBehavior(
    move_distance_budget=True,
    move_slowdown=True,
    gripper_settle=True,
    locate_auto_correct=True,
)
V1_2_2_BEHAVIOR = replace(
    V1_2_1_BEHAVIOR, move_reach_limit=True, release_fall_wait=True, grasp_two_steady=True
)
V1_2_3_BEHAVIOR = replace(V1_2_2_BEHAVIOR, move_depart_after_release=True)
V1_2_4_BEHAVIOR = replace(V1_2_3_BEHAVIOR, locate_several=True)
V1_2_4_VLA_GATED_BEHAVIOR = replace(
    V1_2_4_BEHAVIOR,
    vla_keep_policy_grip=True,
    vla_native_instruction=True,
    vla_phase_interrupts=True,
)
BEHAVIOR_BY_TOOLSET = {
    TOOLSET_V1_2_1_ID: V1_2_1_BEHAVIOR,
    TOOLSET_V1_2_2_ID: V1_2_2_BEHAVIOR,
    TOOLSET_V1_2_3_ID: V1_2_3_BEHAVIOR,
    TOOLSET_V1_2_4_ID: V1_2_4_BEHAVIOR,
    TOOLSET_V1_2_4_GRIPWATCH_ID: replace(V1_2_4_BEHAVIOR, grip_watch=True),
    TOOLSET_V1_2_4_TIME_PACE_ID: replace(V1_2_4_BEHAVIOR, time_pace=True),
    TOOLSET_V1_2_4_PROGRAMS_ID: V1_2_4_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_FORCED_ID: V1_2_4_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID: V1_2_4_VLA_GATED_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID: V1_2_4_BEHAVIOR,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID: V1_2_4_VLA_GATED_BEHAVIOR,
    TOOLSET_GENERAL_V1_2_4_ID: V1_2_4_BEHAVIOR,
}


def toolset_behavior(toolset: str) -> ToolBehavior:
    """The execution behaviour of a toolset (v1.1's unless the toolset declares one)."""

    return BEHAVIOR_BY_TOOLSET.get(toolset, ToolBehavior())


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
        single_view_faults: bool = False,
        provider: str = TOOLSET_ID,
        vla: Any | None = None,
        vla_task_instruction: str | None = None,
        behavior: ToolBehavior | None = None,
        image_format: str = "png",
    ) -> None:
        self.episode = episode
        self.frame = frame
        self.behavior = ToolBehavior() if behavior is None else behavior
        if image_format not in MODEL_IMAGE_FORMATS:
            raise ValueError(f"image_format must be one of {list(MODEL_IMAGE_FORMATS)}")
        # How camera and marked images are encoded for the model (not for the record).
        self.image_format = image_format
        # The toolset family recorded as the provenance of every action it sends.
        self.provider = provider
        # Single-view depth client (ablation); None keeps locate two-view only.
        self._single_view = single_view
        # v1 family: a service fault is reported as such and counted in
        # single_view_audit; off (v0) it reads as a failed measurement, as before.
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
        # (seconds, steps) remaining at the first projected state: the base of time_pace.
        self._budget_start: tuple[float, float] | None = None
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
        # grip_watch: the reported opening of each arm right after its last grasp with
        # contact, until that arm is released or grasped again.
        self._grip_reference: dict[str, float] = {}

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
            PICK_PLACE_TOOL_ID: self._pick_and_place,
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
            if self.behavior.grip_watch and arm in self._grip_reference:
                change = round(entry["opening_m"] - self._grip_reference[arm], 4)
                entry["opening_change_since_grasp_m"] = change
                # The tolerance keeps a change shown as -0.002 from missing the threshold.
                entry["slip_suspected"] = change <= -SLIP_SUSPECT_CLOSING_M + 1e-9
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
        if not self._single_view_faults:
            return self._locate_single_view_v0(
                request, receipt, view, meta, stored, mark, step, timeout_s, repeats
            )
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

    def _locate_single_view_v0(
        self, request, receipt, view, meta, stored, mark, step, timeout_s, repeats
    ):
        """Single-view locate of the v0 toolset, unchanged: every fault is a failed
        measurement and nothing is counted."""

        try:
            # The stored image and pixel, with the calibration of the stored frame.
            result = self._single_view(
                image_png=self._load_artifact(view.artifact_ref),
                intrinsics=meta["intrinsics"],
                extrinsics=meta["extrinsics"],
                pixel=[int(stored[0]), int(stored[1])],
                table_height_m=TABLE_HEIGHT_M,
                cache_key=f"{mark.camera}@{step}",
                timeout_s=timeout_s,
            )
        except Exception as error:  # noqa: BLE001 - reported to the model as a failed measurement
            result = {
                "valid": False,
                "reason": f"single-view depth is unavailable ({type(error).__name__}); "
                "use two cameras",
            }
        point, reason = _single_view_point_v0(result)
        receipt["valid"] = point is not None
        if point is not None:
            receipt["point"] = _rounded(point, 4)
        else:
            receipt["reason"] = reason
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
        if self.behavior.grip_watch:
            for arm, values in per_arm.items():
                reached = self._arm_pose(final, arm)
                values["position_residual_m"] = [
                    round(reached[axis] - goals[arm][axis], 4) for axis in range(3)
                ]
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
        prior = {arm: self._grip_reference.pop(arm) for arm in arms if arm in self._grip_reference}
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
            if (
                used > 0
                and stop_reason in ("completed", "settled")
                and receipt["arms"][arm]["contact"]
            ):
                self._grip_reference[arm] = receipt["arms"][arm]["opening_m"]
        if used == 0:
            self._grip_reference.update(prior)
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
        prior = {arm: self._grip_reference.pop(arm) for arm in arms if arm in self._grip_reference}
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
        if used == 0:
            self._grip_reference.update(prior)
        observation = self.episode.observe()
        receipt = self._action_receipt(
            observation, executed=used > 0, stop_reason=stop_reason, steps_used=used
        )
        return ToolsetResponse(request, receipt, cameras=self._action_cameras(arms))

    def _pick_and_place(self, request, *, deadline, remaining_steps):
        args = request.arguments
        arm = args.get("arm")
        if arm not in ARMS:
            raise _ModelError("bad_argument", "arm must be left or right")
        points = {}
        for key in ("pick", "place"):
            value = args.get(key)
            if (
                not isinstance(value, list)
                or len(value) != 3
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in value
                )
            ):
                raise _ModelError(
                    "bad_argument", f"{key} must be three numbers [x, y, z] in metres"
                )
            points[key] = [float(v) for v in value]
        numbers = {}
        for key, default, low, high in (
            ("yaw", None, -2 * math.pi, 2 * math.pi),
            ("place_yaw", args.get("yaw"), -2 * math.pi, 2 * math.pi),
            ("grasp_depth_m", PICK_DEFAULT_DEPTH_M, 0.0, PICK_MAX_DEPTH_M),
            ("object_height_m", max(0.01, points["pick"][2] - TABLE_HEIGHT_M), 0.005, 0.5),
        ):
            value = args.get(key, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                raise _ModelError(
                    "bad_argument",
                    f"{key} = {value!r} must be a number from {_fmt(low)} to {_fmt(high)}",
                )
            numbers[key] = float(value)
        px, py, pz = points["pick"]
        qx, qy, qz = points["place"]
        yaw, place_yaw = numbers["yaw"], numbers["place_yaw"]
        grasp_z = pz - numbers["grasp_depth_m"]
        # Grasp site height when the held object's bottom rests on the place surface.
        set_z = qz + numbers["object_height_m"] - numbers["grasp_depth_m"]
        carry_z = max(grasp_z + PICK_LIFT_M, set_z) + PICK_CLEARANCE_M
        handlers = {"move": self._move, "grasp": self._grasp, "release": self._release}
        stages: list[dict[str, Any]] = []
        used = 0

        def run(stage, tool, arguments, calls=1):
            """One stage: the last call's receipt, the steps of all its calls.

            Nothing is sent once the episode is over. As for wait, grasp and release,
            an episode whose step limit is used up is over.
            """

            nonlocal used
            receipt: dict[str, Any] = {}
            steps = 0
            for _ in range(calls):
                left = None if remaining_steps is None else remaining_steps - used
                if self._episode_over() or (left is not None and left <= 0):
                    receipt = {"stop_reason": "episode_ended"}
                    break
                sub = ToolRequest(
                    call_id=f"{request.call_id}:{stage}", tool_id=tool, arguments=arguments
                )
                try:
                    response = handlers[tool](sub, deadline=deadline, remaining_steps=left)
                    receipt = dict(response.public_receipt)
                except _ModelError as error:
                    receipt = {"stop_reason": "refused", "error": str(error)}
                spent = int(receipt.get("steps_used") or 0)
                steps += spent
                used += spent
                if receipt.get("stop_reason") != "max_steps":
                    break
            stages.append(
                {"stage": stage, "stop_reason": receipt.get("stop_reason"), "steps": steps}
            )
            return receipt

        def move(stage, x, y, z, heading, profile="approach"):
            pose = [x, y, z, 0.0, math.pi / 2, heading]
            return run(
                stage,
                "move",
                {"targets": [{"arm": arm, "pose": pose}], "profile": profile},
                calls=PICK_MOVE_CALLS,
            )

        def ended(receipt):
            return receipt.get("stop_reason") == "episode_ended" or self._episode_over()

        def why(receipt):
            if ended(receipt):
                return "episode_ended"
            return str(receipt.get("error") or receipt.get("stop_reason"))

        def near(receipt, tolerance):
            error = receipt.get("arms", {}).get(arm, {}).get("position_error_m")
            return receipt.get("stop_reason") == "reached" or (
                receipt.get("stop_reason") == "stalled" and error is not None and error <= tolerance
            )

        def back_off():
            """Open and rise above the pick point (run sends nothing after the end)."""

            run("recover_open", "release", {"arms": [arm]})
            pose = self._arm_pose(self.episode.observe(), arm)
            move("recover_rise", pose[0], pose[1], pz + PICK_CLEARANCE_M, pose[5])

        contact = None

        def sequence():
            """(result, reason). After the episode ended nothing more is sent, no recovery.

            A gripper stage the step limit cut short also reports episode_ended.
            """

            nonlocal contact
            opened = run("open", "release", {"arms": [arm]})
            if ended(opened):
                return "open", "episode_ended"
            approach = move("approach_pick", px, py, pz + PICK_CLEARANCE_M, yaw)
            if approach.get("stop_reason") != "reached":
                return "approach_pick", why(approach)
            descend = move("descend_pick", px, py, grasp_z, yaw, "precision")
            if ended(descend):
                return "descend_pick", "episode_ended"
            if not near(descend, 0.015):
                reason = why(descend)
                back_off()
                return "descend_pick", reason
            grasp = run("grasp", "grasp", {"arms": [arm]})
            if ended(grasp):
                return "grasp", "episode_ended"
            if grasp.get("stop_reason") not in ("completed", "settled"):
                # The fingers did not finish closing, so their gap says nothing of contact.
                back_off()
                return "grasp", (
                    f"the gripper did not finish closing ({grasp.get('stop_reason')}), "
                    "so contact was not measured"
                )
            contact = bool(grasp.get("arms", {}).get(arm, {}).get("contact"))
            if not contact:
                back_off()
                return "grasp", "no contact: the fingers closed on nothing"
            lift = move("lift", px, py, grasp_z + PICK_LIFT_M, yaw, "precision")
            if ended(lift):
                return "lift", "episode_ended"
            if self._opening(self.episode.observe(), arm) <= CONTACT_MIN_OPENING_M:
                back_off()
                return "lift", "the object slipped out during the lift"
            over = move("carry", px, py, carry_z, yaw)
            if over.get("stop_reason") == "reached":
                over = move("carry", qx, qy, carry_z, place_yaw)
            if over.get("stop_reason") != "reached":
                return "carry", why(over)
            down = move("descend_place", qx, qy, set_z + 0.005, place_yaw, "precision")
            if ended(down) or down.get("stop_reason") not in {"reached", "stalled"}:
                return "descend_place", why(down)
            opened = run("release", "release", {"arms": [arm]})
            if opened.get("stop_reason") not in ("completed", "settled"):
                return "release", why(opened)
            away = move("retreat", qx, qy, set_z + PICK_CLEARANCE_M, place_yaw)
            if away.get("stop_reason") != "reached":
                return "retreat", why(away)
            return "placed", ""

        result, reason = sequence()
        observation = self.episode.observe()
        receipt: dict[str, Any] = {
            "result": result,
            "stages": stages,
            "steps_used": used,
            "arms": self._arms_block(observation),
        }
        if reason:
            receipt["reason"] = reason
        if contact is not None:
            receipt["contact_at_grasp"] = contact
        return ToolsetResponse(request, receipt, cameras=("head", f"{arm}_wrist"))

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
        if instruction is not None and self.behavior.vla_native_instruction:
            raise _ModelError(
                "bad_argument",
                "vla_act takes no instruction in this toolset; the policy always gets the "
                "task's own instruction",
            )
        if instruction is None:
            instruction = self._vla_task_instruction
        elif (
            not isinstance(instruction, str)
            or not instruction.strip()
            or len(instruction) > VLA_INSTRUCTION_MAX_CHARS
        ):
            raise _ModelError(
                "bad_argument",
                f"instruction must be a non-empty sentence of at most {VLA_INSTRUCTION_MAX_CHARS} "
                "characters, or omitted",
            )
        max_actions = args.get("max_actions", VLA_DEFAULT_ACTIONS)
        if type(max_actions) is not int or not 1 <= max_actions <= VLA_MAX_ACTIONS:
            raise _ModelError(
                "bad_argument",
                f"max_actions = {max_actions!r} must be an integer from 1 to {VLA_MAX_ACTIONS}",
            )
        if self.behavior.vla_phase_interrupts:
            return self._vla_hold_act(request, context, instruction, max_actions)
        sub = ToolRequest(
            call_id=request.call_id,
            tool_id=VLA_TOOL_ID,
            arguments={"instruction": instruction, "max_actions": max_actions},
        )
        response = self._vla.execute(sub, context)
        try:
            raw = json.loads(response.stdout or "{}")
        except ValueError:
            raw = {}
        raw = raw if isinstance(raw, Mapping) else {}
        self._resync_gripper_intent()
        observation = self.episode.observe()
        cameras = list(CAMERAS)
        if response.exit_code == 0:
            steps = int(raw.get("actions_executed") or 0)
            reason = str(raw.get("stop_reason"))
            receipt = self._action_receipt(
                observation,
                executed=steps > 0,
                stop_reason=self._VLA_STOP_REASONS.get(reason, reason),
                steps_used=steps,
            )
            return ToolsetResponse(request, receipt, cameras=cameras)
        # The policy call failed. Only the first line of the error reaches the model;
        # the full payload (traceback, provider metadata) stays private evidence.
        error = str(raw.get("error") or "the policy call failed").splitlines()[0][:200]
        receipt: dict[str, Any] = {
            "error": f"policy_failed: {error}",
            "arms": self._arms_block(observation),
        }
        steps = raw.get("actions_executed", raw.get("simulator_steps_executed"))
        if raw.get("progress_uncertain") or type(steps) is not int:
            receipt["executed"] = "unknown"
            receipt["note"] = "Some policy steps may have run. Observe before acting again."
        else:
            receipt["executed"] = steps > 0
            receipt["steps_used"] = steps
        return ToolsetResponse(
            request,
            receipt,
            failed=True,
            cameras=cameras,
            private_error=response.stdout or response.stderr or "",
        )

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
        self._grip_reference.clear()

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
        if self.behavior.time_pace:
            self._pace(payload)  # records the budget at the start; never a note here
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
        if self.behavior.time_pace:
            pace = self._pace(payload)
            if pace is not None:
                text["time_pace"] = pace
        if payload.get("environment_terminated"):
            text["episode_ended"] = True
        return text

    def _pace(self, payload: Mapping[str, Any]) -> str | None:
        """A note when, at the pace so far, the time left ends before the steps left.

        The pace is the episode's own: steps used against seconds used since the first
        projected state, the model's turns included. seconds_remaining alone is in every
        state block, but nothing sets it against the steps; on #817's toolset a Qwen
        build_tower episode ran out of wall time at 868 of 1050 steps, with 80 of its 96
        minutes spent in model turns.
        """

        seconds, steps = payload.get("remaining_time_s"), payload.get("remaining_steps")
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in (seconds, steps)
        ):
            return None
        if self._budget_start is None:
            self._budget_start = (float(seconds), float(steps))
            return None
        elapsed = self._budget_start[0] - float(seconds)
        used = self._budget_start[1] - float(steps)
        if elapsed <= 0 or used <= 0 or steps <= 0:
            return None
        fit = float(seconds) * used / elapsed
        if fit >= steps:
            return None
        return (
            f"time runs out before steps: {used:.0f} steps took {elapsed / 60:.0f} minutes "
            f"(your turns and the tools together), so at this pace about {fit:.0f} of the "
            f"{steps:.0f} steps left fit in the {float(seconds) / 60:.0f} minutes left. "
            "Each turn costs time whatever it does"
        )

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


def _single_view_point_v0(result: Any) -> tuple[list[float] | None, str]:
    """The usable point of a single-view service reply, or why there is none (v0).

    The reply comes from another process: anything but an object with ``valid`` true
    and three finite coordinates inside the workspace box is a failed measurement.
    """

    if not isinstance(result, Mapping):
        return None, "single-view depth returned an unusable reply; use two cameras"
    point = result.get("point")
    if result.get("valid") is not True:
        return None, str(result.get("reason") or "no depth at this pixel")
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 3
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in point
        )
    ):
        return None, "single-view depth returned an unusable point; use two cameras"
    low, high = SINGLE_VIEW_Z_RANGE_M
    if max(abs(point[0]), abs(point[1])) > SINGLE_VIEW_MAX_XY_M or not low <= point[2] <= high:
        return None, (
            "the single-view depth result lies outside the workspace, so it is not a "
            "measurement of this point; use two cameras"
        )
    return [float(v) for v in point], ""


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
