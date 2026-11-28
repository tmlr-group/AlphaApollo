"""Model-facing tool descriptions, JSON parameter schemas, grant validation, and response types."""

# ruff: noqa: E501 - model-facing text keeps the reviewed design wording and breaks.
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    ARMS,
    CAMERAS,
    CONTACT_MIN_OPENING_M,
    DEFAULT_TOOLSET_ID,
    DEPART_M,
    GENERAL_TOOL_IDS,
    GRIPPER_DEFAULT_STEPS,
    GRIPPER_MAX_OPENING_M,
    GRIPPER_MAX_STEPS,
    GRIPPER_MIN_STEPS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LOCATE_AUTO_CORRECT_M,
    LOCATE_MAX_PAIRS,
    LOCATE_MAX_REPROJECTION_PX,
    MOVE_BUDGET_FACTOR,
    MOVE_DISTANCE_MAX_STEPS,
    MOVE_SLOW_ZONE_STEPS,
    OUTLINE_MAX_HEIGHT_SPREAD_M,
    PROFILES,
    RELEASE_MIN_STEPS,
    REQUIRED_TOOL_IDS_BY_TOOLSET,
    STALL_WINDOW,
    TOOL_IDS_BY_TOOLSET,
    TOOLSET_GENERAL_V1_2_4_ID,
    TOOLSET_IDS,
    TOOLSET_V1_2_4_ID,
    TOOLSET_V1_2_4_PROGRAMS_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID,
    TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID,
    TOOLSET_V1_2_4_PROGRAMS_VLA_ID,
    UNGRANTED_GENERAL_TOOL_IDS,
    VLA_DEFAULT_ACTIONS,
    VLA_HOLD_CHECK_ACTIONS,
    VLA_HOLD_LIFT_M,
    VLA_MAX_ACTIONS,
    VLA_STALL_SEGMENTS,
    VLA_TOOL_ID,
    WAIT_MAX_STEPS,
    _fmt,
)
from alphaapollo.tool_execution.tools.base import ToolRequest, ToolResponse, ToolSpec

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

Call: {{"targets": [{{"arm": "left", "pose": [x, y, z, roll, pitch, yaw]}}],
       "profile": "approach"}}
Replace each pose symbol with a number grounded in the current observation and
the intended motion; the symbols are not literal JSON values.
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

_V1_SOURCE = "AlphaApollo robotics default toolset v1"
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
# Grant validation
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Response & handler error contracts
# ---------------------------------------------------------------------------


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
