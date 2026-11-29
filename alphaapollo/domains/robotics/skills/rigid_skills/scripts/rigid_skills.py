"""Composable, fail-fast precision rigid manipulation skills built on ``robot``.

Usage inside a workspace bash program (``PYTHONPATH`` includes this directory):

    from rigid_skills import pick, place, pick_and_place

Design invariants:
- Validates all arguments (including 1D numpy arrays) before any robot motion.
- Tracks per-bash relay action count and caches arm state returned by prior calls to avoid
  redundant ``observe()`` actions (~8-10 relay actions per ``pick_and_place``, allowing 3
  consecutive objects within the 32-action relay limit) and fails cleanly before starting an
  unfinishable operation.
- Uses ``profile="precision"`` on contact-critical descend, lift, and set motions, measures
  ``bottom_offset = actual_grasp_z - support_z`` without silent truncation (aligned 0..0.25 m
  across ``pick`` and ``place``), requires ``bottom_offset`` on standalone ``place()``,
  defaults ``place(yaw=None)`` to the arm's current yaw, and departs straight vertically
  before any optional ``park``.
- Never raises on physical failures or ``robot.RobotStop``; always returns ``{"ok": bool, ...}``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from robot import grasp as grasp
from robot import move as move
from robot import observe as observe
from robot import release as release

try:
    if not __package__:
        raise ImportError
    from . import _rigid_skills_common as _c
    from ._rigid_skills_pick import pick
    from ._rigid_skills_place import place
    from ._rigid_skills_runner import _Runner as _Runner
except ImportError:
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.append(_scripts_dir)
    import _rigid_skills_common as _c
    from _rigid_skills_pick import pick
    from _rigid_skills_place import place
    from _rigid_skills_runner import _Runner as _Runner

ARMS = _c.ARMS
TABLE_Z_M = _c.TABLE_Z_M
ARM_BASE_XY_M = _c.ARM_BASE_XY_M
MIN_HELD_OPENING_M = _c.MIN_HELD_OPENING_M
GRIPPER_MAX_OPENING_M = _c.GRIPPER_MAX_OPENING_M
STALL_TOLERANCE_M = _c.STALL_TOLERANCE_M
SET_MARGIN_M = _c.SET_MARGIN_M
DEFAULT_MAX_ACTIONS = _c.DEFAULT_MAX_ACTIONS
GRASP_DEPTH_M = _c.GRASP_DEPTH_M
MAX_GRASP_DEPTH_M = _c.MAX_GRASP_DEPTH_M
LIFT_M = _c.LIFT_M
DOWN_PITCH = _c.DOWN_PITCH
GRIPPER_DONE = _c.GRIPPER_DONE
DEFAULT_YAW = _c.DEFAULT_YAW
CLEARANCE_M = _c.CLEARANCE_M
TOPDOWN_REACH_REF_Z_M = _c.TOPDOWN_REACH_REF_Z_M
TOPDOWN_SAFE_RADIUS_M = _c.TOPDOWN_SAFE_RADIUS_M
MIN_SAFE_CLEARANCE_M = _c.MIN_SAFE_CLEARANCE_M
CARRY_CLEAR_MARGIN_M = _c.CARRY_CLEAR_MARGIN_M
FAR_REACH_RETRACT_R_M = _c.FAR_REACH_RETRACT_R_M
RETRACT_TARGET_R_M = _c.RETRACT_TARGET_R_M
MAX_BOTTOM_OFFSET_M = _c.MAX_BOTTOM_OFFSET_M
OPEN_THRESHOLD_M = _c.OPEN_THRESHOLD_M
FULLY_OPEN_M = _c.FULLY_OPEN_M
MAX_LIFT_SLIP_M = _c.MAX_LIFT_SLIP_M
MOVE_RETRIES = _c.MOVE_RETRIES

_SESSION = _c._SESSION
reset_session = _c.reset_session
_default_max_actions = _c._default_max_actions
_is_real_number = _c._is_real_number
_require_arm = _c._require_arm
_require_number = _c._require_number
_to_float_seq = _c._to_float_seq
_require_xyz = _c._require_xyz
_require_park = _c._require_park
_resolve_support_z = _c._resolve_support_z
_require_max_actions = _c._require_max_actions
_update_session_arms = _c._update_session_arms
_cached_arm = _c._cached_arm
_budget_fail = _c._budget_fail
_arm_reach_r = _c._arm_reach_r
_safe_topdown_z = _c._safe_topdown_z
_retract_xy = _c._retract_xy
_pick_min_actions = _c._pick_min_actions
_place_min_actions = _c._place_min_actions

__all__ = [
    "ARM_BASE_XY_M",
    "ARMS",
    "CARRY_CLEAR_MARGIN_M",
    "CLEARANCE_M",
    "DEFAULT_MAX_ACTIONS",
    "DEFAULT_YAW",
    "FAR_REACH_RETRACT_R_M",
    "FULLY_OPEN_M",
    "GRASP_DEPTH_M",
    "GRIPPER_MAX_OPENING_M",
    "LIFT_M",
    "MAX_BOTTOM_OFFSET_M",
    "MAX_LIFT_SLIP_M",
    "MIN_HELD_OPENING_M",
    "MIN_SAFE_CLEARANCE_M",
    "OPEN_THRESHOLD_M",
    "RETRACT_TARGET_R_M",
    "SET_MARGIN_M",
    "STALL_TOLERANCE_M",
    "TABLE_Z_M",
    "TOPDOWN_REACH_REF_Z_M",
    "TOPDOWN_SAFE_RADIUS_M",
    "pick",
    "pick_and_place",
    "place",
    "reset_session",
]


def pick_and_place(
    arm: str,
    pick_xyz: Any,
    place_xyz: Any,
    pick_yaw: float = DEFAULT_YAW,
    place_yaw: float | None = None,
    *,
    depth: float = GRASP_DEPTH_M,
    clearance: float = CLEARANCE_M,
    lift: float = LIFT_M,
    support_z: float = TABLE_Z_M,
    table_z: float | None = None,
    set_margin: float = SET_MARGIN_M,
    retreat_z: float | None = None,
    park: Any = None,
    max_actions: int | None = None,
) -> dict[str, Any]:
    """Chain :func:`pick` into :func:`place`, propagating ``bottom_offset`` automatically.

    Uses ~8-10 relay actions per object (~25-31 for 3 objects within the 32-action bash
    limit). Checks action budget upfront before moving so an unfinishable call stops
    cleanly with ``{"ok": False, "stage": "budget"}`` instead of being truncated mid-carry.
    """

    arm_id = _require_arm(arm)
    pick_pt = _require_xyz("pick_xyz", pick_xyz)
    place_pt = _require_xyz("place_xyz", place_xyz)
    _, _, pz = pick_pt
    _, _, qz = place_pt
    pick_yaw_f = _require_number("pick_yaw", pick_yaw, -2 * math.pi, 2 * math.pi)
    place_yaw_f = _require_number(
        "place_yaw", pick_yaw_f if place_yaw is None else place_yaw, -2 * math.pi, 2 * math.pi
    )
    depth_f = _require_number("depth", depth, 0.0, MAX_GRASP_DEPTH_M)
    clearance_f = _require_number("clearance", clearance, 0.02, 0.30)
    lift_f = _require_number("lift", lift, 0.01, 0.12)
    sup_z = _resolve_support_z(support_z, table_z)
    margin_f = _require_number("set_margin", set_margin, 0.0, 0.03)
    if retreat_z is not None:
        _require_number("retreat_z", retreat_z, 0.5, 1.5)
    park_spec = _require_park(park)
    budget = _require_max_actions(max_actions)

    est_grasp_z = max(sup_z + 0.004, pz - depth_f)
    est_offset = max(0.0, est_grasp_z - sup_z)
    est_set_z = qz + est_offset + margin_f
    est_lift_z = _safe_topdown_z(
        arm_id,
        pick_pt[0],
        pick_pt[1],
        est_grasp_z + lift_f,
        est_grasp_z + min(lift_f, MIN_SAFE_CLEARANCE_M),
    )
    min_need = _pick_min_actions(arm_id) + _place_min_actions(
        arm_id,
        place_pt[0],
        place_pt[1],
        est_set_z,
        clearance_f,
        park_spec,
        after_pick_z=est_lift_z,
        after_pick_xy=(pick_pt[0], pick_pt[1]),
    )
    if budget - int(_SESSION["actions"]) < min_need:
        return _budget_fail(arm_id, min_need, budget)

    picked = pick(
        arm_id,
        pick_pt,
        yaw=pick_yaw_f,
        depth=depth_f,
        clearance=clearance_f,
        lift=lift_f,
        support_z=sup_z,
        max_actions=budget,
    )
    if not picked["ok"]:
        return {
            "ok": False,
            "arm": arm_id,
            "stage": f"pick:{picked['stage']}",
            "stop_reason": picked["stop_reason"],
            "reason": picked["reason"],
            "pick": picked,
            "place": None,
            "steps_used": picked["steps_used"],
            "actions_used": picked.get("actions_used", 0),
            "actions_remaining": max(0, budget - int(_SESSION["actions"])),
        }

    placed = place(
        arm_id,
        place_pt,
        picked["bottom_offset"],
        yaw=place_yaw_f,
        clearance=clearance_f,
        set_margin=margin_f,
        retreat_z=retreat_z,
        park=park_spec,
        max_actions=budget,
    )
    total_steps = picked["steps_used"] + placed["steps_used"]
    total_actions = picked.get("actions_used", 0) + placed.get("actions_used", 0)
    if not placed["ok"]:
        return {
            "ok": False,
            "arm": arm_id,
            "stage": f"place:{placed['stage']}",
            "stop_reason": placed["stop_reason"],
            "reason": placed["reason"],
            "pick": picked,
            "place": placed,
            "steps_used": total_steps,
            "actions_used": total_actions,
            "actions_remaining": max(0, budget - int(_SESSION["actions"])),
        }
    return {
        "ok": True,
        "arm": arm_id,
        "stage": placed["stage"],
        "bottom_offset": picked["bottom_offset"],
        "set_z": placed["set_z"],
        "pose": placed["pose"],
        "pick": picked,
        "place": placed,
        "steps_used": total_steps,
        "actions_used": total_actions,
        "actions_remaining": max(0, budget - int(_SESSION["actions"])),
    }
