"""Shared constants, validation, session state, and reach geometry for ``rigid_skills``."""

from __future__ import annotations

import math
import numbers
import os
from typing import Any

ARMS = ("left", "right")
# --- Constants synced with DefaultToolset & RobotRelay (pinned by unit tests) ---
# World-frame table top height (default_toolset.TABLE_HEIGHT_M).
TABLE_Z_M = 0.765
# Arm bases on the table top (dual_x5.yml; x matches default_toolset.ARM_BASE_X_M).
ARM_BASE_XY_M = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}
# Minimum gripper gap indicating an object is held (default_toolset.CONTACT_MIN_OPENING_M).
MIN_HELD_OPENING_M = 0.004
# Maximum ARX X5 parallel-jaw opening (default_toolset.GRIPPER_MAX_OPENING_M).
GRIPPER_MAX_OPENING_M = 0.088
# Gentle touch-down stall tolerance (robot_relay.STALL_TOLERANCE_M).
STALL_TOLERANCE_M = 0.015
# Placement clearance above support surface (matches PROFILES["precision"]["tol_m"]).
SET_MARGIN_M = 0.005
# Default per-bash relay action limit (robodojo_default_toolset_programs_* max_actions_per_call).
DEFAULT_MAX_ACTIONS = 32

# --- Constants inherited from shipped skills/pick_and_place/scripts/pick_place.py ---
GRASP_DEPTH_M = 0.02
MAX_GRASP_DEPTH_M = 0.08
LIFT_M = 0.05
DOWN_PITCH = math.pi / 2
GRIPPER_DONE = ("completed", "settled")

# --- Derived / operational thresholds ---
# Default top-down wrist-neutral yaw for ARX X5 (fingers perpendicular to +x).
DEFAULT_YAW = math.pi / 2
# Vertical approach/carry/depart clearance (0.08 m in mid-workspace, clamped to the
# ARX X5 top-down spherical reach ceiling at far horizontal reach).
CLEARANCE_M = 0.08
# ARX X5 top-down spherical safe-reach envelope around (ARM_BASE_XY_M[arm], ref_z):
# keeps elbow joint q3 safely below the straight-elbow DLS IK bifurcation (~2.80 rad)
# and avoids unreachable high-clearance waypoints at far horizontal reach (r >= 0.43 m).
TOPDOWN_REACH_REF_Z_M = 0.60
TOPDOWN_SAFE_RADIUS_M = 0.525
# Minimum vertical clearance retained when clamping near the reach boundary.
MIN_SAFE_CLEARANCE_M = 0.03
# Skip redundant vertical carry_up in place() when cur_z is already >= set_z + 0.035 m
# (table-level pick lift of 0.05 m provides 0.045 m nominal clearance above set_z, leaving
# a 10 mm = 2 * precision tol_m buffer against gravity sag and float rounding).
CARRY_CLEAR_MARGIN_M = 0.035
# Pull radially inward after vertical depart when horizontal reach exceeds this radius
# (or depart hits at_reach_limit) so subsequent pitch-to-home moves start with a folded elbow.
FAR_REACH_RETRACT_R_M = 0.42
RETRACT_TARGET_R_M = 0.36
# Upper bound for bottom_offset (0.25 m tabletop object height; aligned in pick & place).
MAX_BOTTOM_OFFSET_M = 0.25
# Skip redundant release() in pick() when fingers are already within 8 mm of max opening.
OPEN_THRESHOLD_M = GRIPPER_MAX_OPENING_M - 0.008  # 0.080 m
# Empty open-gripper threshold for place() (within 3 mm of max opening).
FULLY_OPEN_M = GRIPPER_MAX_OPENING_M - 0.003  # 0.085 m
# Breakaway slip threshold: >= 4 mm closure during 5 cm precision lift (= CONTACT_MIN_OPENING_M).
MAX_LIFT_SLIP_M = MIN_HELD_OPENING_M
# 1 retry on max_steps (max 2 calls/move stage to stay within 32-action bash budget).
MOVE_RETRIES = 2

# Process-local session state for one bash invocation (tracks relay action count & cached arms).
_SESSION: dict[str, Any] = {"actions": 0, "arms": {}, "home_poses": {}}


def reset_session() -> None:
    """Reset process-local action counter and cached arm states.

    Call after mixing raw ``robot.*`` calls with ``rigid_skills`` in the same bash script
    so cached arm poses/openings stay accurate (also useful in tests).
    """

    _SESSION["actions"] = 0
    _SESSION["arms"].clear()
    _SESSION["home_poses"].clear()


def _default_max_actions() -> int:
    raw = os.environ.get("RIGID_SKILLS_MAX_ACTIONS")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_ACTIONS


def _is_real_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def _require_arm(arm: Any) -> str:
    if arm not in ARMS:
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
    return str(arm)


def _require_number(name: str, value: Any, low: float, high: float) -> float:
    if not _is_real_number(value):
        raise ValueError(f"{name}={value!r} must be a finite number in [{low:g}, {high:g}]")
    num = float(value)
    if not low <= num <= high:
        raise ValueError(f"{name}={value!r} must be a finite number in [{low:g}, {high:g}]")
    return num


def _to_float_seq(name: str, value: Any, allowed_lens: tuple[int, ...]) -> list[float]:
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f"{name} must be a numeric sequence of length {allowed_lens}")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a numeric sequence of length {allowed_lens}") from exc
    if len(items) not in allowed_lens or any(not _is_real_number(v) for v in items):
        raise ValueError(f"{name} must be {allowed_lens} finite numbers")
    return [float(v) for v in items]


def _require_xyz(name: str, value: Any) -> tuple[float, float, float]:
    vals = _to_float_seq(name, value, (3,))
    return vals[0], vals[1], vals[2]


def _require_park(park: Any) -> bool | list[float] | None:
    if park is None or park is False:
        return None
    if park is True:
        return True
    return _to_float_seq("park", park, (3, 6))


def _resolve_support_z(support_z: Any, table_z: Any) -> float:
    if table_z is not None:
        if support_z != TABLE_Z_M:
            raise ValueError("pass either support_z or table_z, not both")
        support_z = table_z
    return _require_number("support_z", support_z, 0.0, 1.5)


def _require_max_actions(max_actions: Any) -> int:
    if max_actions is None:
        return _default_max_actions()
    if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
        raise ValueError(f"max_actions={max_actions!r} must be a positive integer")
    return max_actions


def _update_session_arms(result: dict[str, Any]) -> None:
    arms = result.get("arms")
    if not isinstance(arms, dict):
        return
    for arm_name, state in arms.items():
        if not isinstance(state, dict):
            continue
        cached = _SESSION["arms"].setdefault(arm_name, {})
        if isinstance(state.get("pose"), list) and len(state["pose"]) >= 6:
            cached["pose"] = [float(v) for v in state["pose"][:6]]
        opening = state.get("opening_m")
        if _is_real_number(opening):
            cached["opening_m"] = float(opening)
        home = state.get("home_pose")
        if isinstance(home, list) and len(home) == 6:
            _SESSION["home_poses"][arm_name] = [float(v) for v in home]


def _cached_arm(arm: str) -> dict[str, Any]:
    state = _SESSION["arms"].get(arm)
    return dict(state) if isinstance(state, dict) else {}


def _budget_fail(arm: str, need: int, max_actions: int) -> dict[str, Any]:
    used = int(_SESSION["actions"])
    rem = max(0, max_actions - used)
    return {
        "ok": False,
        "arm": arm,
        "stage": "budget",
        "stop_reason": "action_budget",
        "reason": f"need at least {need} actions, only {rem} remaining of {max_actions}",
        "actions_used": 0,
        "session_actions": used,
        "actions_remaining": rem,
        "steps_used": 0,
        "stages": [],
    }


def _arm_reach_r(arm: str, x: float, y: float) -> float:
    bx, by = ARM_BASE_XY_M[arm]
    return math.hypot(x - bx, y - by)


def _safe_topdown_z(arm: str, x: float, y: float, desired_z: float, floor_z: float) -> float:
    """Clamp top-down grasp-site height to ARX X5's non-singular reach sphere at (x, y).

    Never raises above ``desired_z`` and never drops below ``min(desired_z, floor_z)``.
    """

    r = _arm_reach_r(arm, x, y)
    if r >= TOPDOWN_SAFE_RADIUS_M:
        return min(desired_z, floor_z)
    cap = TOPDOWN_REACH_REF_Z_M + math.sqrt(TOPDOWN_SAFE_RADIUS_M**2 - r**2)
    return min(desired_z, max(floor_z, cap))


def _retract_xy(
    arm: str, x: float, y: float, target_r: float = RETRACT_TARGET_R_M
) -> tuple[float, float]:
    """Pull (x, y) radially toward the arm's base to ``target_r``."""

    bx, by = ARM_BASE_XY_M[arm]
    dx, dy = x - bx, y - by
    r = math.hypot(dx, dy)
    if r <= target_r or r < 1e-6:
        return x, y
    scale = target_r / r
    return round(bx + dx * scale, 4), round(by + dy * scale, 4)


def _pose_xyz(
    pose: Any,
    fallback_x: float,
    fallback_y: float,
    fallback_z: float,
) -> tuple[float, float, float]:
    if isinstance(pose, list) and len(pose) >= 3:
        return float(pose[0]), float(pose[1]), float(pose[2])
    return fallback_x, fallback_y, fallback_z


def _pick_min_actions(arm: str) -> int:
    cached = _cached_arm(arm)
    opening = cached.get("opening_m")
    if opening is None:
        # Unknown gripper state: observe + approach + descend + grasp + lift (5)
        return 5
    need_open = 1 if opening <= MIN_HELD_OPENING_M else 0
    return 4 + need_open


def _place_obs_and_start(
    arm: str,
    cached: dict[str, Any],
    park_spec: bool | list[float] | None,
    after_pick_z: float | None,
    after_pick_xy: tuple[float, float] | None,
) -> tuple[int, float | None, tuple[float, float] | None]:
    if after_pick_z is None:
        need_obs = int(
            cached.get("opening_m") is None
            or cached.get("pose") is None
            or (park_spec is True and arm not in _SESSION["home_poses"])
        )
        cur_pose = cached.get("pose")
        cur_z = float(cur_pose[2]) if cur_pose is not None else None
        cur_xy = (float(cur_pose[0]), float(cur_pose[1])) if cur_pose is not None else None
        return need_obs, cur_z, cur_xy
    # Warm pick() skips observe(), so place() will call observe() for home_pose.
    need_obs = int(
        park_spec is True
        and arm not in _SESSION["home_poses"]
        and cached.get("opening_m") is not None
    )
    return need_obs, after_pick_z, after_pick_xy


def _place_carry_up_actions(
    arm: str,
    qx: float,
    qy: float,
    set_z: float,
    clearance: float,
    cur_z: float | None,
    cur_xy: tuple[float, float] | None,
) -> int:
    if cur_z is None or cur_z >= set_z + CARRY_CLEAR_MARGIN_M:
        return 0
    min_clear = min(clearance, MIN_SAFE_CLEARANCE_M)
    above_z = _safe_topdown_z(arm, qx, qy, max(set_z + clearance, cur_z), set_z + min_clear)
    carry_up_z = (
        _safe_topdown_z(arm, cur_xy[0], cur_xy[1], above_z, cur_z)
        if cur_xy is not None
        else above_z
    )
    return 1 if carry_up_z > cur_z + 0.01 else 0


def _place_min_actions(
    arm: str,
    qx: float,
    qy: float,
    set_z: float,
    clearance: float,
    park_spec: bool | list[float] | None,
    *,
    after_pick_z: float | None = None,
    after_pick_xy: tuple[float, float] | None = None,
) -> int:
    cached = _cached_arm(arm)
    need_obs, cur_z, cur_xy = _place_obs_and_start(
        arm, cached, park_spec, after_pick_z, after_pick_xy
    )
    carry_up = _place_carry_up_actions(arm, qx, qy, set_z, clearance, cur_z, cur_xy)
    retract_n = 1 if _arm_reach_r(arm, qx, qy) > FAR_REACH_RETRACT_R_M else 0
    park_n = 1 if park_spec is not None else 0
    # above + set + release + depart = 4
    return need_obs + carry_up + 4 + retract_n + park_n
