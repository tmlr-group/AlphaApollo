"""Precision top-down ``place`` implementation for ``rigid_skills``."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from robot import observe, release

try:
    if not __package__:
        raise ImportError
    from . import _rigid_skills_common as _c
    from ._rigid_skills_runner import _Runner
except ImportError:
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.append(_scripts_dir)
    import _rigid_skills_common as _c
    from _rigid_skills_runner import _Runner


def _observe_held_arm_for_place(
    run: _Runner,
    arm_id: str,
    park_spec: bool | list[float] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cached = _c._cached_arm(arm_id)
    need_obs = (
        cached.get("opening_m") is None
        or cached.get("pose") is None
        or (park_spec is True and arm_id not in _c._SESSION["home_poses"])
    )
    obs: dict[str, Any] | None = None
    if need_obs:
        obs = run.call("observe", observe, cameras=["head"])
        if run.ended or obs["stop_reason"] == "error":
            return run.fail("observe", obs), cached
        cached = _c._cached_arm(arm_id)

    obs_opening = cached.get("opening_m")
    if (
        obs_opening is None
        or obs_opening <= _c.MIN_HELD_OPENING_M
        or obs_opening >= _c.FULLY_OPEN_M
    ):
        ref = obs if obs is not None else {"stop_reason": "not_holding", "arms": {arm_id: cached}}
        return run.fail("observe", ref, reason="not_holding", opening_m=obs_opening), cached
    return None, cached


def _carry_to_above(
    run: _Runner,
    arm_id: str,
    qx: float,
    qy: float,
    set_z: float,
    above_z: float,
    cur_x: float,
    cur_y: float,
    cur_z: float,
    cur_yaw: float,
    yaw_f: float,
) -> dict[str, Any] | None:
    if cur_z < set_z + _c.CARRY_CLEAR_MARGIN_M:
        carry_up_z = _c._safe_topdown_z(arm_id, cur_x, cur_y, above_z, cur_z)
        if carry_up_z > cur_z + 0.01:
            up = run.go("carry_up", cur_x, cur_y, carry_up_z, cur_yaw, profile="approach")
            if run.ended or up["stop_reason"] != "reached":
                return run.fail("carry_up", up, holding=not run.lost(up))
            if run.lost(up):
                return run.fail("carry_up", up, reason="slipped", holding=False)

    above = run.go("above", qx, qy, above_z, yaw_f, profile="approach")
    if run.ended or above["stop_reason"] != "reached":
        return run.fail("above", above, holding=not run.lost(above))
    if run.lost(above):
        return run.fail("above", above, reason="slipped", holding=False)
    return None


def _set_and_release(
    run: _Runner,
    arm_id: str,
    qx: float,
    qy: float,
    set_z: float,
    above_z: float,
    yaw_f: float,
) -> dict[str, Any] | None:
    down = run.go("set", qx, qy, set_z, yaw_f, profile="precision")
    if run.ended:
        return run.fail("set", down, set_z=round(set_z, 4))
    if down["stop_reason"] != "reached" and not run.gentle_stall(down):
        holding = not run.lost(down)
        if holding and not run.ended:
            run.go("recover_rise", qx, qy, above_z, yaw_f, profile="approach", calls=1)
        return run.fail("set", down, holding=holding, set_z=round(set_z, 4))
    if run.lost(down):
        return run.fail("set", down, reason="slipped", holding=False, set_z=round(set_z, 4))

    opened = run.call("release", release, arms=[arm_id])
    if run.ended or opened["stop_reason"] not in _c.GRIPPER_DONE:
        return run.fail("release", opened, set_z=round(set_z, 4))
    return None


def _maybe_retract_after_depart(
    run: _Runner,
    arm_id: str,
    qx: float,
    qy: float,
    depart_z: float,
    yaw_f: float,
    set_z: float,
    budget: int,
    park_spec: bool | list[float] | None,
    away: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    away_state = run.arm_state(away)
    ax, ay, az = _c._pose_xyz(away_state.get("pose"), qx, qy, depart_z)
    away_r = _c._arm_reach_r(arm_id, ax, ay)
    need_retract = (away_r > _c.FAR_REACH_RETRACT_R_M) or (
        bool(away_state.get("at_reach_limit")) and away_r > _c.RETRACT_TARGET_R_M
    )
    min_after_retract = 1 if park_spec is not None else 0
    if not (need_retract and (budget - int(_c._SESSION["actions"])) > min_after_retract):
        return None, away, "depart"
    rx, ry = _c._retract_xy(arm_id, ax, ay, _c.RETRACT_TARGET_R_M)
    if math.hypot(rx - ax, ry - ay) < 0.01:
        return None, away, "depart"
    retracted = run.go("retract", rx, ry, az, yaw_f, profile="approach", calls=1)
    if run.ended or retracted["stop_reason"] != "reached":
        return run.fail("retract", retracted, placed=True, set_z=round(set_z, 4)), away, "depart"
    return None, retracted, "retract"


def _resolve_park_pose(
    park_spec: bool | list[float],
    home_pose: list[float] | None,
    yaw_f: float,
) -> list[float] | None:
    if park_spec is True:
        return list(home_pose) if isinstance(home_pose, list) and len(home_pose) == 6 else None
    if len(park_spec) == 3:
        return [park_spec[0], park_spec[1], park_spec[2], 0.0, _c.DOWN_PITCH, yaw_f]
    return list(park_spec)


def _maybe_park_after_depart(
    run: _Runner,
    park_spec: bool | list[float] | None,
    home_pose: list[float] | None,
    yaw_f: float,
    set_z: float,
    last_result: dict[str, Any],
    final_stage: str,
) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    if park_spec is None:
        return None, last_result, final_stage
    park_pose = _resolve_park_pose(park_spec, home_pose, yaw_f)
    if park_pose is None:
        return None, last_result, final_stage
    parked = run.go_pose("park", park_pose, profile="approach")
    if run.ended or parked["stop_reason"] != "reached":
        return run.fail("park", parked, set_z=round(set_z, 4)), last_result, final_stage
    return None, parked, "park"


def place(
    arm: str,
    xyz: Any,
    bottom_offset: float,
    yaw: float | None = None,
    *,
    clearance: float = _c.CLEARANCE_M,
    set_margin: float = _c.SET_MARGIN_M,
    retreat_z: float | None = None,
    park: Any = None,
    max_actions: int | None = None,
) -> dict[str, Any]:
    """Carry clear, precision set-down using ``bottom_offset``, release, and vertical depart.

    ``bottom_offset`` (metres from grasp site to held object bottom, as returned by
    :func:`pick`) is required so objects are never pressed blindly into the support surface.
    ``yaw=None`` preserves the arm's current yaw. Uses 4-5 relay actions when arm state is
    cached (5-6 on cold start, +1 for automatic radial ``retract`` at far reach or
    ``at_reach_limit``, +1 with ``park``).
    """

    arm_id = _c._require_arm(arm)
    qx, qy, qz = _c._require_xyz("xyz", xyz)
    offset_f = _c._require_number("bottom_offset", bottom_offset, 0.0, _c.MAX_BOTTOM_OFFSET_M)
    yaw_arg = None if yaw is None else _c._require_number("yaw", yaw, -2 * math.pi, 2 * math.pi)
    clearance_f = _c._require_number("clearance", clearance, 0.02, 0.30)
    margin_f = _c._require_number("set_margin", set_margin, 0.0, 0.03)
    retreat_f = None if retreat_z is None else _c._require_number("retreat_z", retreat_z, 0.5, 1.5)
    park_spec = _c._require_park(park)
    budget = _c._require_max_actions(max_actions)

    set_z = qz + offset_f + margin_f
    min_need = _c._place_min_actions(arm_id, qx, qy, set_z, clearance_f, park_spec)
    if budget - int(_c._SESSION["actions"]) < min_need:
        return _c._budget_fail(arm_id, min_need, budget)

    run = _Runner(arm_id, budget)
    err, cached = _observe_held_arm_for_place(run, arm_id, park_spec)
    if err is not None:
        return err

    cur_pose = cached.get("pose")
    cur_x, cur_y, cur_z = _c._pose_xyz(cur_pose, qx, qy, set_z)
    cur_yaw = (
        float(cur_pose[5]) if isinstance(cur_pose, list) and len(cur_pose) >= 6 else _c.DEFAULT_YAW
    )
    yaw_f = cur_yaw if yaw_arg is None else yaw_arg
    home_pose = _c._SESSION["home_poses"].get(arm_id)

    min_clear = min(clearance_f, _c.MIN_SAFE_CLEARANCE_M)
    above_z = _c._safe_topdown_z(arm_id, qx, qy, max(set_z + clearance_f, cur_z), set_z + min_clear)
    # Default vertical depart reuses the already reach-clamped above_z (at extreme reach
    # r >= 0.48 m with deep grasps, set_z + min_clear trades extra clearance for staying inside
    # ARX X5's reachable envelope before retracting).
    depart_z = retreat_f if retreat_f is not None else above_z

    err = _carry_to_above(run, arm_id, qx, qy, set_z, above_z, cur_x, cur_y, cur_z, cur_yaw, yaw_f)
    if err is not None:
        return err

    err = _set_and_release(run, arm_id, qx, qy, set_z, above_z, yaw_f)
    if err is not None:
        return err

    away = run.go("depart", qx, qy, depart_z, yaw_f, profile="approach")
    if run.ended or away["stop_reason"] != "reached":
        return run.fail("depart", away, set_z=round(set_z, 4))

    err, last_result, final_stage = _maybe_retract_after_depart(
        run, arm_id, qx, qy, depart_z, yaw_f, set_z, budget, park_spec, away
    )
    if err is not None:
        return err

    err, last_result, final_stage = _maybe_park_after_depart(
        run, park_spec, home_pose, yaw_f, set_z, last_result, final_stage
    )
    if err is not None:
        return err

    return {
        "ok": True,
        "arm": arm_id,
        "stage": final_stage,
        "set_z": round(set_z, 4),
        "pose": run.arm_state(last_result).get("pose"),
        "yaw": yaw_f,
        "steps_used": run.steps_used,
        "actions_used": run.actions_used_in_call,
        "actions_remaining": max(0, budget - int(_c._SESSION["actions"])),
        "stages": run.stages,
    }
