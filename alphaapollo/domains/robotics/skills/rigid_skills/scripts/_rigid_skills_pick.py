"""Precision top-down ``pick`` implementation for ``rigid_skills``."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from robot import grasp, observe, release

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


def _back_off_pick(
    run: _Runner,
    arm_id: str,
    *,
    need_open: bool,
    last_result: dict[str, Any],
    px: float,
    py: float,
    grasp_z: float,
    approach_z: float,
    yaw_f: float,
) -> None:
    if run.ended:
        return
    pose = run.arm_state(last_result).get("pose")
    if need_open:
        opened = run.call("recover_open", release, arms=[arm_id])
        pose = run.arm_state(opened).get("pose") or pose
        if run.ended:
            return
    rx, ry, rz = _c._pose_xyz(pose, px, py, grasp_z)
    if rz < approach_z - 0.01:
        run.go("recover_rise", rx, ry, approach_z, yaw_f, profile="approach", calls=1)


def _ensure_gripper_open_for_pick(run: _Runner, arm_id: str) -> dict[str, Any] | None:
    cached = _c._cached_arm(arm_id)
    cur_opening = cached.get("opening_m")
    obs: dict[str, Any] | None = None
    if cur_opening is None:
        obs = run.call("observe", observe, cameras=["head"])
        if run.ended or obs["stop_reason"] == "error":
            return run.fail("observe", obs)
        cur_opening = run.opening(obs)

    if cur_opening is not None and _c.MIN_HELD_OPENING_M < cur_opening < _c.OPEN_THRESHOLD_M:
        # Gripper is partially closed (likely holding an object); refuse to blindly drop it.
        ref = (
            obs if obs is not None else {"stop_reason": "already_holding", "arms": {arm_id: cached}}
        )
        return run.fail(
            "observe",
            ref,
            holding=True,
            opening_m=cur_opening,
            reason="already_holding",
        )
    if cur_opening is None or cur_opening <= _c.MIN_HELD_OPENING_M:
        opened = run.call("open", release, arms=[arm_id])
        if run.ended or opened["stop_reason"] not in _c.GRIPPER_DONE:
            return run.fail("open", opened)
    return None


def _approach_and_descend(
    run: _Runner,
    arm_id: str,
    px: float,
    py: float,
    approach_z: float,
    grasp_z: float,
    yaw_f: float,
) -> dict[str, Any] | None:
    app = run.go("approach", px, py, approach_z, yaw_f, profile="approach")
    if run.ended or app["stop_reason"] != "reached":
        return run.fail("approach", app)

    desc = run.go("descend", px, py, grasp_z, yaw_f, profile="precision")
    if run.ended:
        return run.fail("descend", desc)
    if desc["stop_reason"] != "reached" and not run.gentle_stall(desc):
        _back_off_pick(
            run,
            arm_id,
            need_open=False,
            last_result=desc,
            px=px,
            py=py,
            grasp_z=grasp_z,
            approach_z=approach_z,
            yaw_f=yaw_f,
        )
        return run.fail("descend", desc)
    return None


def _grasp_and_measure_offset(
    run: _Runner,
    arm_id: str,
    px: float,
    py: float,
    grasp_z: float,
    approach_z: float,
    yaw_f: float,
    sup_z: float,
) -> tuple[dict[str, Any] | None, float, float | None, float]:
    closed = run.call("grasp", grasp, arms=[arm_id])
    if run.ended:
        return run.fail("grasp", closed), 0.0, None, 0.0
    if closed["stop_reason"] not in _c.GRIPPER_DONE:
        _back_off_pick(
            run,
            arm_id,
            need_open=True,
            last_result=closed,
            px=px,
            py=py,
            grasp_z=grasp_z,
            approach_z=approach_z,
            yaw_f=yaw_f,
        )
        return run.fail("grasp", closed, contact=False), 0.0, None, 0.0
    closed_state = run.arm_state(closed)
    if not bool(closed_state.get("contact")):
        _back_off_pick(
            run,
            arm_id,
            need_open=True,
            last_result=closed,
            px=px,
            py=py,
            grasp_z=grasp_z,
            approach_z=approach_z,
            yaw_f=yaw_f,
        )
        return run.fail("grasp", closed, contact=False, reason="no_contact"), 0.0, None, 0.0

    _, _, actual_grasp_z = _c._pose_xyz(closed_state.get("pose"), px, py, grasp_z)
    grasp_opening = run.opening(closed)
    raw_offset = actual_grasp_z - sup_z
    if raw_offset > _c.MAX_BOTTOM_OFFSET_M:
        err = run.fail(
            "grasp",
            closed,
            holding=True,
            bottom_offset=round(raw_offset, 4),
            reason=f"bottom_offset {raw_offset:.4f}m exceeds max {_c.MAX_BOTTOM_OFFSET_M}m",
        )
        return err, actual_grasp_z, grasp_opening, 0.0
    return None, actual_grasp_z, grasp_opening, round(max(0.0, raw_offset), 4)


def _lift_and_check_slip(
    run: _Runner,
    arm_id: str,
    px: float,
    py: float,
    actual_grasp_z: float,
    grasp_z: float,
    approach_z: float,
    lift_f: float,
    yaw_f: float,
    grasp_opening: float | None,
    bottom_offset: float,
) -> tuple[dict[str, Any] | None, dict[str, Any], float | None]:
    lift_z = _c._safe_topdown_z(
        arm_id,
        px,
        py,
        actual_grasp_z + lift_f,
        actual_grasp_z + min(lift_f, _c.MIN_SAFE_CLEARANCE_M),
    )
    lifted = run.go("lift", px, py, lift_z, yaw_f, profile="precision")
    if run.ended:
        return run.fail("lift", lifted, bottom_offset=bottom_offset), lifted, None
    lift_opening = run.opening(lifted)
    slipped = run.lost(lifted) or (
        grasp_opening is not None
        and lift_opening is not None
        and (grasp_opening - lift_opening) >= _c.MAX_LIFT_SLIP_M
    )
    if slipped:
        _back_off_pick(
            run,
            arm_id,
            need_open=True,
            last_result=lifted,
            px=px,
            py=py,
            grasp_z=grasp_z,
            approach_z=approach_z,
            yaw_f=yaw_f,
        )
        err = run.fail(
            "lift",
            lifted,
            reason="slipped",
            opening_m=lift_opening,
            bottom_offset=bottom_offset,
        )
        return err, lifted, lift_opening
    if lifted["stop_reason"] != "reached":
        err = run.fail(
            "lift",
            lifted,
            holding=True,
            opening_m=lift_opening,
            bottom_offset=bottom_offset,
        )
        return err, lifted, lift_opening
    return None, lifted, lift_opening


def pick(
    arm: str,
    xyz: Any,
    yaw: float = _c.DEFAULT_YAW,
    depth: float = _c.GRASP_DEPTH_M,
    *,
    clearance: float = _c.CLEARANCE_M,
    lift: float = _c.LIFT_M,
    support_z: float = _c.TABLE_Z_M,
    table_z: float | None = None,
    max_actions: int | None = None,
) -> dict[str, Any]:
    """Precision top-down pick with guarded open, contact check, and slip-checked lift.

    Uses 4 relay actions when gripper state is cached open (5 on cold start). Returns
    ``{"ok": True, "arm", "stage", "bottom_offset", "opening_m", "pose", "yaw",
    "steps_used", "actions_used", "actions_remaining", "stages"}`` on success.
    Pass ``bottom_offset`` into :func:`place`.
    """

    arm_id = _c._require_arm(arm)
    px, py, pz = _c._require_xyz("xyz", xyz)
    yaw_f = _c._require_number("yaw", yaw, -2 * math.pi, 2 * math.pi)
    depth_f = _c._require_number("depth", depth, 0.0, _c.MAX_GRASP_DEPTH_M)
    clearance_f = _c._require_number("clearance", clearance, 0.02, 0.30)
    lift_f = _c._require_number("lift", lift, 0.01, 0.12)
    sup_z = _c._resolve_support_z(support_z, table_z)
    budget = _c._require_max_actions(max_actions)

    min_need = _c._pick_min_actions(arm_id)
    if budget - int(_c._SESSION["actions"]) < min_need:
        return _c._budget_fail(arm_id, min_need, budget)

    grasp_z = max(sup_z + 0.004, pz - depth_f)
    min_clear = min(clearance_f, _c.MIN_SAFE_CLEARANCE_M)
    approach_z = _c._safe_topdown_z(
        arm_id,
        px,
        py,
        max(pz, grasp_z) + clearance_f,
        max(pz, grasp_z) + min_clear,
    )
    run = _Runner(arm_id, budget)

    err = _ensure_gripper_open_for_pick(run, arm_id)
    if err is not None:
        return err

    err = _approach_and_descend(run, arm_id, px, py, approach_z, grasp_z, yaw_f)
    if err is not None:
        return err

    err, actual_grasp_z, grasp_opening, bottom_offset = _grasp_and_measure_offset(
        run, arm_id, px, py, grasp_z, approach_z, yaw_f, sup_z
    )
    if err is not None:
        return err

    err, lifted, lift_opening = _lift_and_check_slip(
        run,
        arm_id,
        px,
        py,
        actual_grasp_z,
        grasp_z,
        approach_z,
        lift_f,
        yaw_f,
        grasp_opening,
        bottom_offset,
    )
    if err is not None:
        return err

    return {
        "ok": True,
        "arm": arm_id,
        "stage": "lift",
        "bottom_offset": bottom_offset,
        "opening_m": lift_opening,
        "pose": run.arm_state(lifted).get("pose"),
        "yaw": yaw_f,
        "steps_used": run.steps_used,
        "actions_used": run.actions_used_in_call,
        "actions_remaining": max(0, budget - int(_c._SESSION["actions"])),
        "stages": run.stages,
    }
