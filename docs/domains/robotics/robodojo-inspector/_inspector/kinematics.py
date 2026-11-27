"""3D kinematics, skeleton/rigid-body extraction, step entries, and transport truth."""

from __future__ import annotations

import math
from typing import Any

from .constants import (
    CAM_TO_ROLE,
    CARRY_DROP_LOCAL_DRIFT_M,
    CONTACT_MIN_OPENING_M,
    GRASP_LIFT_MIN_DZ_M,
    GRASP_LIFT_WINDOW_STEPS,
    GRASP_SITE_LOCAL_M,
    GRIPPER_MAX_OPENING_M,
    RELEASE_SETTLE_WINDOW_STEPS,
    SKELETON_LINKS,
    TRANSPORT_MIN_REST_Z_M,
    TRANSPORT_MIN_XY_DISP_M,
    round_nested,
)


def quat_xyzw_rotate(
    q: list[float] | tuple[float, ...], v: tuple[float, float, float]
) -> list[float]:
    """Rotate 3D vector v by quaternion [x, y, z, w]."""
    if not q or len(q) != 4:
        return [round(v[0], 4), round(v[1], 4), round(v[2], 4)]
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm > 1e-9:
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    rx = vx + w * tx + (y * tz - z * ty)
    ry = vy + w * ty + (z * tx - x * tz)
    rz = vz + w * tz + (x * ty - y * tx)
    return [rx, ry, rz]


def compute_site_pos(
    eef_pos: list[float] | None, eef_quat_xyzw: list[float] | None
) -> list[float] | None:
    if not eef_pos or len(eef_pos) != 3:
        return None
    offset = quat_xyzw_rotate(eef_quat_xyzw or [0.0, 0.0, 0.0, 1.0], GRASP_SITE_LOCAL_M)
    return [round(float(eef_pos[i]) + offset[i], 4) for i in range(3)]


def quat_xyzw_to_mat(q: list[float] | tuple[float, ...] | None) -> list[list[float]]:
    if not q or len(q) != 4:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-9:
        x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat_T_vec(m: list[list[float]], v: list[float]) -> list[float]:
    return [sum(m[r][c] * v[r] for r in range(3)) for c in range(3)]


def dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def dist2(a: list[float], b: list[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def extract_rigid_positions(bodies: dict[str, Any]) -> dict[str, list[float]]:
    if not bodies:
        return {}
    out: dict[str, list[float]] = {}
    for key, val in bodies.items():
        if not isinstance(key, str) or not key.startswith("/rigid/"):
            continue
        pos = val.get("pos") if isinstance(val, dict) else None
        if isinstance(pos, list) and len(pos) >= 3:
            out[key] = [float(pos[0]), float(pos[1]), float(pos[2])]
    return out


def extract_skeleton(bodies: dict[str, Any]) -> dict[str, list[list[float]]]:
    if not bodies:
        return {}
    out: dict[str, list[list[float]]] = {}
    for robot_key, arm_name in (("/robot0/", "left"), ("/robot1/", "right")):
        pts: list[list[float]] = []
        for link in SKELETON_LINKS:
            b = bodies.get(robot_key + link)
            pos = b.get("pos") if isinstance(b, dict) else None
            if isinstance(pos, list) and len(pos) == 3:
                pts.append(
                    [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)]
                )
        if pts:
            out[arm_name] = pts
    return out


def build_step_entry(
    *,
    step_idx: int,
    obs: dict[str, Any],
    cmd_action: dict[str, Any] | None,
    skeleton: dict[str, Any],
    native_score: float,
) -> dict[str, Any]:
    bmeta = obs.get("backend_metadata") or {}
    roles = bmeta.get("artifact_roles") or {}
    views = {cam: roles.get(role) for cam, role in CAM_TO_ROLE.items()}

    env_cams = ((bmeta.get("environment") or {}).get("cameras")) or {}
    cameras = {}
    for cam, role in CAM_TO_ROLE.items():
        cinfo = env_cams.get(role)
        if isinstance(cinfo, dict) and "intrinsics" in cinfo and "extrinsics" in cinfo:
            cameras[cam] = {
                "K": round_nested(cinfo["intrinsics"], 4),
                "T": round_nested(cinfo["extrinsics"], 5),
            }

    state_arms = ((obs.get("state") or {}).get("arms")) or {}
    cmd_targets = ((cmd_action or {}).get("arguments") or {}).get("targets") or {}
    arms_out: dict[str, Any] = {}
    for arm in ("left", "right"):
        ainfo = state_arms.get(arm) or {}
        eef_pos = ainfo.get("end_effector_position_m")
        eef_quat = ainfo.get("end_effector_quaternion_xyzw")
        site_pos = compute_site_pos(eef_pos, eef_quat)
        grip_norm = float(ainfo.get("gripper_opening", 1.0))
        ct = cmd_targets.get(arm) or {}
        cmd_pos = ct.get("position")
        cmd_quat = ct.get("quaternion_xyzw")
        cmd_site = compute_site_pos(cmd_pos, cmd_quat) if cmd_pos else None
        arms_out[arm] = {
            "site_pos": site_pos,
            "eef_pos": round_nested(eef_pos, 4) if eef_pos else None,
            "eef_quat": round_nested(eef_quat, 4) if eef_quat else None,
            "opening_m": round(grip_norm * GRIPPER_MAX_OPENING_M, 4),
            "cmd_site_pos": cmd_site,
            "cmd_closed": ct.get("gripper_closed"),
        }

    return {
        "step": step_idx,
        "turn_index": 0,
        "views": views,
        "cameras": cameras,
        "arms": arms_out,
        "skeleton": skeleton,
        "score": round(native_score, 4),
    }


def _receipt_turn_key(r_row: dict[str, Any], idx_r: int) -> tuple[str, Any]:
    orig = r_row.get("origin")
    if isinstance(orig, dict) and orig.get("call_id"):
        return ("call", orig["call_id"])
    if r_row.get("call_id"):
        return ("call", r_row["call_id"])
    return ("idx", idx_r)


def _closing_arms_for_receipt(r: dict[str, Any], res: dict[str, Any]) -> list[str]:
    if not res.get("executed"):
        return []
    r_args = r.get("args") if isinstance(r.get("args"), dict) else {}
    if r.get("tool") == "grasp":
        return [a for a in (r_args.get("arms") or []) if a in ("left", "right")]
    if r.get("tool") == "move":
        closing: list[str] = []
        for tg in r_args.get("targets") or []:
            if not isinstance(tg, dict):
                continue
            a_name = tg.get("arm")
            a_res = (res.get("arms") or {}).get(a_name) or {}
            if (
                a_name in ("left", "right")
                and tg.get("gripper") == "close"
                and a_res.get("pose_reached")
            ):
                closing.append(a_name)
        return closing
    return []


def _find_matching_release_idx(
    raw_receipts: list[dict[str, Any]], start_idx: int, arm: str
) -> int | None:
    for j in range(start_idx + 1, len(raw_receipts)):
        rj = raw_receipts[j]
        res_j = rj.get("result") if isinstance(rj.get("result"), dict) else {}
        if not res_j.get("executed"):
            continue
        rj_args = rj.get("args") if isinstance(rj.get("args"), dict) else {}
        if rj.get("tool") == "release" and arm in (rj_args.get("arms") or []):
            return j
        if rj.get("tool") == "move":
            for tg_j in rj_args.get("targets") or []:
                if (
                    isinstance(tg_j, dict)
                    and tg_j.get("arm") == arm
                    and tg_j.get("gripper") in ("open", 1, 0.088)
                    and ((res_j.get("arms") or {}).get(arm) or {}).get("pose_reached", True)
                ):
                    return j
    return None


def _is_carry_dropped(
    *,
    arm: str,
    gs_g: list[float],
    rm_arm_g: list[list[float]],
    obj_pos_g: list[float],
    arm_st_ce: dict[str, Any],
    obj_pos_ce: list[float],
) -> bool:
    rel_vec_0 = mat_T_vec(rm_arm_g, [obj_pos_g[c] - gs_g[c] for c in range(3)])
    gs_ce = arm_st_ce.get("site_pos") or gs_g
    rm_arm_ce = quat_xyzw_to_mat(arm_st_ce.get("eef_quat"))
    rel_vec_ce = mat_T_vec(rm_arm_ce, [obj_pos_ce[c] - gs_ce[c] for c in range(3)])
    local_drift_ce = dist3(rel_vec_0, rel_vec_ce)
    opening_ce = float(arm_st_ce.get("opening_m") or 0.0)
    return (opening_ce < CONTACT_MIN_OPENING_M) or (
        local_drift_ce > CARRY_DROP_LOCAL_DRIFT_M
        and (obj_pos_ce[2] - obj_pos_g[2]) < GRASP_LIFT_MIN_DZ_M
    )


def _build_transport_record(
    *,
    i: int,
    rel_idx: int,
    arm: str,
    best_k: str,
    step_g: int,
    step_gb: int,
    carry_end: int,
    max_sim_step: int,
    obj_pos_g: list[float],
    obj_pos_ce: list[float],
    raw_receipts: list[dict[str, Any]],
    control_steps: list[dict[str, Any]],
    get_rigid_map: Any,
) -> dict[str, Any] | None:
    step_r = min(max_sim_step, max(0, int(raw_receipts[rel_idx].get("sim_step") or 0)))
    settle_step = max(step_r, min(max_sim_step, carry_end + RELEASE_SETTLE_WINDOW_STEPS))
    pos_rest = get_rigid_map(settle_step).get(best_k, obj_pos_ce)
    if not (
        dist2(obj_pos_g, pos_rest) > TRANSPORT_MIN_XY_DISP_M
        and pos_rest[2] > TRANSPORT_MIN_REST_Z_M
    ):
        return None
    turn_keys = {_receipt_turn_key(raw_receipts[k], k) for k in range(i, rel_idx + 1)}
    used_prog = any(isinstance(raw_receipts[k].get("origin"), dict) for k in range(i, rel_idx + 1))
    return {
        "arm": arm,
        "body": best_k,
        "step_start": step_gb,
        "step_end": step_r,
        "turn_start": control_steps[min(max_sim_step, step_g)]["turn_index"],
        "turn_end": control_steps[min(max_sim_step, step_r)]["turn_index"],
        "calls": rel_idx - i + 1,
        "steps": step_r - step_gb,
        "turns": len(turn_keys),
        "used_program": used_prog,
    }


def _evaluate_arm_transport(
    *,
    i: int,
    r: dict[str, Any],
    res: dict[str, Any],
    arm: str,
    step_g: int,
    step_gb: int,
    max_sim_step: int,
    rig_g: dict[str, list[float]],
    avail_keys: list[str],
    step_arms_g: dict[str, Any],
    raw_receipts: list[dict[str, Any]],
    control_steps: list[dict[str, Any]],
    get_rigid_map: Any,
    slip_calls: set[str],
) -> dict[str, Any] | None:
    arm_st_g = step_arms_g.get(arm) or {}
    gs_g = arm_st_g.get("site_pos") or [0.0, 0.0, 0.0]
    rm_arm_g = quat_xyzw_to_mat(arm_st_g.get("eef_quat"))
    pose_g = (((res.get("arms") or {}).get(arm) or {}).get("pose") or gs_g)[:3]
    best_k = min(avail_keys, key=lambda k: dist3(pose_g, rig_g[k]))
    obj_pos_g = rig_g[best_k]

    rel_idx = _find_matching_release_idx(raw_receipts, i, arm)
    carry_end_raw = (
        (int(raw_receipts[rel_idx - 1].get("sim_step") or 0) if rel_idx > 0 else 0)
        if rel_idx is not None
        else max_sim_step
    )
    carry_end = max(step_g, min(carry_end_raw, max_sim_step))
    lift_win_end = min(carry_end, step_g + GRASP_LIFT_WINDOW_STEPS)

    max_dz_win = max(
        (
            pos_s[2] - obj_pos_g[2]
            for s_step in range(step_g, lift_win_end + 1)
            if (pos_s := get_rigid_map(s_step).get(best_k)) is not None
        ),
        default=0.0,
    )
    if max_dz_win <= GRASP_LIFT_MIN_DZ_M:
        return None

    obj_pos_ce = get_rigid_map(carry_end).get(best_k, obj_pos_g)
    if _is_carry_dropped(
        arm=arm,
        gs_g=gs_g,
        rm_arm_g=rm_arm_g,
        obj_pos_g=obj_pos_g,
        arm_st_ce=control_steps[carry_end]["arms"].get(arm) or {},
        obj_pos_ce=obj_pos_ce,
    ):
        orig_g = r.get("origin")
        if isinstance(orig_g, dict) and isinstance(orig_g.get("call_id"), str):
            slip_calls.add(orig_g["call_id"])
        return None

    if rel_idx is None:
        return None
    return _build_transport_record(
        i=i,
        rel_idx=rel_idx,
        arm=arm,
        best_k=best_k,
        step_g=step_g,
        step_gb=step_gb,
        carry_end=carry_end,
        max_sim_step=max_sim_step,
        obj_pos_g=obj_pos_g,
        obj_pos_ce=obj_pos_ce,
        raw_receipts=raw_receipts,
        control_steps=control_steps,
        get_rigid_map=get_rigid_map,
    )


def analyze_rigid_transports(
    *,
    control_steps: list[dict[str, Any]],
    raw_receipts: list[dict[str, Any]],
    init_rigid: dict[str, list[float]],
    step_rigids: list[dict[str, list[float]]],
    task_no: str,
) -> tuple[bool, set[str], list[dict[str, Any]]]:
    """Analyze rigid-body grasp/carry/transport truth for slip detection and M-5t metrics."""
    rigid_keys = sorted(init_rigid.keys())
    has_rigid_truth = len(rigid_keys) > 0 and task_no != "T8"
    max_sim_step = max(0, len(control_steps) - 1)

    def get_rigid_map(step_num: int) -> dict[str, list[float]]:
        if step_num <= 0 or not step_rigids:
            return init_rigid
        idx_s = min(max(1, int(step_num)), len(step_rigids)) - 1
        return step_rigids[idx_s] or init_rigid

    slip_calls: set[str] = set()
    transports: list[dict[str, Any]] = []
    if not (has_rigid_truth and raw_receipts):
        return has_rigid_truth, slip_calls, transports

    for i, r in enumerate(raw_receipts):
        res = r.get("result") if isinstance(r.get("result"), dict) else {}
        arms_closing = _closing_arms_for_receipt(r, res)
        if not arms_closing:
            continue

        step_g = min(max_sim_step, max(0, int(r.get("sim_step") or 0)))
        step_gb = (
            min(max_sim_step, max(0, int(raw_receipts[i - 1].get("sim_step") or 0))) if i > 0 else 0
        )
        rig_g = get_rigid_map(step_g)
        avail_keys = [k for k in rigid_keys if k in rig_g]
        if not avail_keys:
            continue

        for arm in arms_closing:
            rec = _evaluate_arm_transport(
                i=i,
                r=r,
                res=res,
                arm=arm,
                step_g=step_g,
                step_gb=step_gb,
                max_sim_step=max_sim_step,
                rig_g=rig_g,
                avail_keys=avail_keys,
                step_arms_g=control_steps[step_g]["arms"],
                raw_receipts=raw_receipts,
                control_steps=control_steps,
                get_rigid_map=get_rigid_map,
                slip_calls=slip_calls,
            )
            if rec is not None:
                transports.append(rec)

    return has_rigid_truth, slip_calls, transports
