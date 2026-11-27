"""Tool call summarization, locate overlays, and receipt indexing."""

from __future__ import annotations

import json
from typing import Any

from .constants import (
    CAM_TO_ROLE,
    CONTACT_MIN_OPENING_M,
    HEREDOC_RE,
    NO_EXIT_CODE_MARK,
)


def program_source_text(args: Any) -> str:
    """Join command, code, and path string arguments from a program tool call."""
    if not isinstance(args, dict):
        return ""
    return "\n".join(
        str(args.get(k)) for k in ("command", "code", "path") if isinstance(args.get(k), str)
    )


def classify_shell_exit(
    shell_info: Any,
    *,
    combined_output: str,
    fallback_exit_code: Any = None,
    error_str: str = "",
    result_str: str = "",
) -> tuple[Any, str]:
    """Classify shell execution status into ``(exit_code, exit_class)``."""
    if isinstance(shell_info, dict) and "exit_code" in shell_info:
        ec_val = shell_info["exit_code"]
        exit_class = "no_exit_code" if ec_val is None else ("exit0" if ec_val == 0 else "nonzero")
        return ec_val, exit_class
    if NO_EXIT_CODE_MARK in combined_output:
        return None, "no_exit_code"
    if fallback_exit_code is not None:
        return fallback_exit_code, ("exit0" if fallback_exit_code == 0 else "nonzero")
    if error_str:
        return None, "nonzero"
    if result_str:
        return 0, "exit0"
    return None, "unknown"


def arm_grasp_no_contact(arm_res: Any) -> bool:
    """True when a grasp arm receipt reports no contact (with ``opening_m`` fallback)."""
    if not isinstance(arm_res, dict):
        return False
    contact = arm_res.get("contact")
    if contact is None and isinstance(arm_res.get("opening_m"), (int, float)):
        contact = float(arm_res["opening_m"]) > CONTACT_MIN_OPENING_M
    return contact is False


def receipt_has_slip_suspected(res: Any) -> bool:
    """True when any arm entry in a receipt flags ``slip_suspected=True``."""
    if not isinstance(res, dict) or not isinstance(res.get("arms"), dict):
        return False
    return any(
        isinstance(ar, dict) and ar.get("slip_suspected") is True for ar in res["arms"].values()
    )


def extract_program_code(tool_name: str, args: Any) -> tuple[str, bool]:
    """Return (display_code, is_heredoc) for bash / run_python calls."""
    if not isinstance(args, dict):
        return "", False
    if tool_name == "bash":
        cmd = str(args.get("command") or "")
        m = HEREDOC_RE.search(cmd)
        if m:
            return m.group(2).strip("\r\n"), True
        return cmd, False
    if tool_name == "run_python":
        return str(args.get("code") or args.get("path") or ""), False
    return "", False


def summarize_tool_call(name: str, args: Any) -> str:
    if not isinstance(args, dict):
        return f"{name}()"
    if name == "observe":
        cams = args.get("cameras")
        return f"observe({','.join(cams) if isinstance(cams, list) else 'all'})"
    if name == "locate":
        pts = args.get("points") or []
        parts = [
            f"{p.get('camera')}({p.get('x')},{p.get('y')})" for p in pts if isinstance(p, dict)
        ]
        return f"locate({' + '.join(parts)})"
    if name == "move":
        prof = args.get("profile", "approach")
        tgts = args.get("targets") or []
        parts = []
        for t in tgts:
            if isinstance(t, dict) and isinstance(t.get("pose"), list) and len(t["pose"]) >= 3:
                p = t["pose"]
                parts.append(f"{t.get('arm')}:[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}]")
        return f"move({prof}; {' '.join(parts)})"
    if name in ("grasp", "release"):
        arms = args.get("arms") or []
        extra = f", open={args['opening_m']}" if "opening_m" in args else ""
        return f"{name}({','.join(map(str, arms))}{extra})"
    if name == "wait":
        return f"wait({args.get('steps')} steps)"
    if name == "finish":
        return f"finish({args.get('status', '')})"
    if name == "bash":
        raw_cmd = str(args.get("command", "")).strip()
        code, is_heredoc = extract_program_code("bash", args)
        if is_heredoc:
            meaningful = [
                ln.strip()
                for ln in code.splitlines()
                if ln.strip() and not ln.strip().startswith(("#", "from robot import", "import "))
            ]
            hint = meaningful[0][:40] if meaningful else "heredoc"
            return f"bash(python <<EOF: {hint})"
        cmd = raw_cmd.splitlines()
        first = cmd[0][:48] if cmd else ""
        return f"bash({first})"
    if name == "run_python":
        code = str(args.get("code") or args.get("path") or "").strip().splitlines()
        first = code[0][:48] if code else ""
        return f"run_python({first})"
    if name in ("read", "edit", "write"):
        fpath = str(args.get("path") or args.get("file_path") or args.get("file") or "")
        return f"{name}({fpath[:52]})"
    return f"{name}({json.dumps(args, ensure_ascii=False)[:56]})"


def locate_receipt_valid(rc: dict[str, Any]) -> bool:
    if not isinstance(rc, dict) or "error" in rc:
        return False
    if isinstance(rc.get("points"), list):
        pts = rc["points"]
        return len(pts) > 0 and all(isinstance(p, dict) and p.get("valid") is True for p in pts)
    return rc.get("valid") is True


def is_action_warn(tool: str, args: dict[str, Any], res: dict[str, Any]) -> bool:
    if not isinstance(res, dict):
        return False
    if res.get("error"):
        return True
    if res.get("stop_reason") in ("unreachable", "stalled"):
        return True
    if tool == "locate" and (not locate_receipt_valid(res) or bool(res.get("outline_error"))):
        return True
    if tool == "grasp":
        arms_res = res.get("arms") if isinstance(res.get("arms"), dict) else {}
        check_arms = (
            [a for a in (args.get("arms") or []) if isinstance(a, str)]
            if isinstance(args, dict) and args.get("arms")
            else list(arms_res.keys())
        )
        if any(arm_grasp_no_contact(arms_res.get(arm)) for arm in check_arms):
            return True
    return receipt_has_slip_suspected(res)


def _valid_point_3d(raw_point: Any) -> list[float] | None:
    return raw_point if isinstance(raw_point, list) and len(raw_point) == 3 else None


def _build_multipair_locate_overlay(
    *,
    turn_index: int,
    step: int,
    pts: list[dict[str, Any]],
    receipt: dict[str, Any],
    locate_points_3d: list[dict[str, Any]],
    sub_index: int | None,
) -> dict[str, Any]:
    pair_rcs = [p for p in receipt["points"] if isinstance(p, dict)]
    pairs_out: list[dict[str, Any]] = []
    valid_3d_pts: list[list[float]] = []
    max_reproj: list[float] = []
    first_sug = None
    first_reason = None

    for p_idx, pr in enumerate(pair_rcs):
        p_valid = bool(pr.get("valid"))
        p_pt = _valid_point_3d(pr.get("point"))
        if p_valid and p_pt is not None:
            valid_3d_pts.append(p_pt)
            locate_points_3d.append(
                {
                    "turn_index": turn_index,
                    "sub_index": sub_index,
                    "pair_index": p_idx,
                    "step": step,
                    "point": p_pt,
                }
            )
        rep = pr.get("reprojection_error_px")
        if isinstance(rep, list):
            max_reproj.extend(float(x) for x in rep if isinstance(x, (int, float)))
        elif isinstance(rep, (int, float)):
            max_reproj.append(float(rep))
        if first_sug is None and isinstance(pr.get("suggestion"), dict):
            first_sug = pr["suggestion"]
        if first_reason is None and pr.get("reason"):
            first_reason = pr["reason"]
        pairs_out.append(
            {
                "pair_index": p_idx,
                "marks": pts[p_idx * 2 : p_idx * 2 + 2],
                "valid": p_valid,
                "point_3d": p_pt,
                "reprojection_error_px": rep,
                "suggestion": pr.get("suggestion"),
                "reason": pr.get("reason"),
            }
        )

    outline = receipt.get("outline") if isinstance(receipt.get("outline"), dict) else None
    outline_center = _valid_point_3d(outline.get("center")) if outline else None
    primary_pt = outline_center or (valid_3d_pts[0] if valid_3d_pts else None)
    return {
        "turn_index": turn_index,
        "sub_index": sub_index,
        "step": step,
        "points": pts,
        "valid": len(pair_rcs) > 0 and all(p["valid"] for p in pairs_out),
        "point_3d": primary_pt,
        "points_3d": valid_3d_pts,
        "pairs": pairs_out,
        "outline": outline,
        "outline_error": receipt.get("outline_error"),
        "reprojection_error_px": [round(max(max_reproj), 2)] if max_reproj else None,
        "suggestion": first_sug,
        "reason": first_reason,
    }


def build_locate_overlay(
    *,
    turn_index: int,
    step: int,
    args: dict[str, Any],
    receipt: dict[str, Any],
    locate_points_3d: list[dict[str, Any]],
    sub_index: int | None = None,
) -> dict[str, Any]:
    raw_pts = args.get("points") if isinstance(args, dict) else None
    pts = [p for p in (raw_pts or []) if isinstance(p, dict)]
    if isinstance(receipt.get("points"), list):
        return _build_multipair_locate_overlay(
            turn_index=turn_index,
            step=step,
            pts=pts,
            receipt=receipt,
            locate_points_3d=locate_points_3d,
            sub_index=sub_index,
        )

    p_valid = bool(receipt.get("valid"))
    p_pt = _valid_point_3d(receipt.get("point"))
    if p_valid and p_pt is not None:
        locate_points_3d.append(
            {
                "turn_index": turn_index,
                "sub_index": sub_index,
                "pair_index": 0,
                "step": step,
                "point": p_pt,
            }
        )
    return {
        "turn_index": turn_index,
        "sub_index": sub_index,
        "step": step,
        "points": pts,
        "valid": p_valid,
        "point_3d": p_pt,
        "points_3d": [p_pt] if (p_valid and p_pt is not None) else [],
        "pairs": None,
        "outline": None,
        "outline_error": receipt.get("outline_error"),
        "reprojection_error_px": receipt.get("reprojection_error_px"),
        "suggestion": receipt.get("suggestion"),
        "reason": receipt.get("reason"),
    }


def index_receipts(
    raw_receipts: list[dict[str, Any]],
) -> tuple[
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, dict[str, Any]]]],
    dict[str, dict[str, Any]],
]:
    """Compute (step_before, step_after, steps_used) spans and lookup maps for receipts."""
    receipt_spans: list[tuple[int, int, int]] = []
    origin_by_call: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    outer_receipt_by_call: dict[str, dict[str, Any]] = {}
    for r_idx, r_row in enumerate(raw_receipts):
        r_after = max(0, int(r_row.get("sim_step") or 0))
        r_res = r_row.get("result") if isinstance(r_row.get("result"), dict) else {}
        if r_res.get("steps_used") is not None:
            r_used = max(0, int(r_res["steps_used"]))
            r_before = max(0, r_after - r_used)
        else:
            prev_sim = int(raw_receipts[r_idx - 1].get("sim_step") or 0) if r_idx > 0 else 0
            r_before = min(r_after, max(0, prev_sim))
            r_used = max(0, r_after - r_before)
        receipt_spans.append((r_before, r_after, r_used))
        orig = r_row.get("origin") if isinstance(r_row.get("origin"), dict) else None
        if orig is not None and isinstance(orig.get("call_id"), str):
            origin_by_call.setdefault(orig["call_id"], []).append((r_idx, r_row))
        elif isinstance(r_row.get("call_id"), str):
            outer_receipt_by_call[r_row["call_id"]] = r_row
    return receipt_spans, origin_by_call, outer_receipt_by_call


def parse_turn_tool_calls(raw_tcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize raw assistant tool_calls into ``{id, name, args, summary}`` dicts."""
    parsed_tcs: list[dict[str, Any]] = []
    for tc in raw_tcs:
        fn = tc.get("function") or {}
        name = fn.get("name") or tc.get("name") or "unknown"
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except ValueError:
                args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        parsed_tcs.append(
            {
                "id": tc.get("id", ""),
                "name": name,
                "args": args,
                "summary": summarize_tool_call(name, args),
            }
        )
    return parsed_tcs


def parse_turn_receipt(obs_str: Any) -> dict[str, Any]:
    """Parse a turn's environment observation string as a JSON receipt dict."""
    if not isinstance(obs_str, str) or not obs_str.strip():
        return {}
    try:
        parsed_obs = json.loads(obs_str)
        return parsed_obs if isinstance(parsed_obs, dict) else {}
    except ValueError:
        return {"_text": obs_str}


def resolve_returned_cameras(
    *,
    turn_index: int,
    step_after: int,
    primary_tool: str | None,
    primary_args: dict[str, Any],
    primary_call_id: str,
    receipt: dict[str, Any],
    env_trans: dict[str, Any],
    program_info: dict[str, Any] | None,
    origin_by_call: dict[str, list[tuple[int, dict[str, Any]]]],
    locate_points_3d: list[dict[str, Any]],
    current_locate_overlay: dict[str, Any] | None,
) -> tuple[list[str], dict[str, Any] | None]:
    """Determine cameras returned to the planner for one turn and update locate overlay."""
    returned_cameras: list[str] = []
    if primary_tool == "observe" and receipt.get("executed") is not False:
        req_cams = primary_args.get("cameras")
        returned_cameras = (
            [c for c in req_cams if c in CAM_TO_ROLE]
            if isinstance(req_cams, list) and req_cams
            else ["head", "left_wrist", "right_wrist"]
        )
    elif primary_tool == "locate" and "error" not in receipt:
        pts = primary_args.get("points") or []
        returned_cameras = list(
            dict.fromkeys(
                p["camera"] for p in pts if isinstance(p, dict) and p.get("camera") in CAM_TO_ROLE
            )
        )
        current_locate_overlay = build_locate_overlay(
            turn_index=turn_index,
            step=step_after,
            args=primary_args,
            receipt=receipt,
            locate_points_3d=locate_points_3d,
        )
    elif primary_tool == "move":
        arms = [
            tgt.get("arm")
            for tgt in (primary_args.get("targets") or [])
            if isinstance(tgt, dict) and tgt.get("arm") in ("left", "right")
        ]
        returned_cameras = ["head", *[f"{a}_wrist" for a in ("left", "right") if a in arms]]
    elif primary_tool in ("grasp", "release") and "error" not in receipt:
        arms = [a for a in (primary_args.get("arms") or []) if a in ("left", "right")]
        returned_cameras = ["head", *[f"{a}_wrist" for a in ("left", "right") if a in arms]]
    elif primary_tool == "wait":
        returned_cameras = ["head"]
    elif primary_tool == "pick_and_place":
        arm = primary_args.get("arm")
        returned_cameras = ["head", f"{arm}_wrist"] if arm in ("left", "right") else ["head"]
    elif primary_tool == "vla_act":
        returned_cameras = ["head", "left_wrist", "right_wrist"]

    if program_info is not None:
        acted_any = (program_info["relay"]["program_actions_recorded"] or 0) > 0 or bool(
            program_info["sub_actions"]
        )
        if acted_any and not env_trans.get("done") and not program_info["relay"]["ended_episode"]:
            returned_cameras = ["head", "left_wrist", "right_wrist"]
    elif primary_call_id and primary_call_id in origin_by_call and not env_trans.get("done"):
        returned_cameras = ["head", "left_wrist", "right_wrist"]

    return returned_cameras, current_locate_overlay
