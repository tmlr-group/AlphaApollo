"""Tool call summarization, locate overlays, receipt indexing, and program turn parsing."""

from __future__ import annotations

import json
from typing import Any

from .constants import (
    CONTACT_MIN_OPENING_M,
    HEREDOC_RE,
    NO_EXIT_CODE_MARK,
    PROGRAM_TOOLS,
    SHIPPED_SCRIPT_RE,
    TRACEBACK_MARK,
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


def _select_turn_program_calls(
    parsed_tcs: list[dict[str, Any]],
    origin_by_call: dict[str, list[tuple[int, dict[str, Any]]]],
    relay_by_call: dict[str, dict[str, Any]],
    exec_turn_by_call: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[str]]:
    def _is_relay_active(tc_item: dict[str, Any]) -> bool:
        cid_i = tc_item.get("id") or ""
        if not cid_i:
            return False
        rc_i = relay_by_call.get(cid_i) or {}
        return (
            cid_i in origin_by_call
            or int(rc_i.get("actions") or 0) > 0
            or bool(rc_i.get("refused"))
            or (
                cid_i in exec_turn_by_call
                and (exec_turn_by_call[cid_i].get("program_actions") or 0) > 0
            )
        )

    prog_tc = next((tc for tc in parsed_tcs if _is_relay_active(tc)), None) or next(
        (
            tc
            for tc in parsed_tcs
            if tc["name"] in PROGRAM_TOOLS
            or (
                tc["id"] in exec_turn_by_call
                and exec_turn_by_call[tc["id"]].get("program_actions") is not None
            )
        ),
        None,
    )
    if prog_tc is None:
        return None, []

    pcid = prog_tc["id"]
    turn_prog_cids = list(
        dict.fromkeys(
            [
                *(
                    tc["id"]
                    for tc in parsed_tcs
                    if tc["id"] and (tc["name"] in PROGRAM_TOOLS or _is_relay_active(tc))
                ),
                *([pcid] if pcid else []),
            ]
        )
    )
    return prog_tc, turn_prog_cids


def _extract_program_output(
    t_resp: dict[str, Any], receipt: dict[str, Any], obs_str: Any
) -> tuple[str, str, str, str, str]:
    rc_res_str = receipt.get("result") if isinstance(receipt.get("result"), str) else ""
    rc_err_str = receipt.get("error") if isinstance(receipt.get("error"), str) else ""
    stdout_txt = str(
        t_resp.get("stdout")
        or receipt.get("stdout")
        or receipt.get("output")
        or receipt.get("content")
        or rc_res_str
        or receipt.get("_text")
        or ""
    )
    stderr_txt = str(t_resp.get("stderr") or receipt.get("stderr") or rc_err_str or "")
    combined_out = f"{stdout_txt}\n{stderr_txt}".strip()
    if not combined_out and isinstance(obs_str, str) and not receipt:
        combined_out = obs_str
    return stdout_txt, stderr_txt, combined_out, rc_res_str, rc_err_str


def _build_program_sub_actions(
    *,
    turn_index: int,
    pcid: str,
    relayed_rows: list[tuple[int, dict[str, Any]]],
    control_steps: list[dict[str, Any]],
    receipt_spans: list[tuple[int, int, int]],
    locate_points_3d: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    sub_actions: list[dict[str, Any]] = []
    current_locate_overlay: dict[str, Any] | None = None
    for sub_idx, (r_idx, r_row) in enumerate(relayed_rows):
        sb_raw, sa_raw, su_raw = receipt_spans[r_idx]
        sb = max(0, min(sb_raw, len(control_steps) - 1))
        sa = max(0, min(sa_raw, len(control_steps) - 1))
        s_tool = str(r_row.get("tool") or "unknown")
        s_args = r_row.get("args") if isinstance(r_row.get("args"), dict) else {}
        s_res = r_row.get("result") if isinstance(r_row.get("result"), dict) else {}
        s_loc_overlay = None
        if s_tool == "locate" and "error" not in s_res:
            s_loc_overlay = build_locate_overlay(
                turn_index=turn_index,
                step=sa,
                args=s_args,
                receipt=s_res,
                locate_points_3d=locate_points_3d,
                sub_index=sub_idx,
            )
            current_locate_overlay = s_loc_overlay
        for s_step in range(sb + 1, sa + 1):
            if 0 <= s_step < len(control_steps):
                control_steps[s_step]["sub_action_index"] = sub_idx
                control_steps[s_step]["sub_action_tool"] = s_tool
        sub_actions.append(
            {
                "sub_index": sub_idx,
                "seq": r_row.get("seq"),
                "call_id": r_row.get("call_id") or f"{pcid}.r{sub_idx + 1}",
                "tool": s_tool,
                "args": s_args,
                "summary": summarize_tool_call(s_tool, s_args),
                "result": s_res,
                "step_before": sb,
                "step_after": sa,
                "steps_used": su_raw,
                "warn": is_action_warn(s_tool, s_args, s_res),
                "locate_overlay": s_loc_overlay,
            }
        )
    return sub_actions, current_locate_overlay


def _build_relay_summary(
    *,
    cids: list[str],
    relay_row: dict[str, Any],
    exec_turns_raw: list[Any] | None,
    exec_turn_by_call: dict[str, dict[str, Any]],
    relay_by_call: dict[str, dict[str, Any]],
    raw_receipts: list[dict[str, Any]],
    sub_actions_count: int,
) -> dict[str, Any]:
    if exec_turns_raw is not None:
        rec_prog_actions: int | None = sum(
            int((exec_turn_by_call.get(cid_k) or {}).get("program_actions") or 0) for cid_k in cids
        )
    else:
        relay_act_vals = [
            int(relay_by_call[cid_k]["actions"])
            for cid_k in cids
            if cid_k in relay_by_call and isinstance(relay_by_call[cid_k].get("actions"), int)
        ]
        rec_prog_actions = sum(relay_act_vals) if relay_act_vals else None

    refused_map: dict[str, int] = {}
    for cid_k in cids:
        for k, v in ((relay_by_call.get(cid_k) or {}).get("refused") or {}).items():
            if isinstance(v, (int, float)):
                refused_map[str(k)] = refused_map.get(str(k), 0) + int(v)

    return {
        "program_actions_recorded": rec_prog_actions,
        "origin_receipts_count": sub_actions_count,
        "consistent": (
            None
            if rec_prog_actions is None or not raw_receipts
            else rec_prog_actions == sub_actions_count
        ),
        "refused": refused_map,
        "ended_episode": any(
            bool((relay_by_call.get(cid_k) or {}).get("ended_episode")) for cid_k in cids
        ),
        "program_stopped": any(
            bool((relay_by_call.get(cid_k) or {}).get("program_stopped")) for cid_k in cids
        ),
        "elapsed_s": relay_row.get("elapsed_s"),
        "primary_outcome": None,
    }


def parse_turn_program(
    *,
    turn_index: int,
    parsed_tcs: list[dict[str, Any]],
    receipt: dict[str, Any],
    obs_str: Any,
    control_steps: list[dict[str, Any]],
    raw_receipts: list[dict[str, Any]],
    receipt_spans: list[tuple[int, int, int]],
    origin_by_call: dict[str, list[tuple[int, dict[str, Any]]]],
    outer_receipt_by_call: dict[str, dict[str, Any]],
    exec_turns_raw: list[Any] | None,
    exec_turn_by_call: dict[str, dict[str, Any]],
    shell_by_call: dict[str, dict[str, Any]],
    relay_by_call: dict[str, dict[str, Any]],
    locate_points_3d: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract program / bash execution metadata and relayed robot sub-actions for one turn."""
    prog_tc, turn_prog_cids = _select_turn_program_calls(
        parsed_tcs, origin_by_call, relay_by_call, exec_turn_by_call
    )
    if prog_tc is None:
        return None, None

    pcid = prog_tc["id"]
    ptool = prog_tc["name"]
    pargs = prog_tc["args"] if isinstance(prog_tc["args"], dict) else {}
    cids = turn_prog_cids or [pcid]

    et_row = exec_turn_by_call.get(pcid) or {}
    outer_rc_row = outer_receipt_by_call.get(pcid) or {}
    shell_info = shell_by_call.get(pcid) or (
        outer_rc_row.get("shell") if isinstance(outer_rc_row.get("shell"), dict) else None
    )
    relay_row = relay_by_call.get(pcid) or {}
    t_resp = et_row.get("tool_response") if isinstance(et_row.get("tool_response"), dict) else {}
    t_err = et_row.get("tool_error") if isinstance(et_row.get("tool_error"), dict) else None

    stdout_txt, stderr_txt, combined_out, rc_res_str, rc_err_str = _extract_program_output(
        t_resp, receipt, obs_str
    )
    fallback_ec = (
        t_resp.get("exit_code") if t_resp.get("exit_code") is not None else receipt.get("exit_code")
    )
    ec_val, exit_class = classify_shell_exit(
        shell_info,
        combined_output=combined_out,
        fallback_exit_code=fallback_ec,
        error_str=rc_err_str,
        result_str=rc_res_str,
    )

    code_body, is_heredoc = extract_program_code(ptool, pargs)
    shipped_match = SHIPPED_SCRIPT_RE.search(program_source_text(pargs))
    relayed_rows = sorted(
        (pair for cid_k in cids for pair in origin_by_call.get(cid_k, [])),
        key=lambda item: item[0],
    )
    sub_actions, current_locate_overlay = _build_program_sub_actions(
        turn_index=turn_index,
        pcid=pcid,
        relayed_rows=relayed_rows,
        control_steps=control_steps,
        receipt_spans=receipt_spans,
        locate_points_3d=locate_points_3d,
    )
    relay_summary = _build_relay_summary(
        cids=cids,
        relay_row=relay_row,
        exec_turns_raw=exec_turns_raw,
        exec_turn_by_call=exec_turn_by_call,
        relay_by_call=relay_by_call,
        raw_receipts=raw_receipts,
        sub_actions_count=len(sub_actions),
    )

    program_info = {
        "call_id": pcid,
        "tool": ptool,
        "code": code_body,
        "raw_command": str(pargs.get("command") or pargs.get("code") or ""),
        "is_heredoc": is_heredoc,
        "shipped_script": shipped_match.group(0) if shipped_match else None,
        "stdout": stdout_txt,
        "stderr": stderr_txt,
        "tool_error": t_err,
        "shell": {
            "exit_code": ec_val,
            "exit_class": exit_class,
            "duration_s": (shell_info or {}).get("duration_s"),
            "timed_out": bool((shell_info or {}).get("timed_out")),
            "container_restarted": bool((shell_info or {}).get("container_restarted")),
            "runner_error": (shell_info or {}).get("runner_error"),
            "limit_exceeded": (shell_info or {}).get("limit_exceeded"),
            "traceback": TRACEBACK_MARK in combined_out,
        },
        "relay": relay_summary,
        "sub_actions": sub_actions,
    }
    return program_info, current_locate_overlay
