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
    sr = res.get("stop_reason")
    if sr in ("unreachable", "stalled"):
        return True
    if tool == "locate" and (not locate_receipt_valid(res) or bool(res.get("outline_error"))):
        return True
    arms_res = res.get("arms") if isinstance(res.get("arms"), dict) else {}
    if tool == "grasp":
        check_arms = (
            [a for a in (args.get("arms") or []) if isinstance(a, str)]
            if isinstance(args, dict) and args.get("arms")
            else list(arms_res.keys())
        )
        for arm in check_arms:
            ar = arms_res.get(arm) if isinstance(arms_res.get(arm), dict) else {}
            contact = ar.get("contact")
            if contact is None and isinstance(ar.get("opening_m"), (int, float)):
                contact = float(ar["opening_m"]) > CONTACT_MIN_OPENING_M
            if contact is False:
                return True
    for ar in arms_res.values():
        if isinstance(ar, dict) and ar.get("slip_suspected") is True:
            return True
    return False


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
        pair_rcs = [p for p in receipt["points"] if isinstance(p, dict)]
        pairs_out: list[dict[str, Any]] = []
        valid_3d_pts: list[list[float]] = []
        max_reproj: list[float] = []
        first_sug = None
        first_reason = None
        for p_idx, pr in enumerate(pair_rcs):
            marks = pts[p_idx * 2 : p_idx * 2 + 2]
            p_valid = bool(pr.get("valid"))
            p_pt = (
                pr.get("point")
                if isinstance(pr.get("point"), list) and len(pr["point"]) == 3
                else None
            )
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
                    "marks": marks,
                    "valid": p_valid,
                    "point_3d": p_pt,
                    "reprojection_error_px": rep,
                    "suggestion": pr.get("suggestion"),
                    "reason": pr.get("reason"),
                }
            )
        all_valid = len(pair_rcs) > 0 and all(p["valid"] for p in pairs_out)
        outline = receipt.get("outline") if isinstance(receipt.get("outline"), dict) else None
        primary_pt = (
            outline.get("center")
            if outline and isinstance(outline.get("center"), list) and len(outline["center"]) == 3
            else (valid_3d_pts[0] if valid_3d_pts else None)
        )
        return {
            "turn_index": turn_index,
            "sub_index": sub_index,
            "step": step,
            "points": pts,
            "valid": all_valid,
            "point_3d": primary_pt,
            "points_3d": valid_3d_pts,
            "pairs": pairs_out,
            "outline": outline,
            "outline_error": receipt.get("outline_error"),
            "reprojection_error_px": [round(max(max_reproj), 2)] if max_reproj else None,
            "suggestion": first_sug,
            "reason": first_reason,
        }

    p_valid = bool(receipt.get("valid"))
    p_pt = (
        receipt.get("point")
        if isinstance(receipt.get("point"), list) and len(receipt["point"]) == 3
        else None
    )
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

    def _is_relay_active_tc(tc_item: dict[str, Any]) -> bool:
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

    prog_tc = next((tc for tc in parsed_tcs if _is_relay_active_tc(tc)), None) or next(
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
        return None, None

    current_locate_overlay: dict[str, Any] | None = None
    pcid = prog_tc["id"]
    ptool = prog_tc["name"]
    pargs = prog_tc["args"] if isinstance(prog_tc["args"], dict) else {}
    turn_prog_cids = list(
        dict.fromkeys(
            [
                *(
                    tc["id"]
                    for tc in parsed_tcs
                    if tc["id"] and (tc["name"] in PROGRAM_TOOLS or _is_relay_active_tc(tc))
                ),
                *([pcid] if pcid else []),
            ]
        )
    )
    et_row = exec_turn_by_call.get(pcid) or {}
    outer_rc_row = outer_receipt_by_call.get(pcid) or {}
    shell_info = shell_by_call.get(pcid) or (
        outer_rc_row.get("shell") if isinstance(outer_rc_row.get("shell"), dict) else None
    )
    relay_row = relay_by_call.get(pcid) or {}
    t_resp = et_row.get("tool_response") if isinstance(et_row.get("tool_response"), dict) else {}
    t_err = et_row.get("tool_error") if isinstance(et_row.get("tool_error"), dict) else None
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

    if isinstance(shell_info, dict) and "exit_code" in shell_info:
        ec_val = shell_info["exit_code"]
        exit_class = "no_exit_code" if ec_val is None else ("exit0" if ec_val == 0 else "nonzero")
    elif NO_EXIT_CODE_MARK in combined_out:
        ec_val = None
        exit_class = "no_exit_code"
    elif t_resp.get("exit_code") is not None or receipt.get("exit_code") is not None:
        ec_val = (
            t_resp.get("exit_code")
            if t_resp.get("exit_code") is not None
            else receipt.get("exit_code")
        )
        exit_class = "exit0" if ec_val == 0 else "nonzero"
    elif rc_err_str:
        ec_val = None
        exit_class = "nonzero"
    elif rc_res_str:
        ec_val = 0
        exit_class = "exit0"
    else:
        ec_val = None
        exit_class = "unknown"

    code_body, is_heredoc = extract_program_code(ptool, pargs)
    src_text = "\n".join(
        str(pargs.get(k)) for k in ("command", "code", "path") if isinstance(pargs.get(k), str)
    )
    shipped_match = SHIPPED_SCRIPT_RE.search(src_text)

    relayed_rows = sorted(
        (pair for cid_k in (turn_prog_cids or [pcid]) for pair in origin_by_call.get(cid_k, [])),
        key=lambda item: item[0],
    )
    sub_actions: list[dict[str, Any]] = []
    for sub_idx, (r_idx, r_row) in enumerate(relayed_rows):
        sb_raw, sa_raw, su_raw = receipt_spans[r_idx]
        sb = max(0, min(sb_raw, len(control_steps) - 1))
        sa = max(0, min(sa_raw, len(control_steps) - 1))
        s_tool = str(r_row.get("tool") or "unknown")
        s_args = r_row.get("args") if isinstance(r_row.get("args"), dict) else {}
        s_res = r_row.get("result") if isinstance(r_row.get("result"), dict) else {}
        s_warn = is_action_warn(s_tool, s_args, s_res)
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
                "warn": s_warn,
                "locate_overlay": s_loc_overlay,
            }
        )

    if exec_turns_raw is not None:
        rec_prog_actions: int | None = sum(
            int((exec_turn_by_call.get(cid_k) or {}).get("program_actions") or 0)
            for cid_k in (turn_prog_cids or [pcid])
        )
    else:
        relay_act_vals = [
            int(relay_by_call[cid_k]["actions"])
            for cid_k in (turn_prog_cids or [pcid])
            if cid_k in relay_by_call and isinstance(relay_by_call[cid_k].get("actions"), int)
        ]
        rec_prog_actions = sum(relay_act_vals) if relay_act_vals else None
    refused_map: dict[str, int] = {}
    for cid_k in turn_prog_cids or [pcid]:
        for k, v in ((relay_by_call.get(cid_k) or {}).get("refused") or {}).items():
            if isinstance(v, (int, float)):
                refused_map[str(k)] = refused_map.get(str(k), 0) + int(v)
    ended_ep_any = any(
        bool((relay_by_call.get(cid_k) or {}).get("ended_episode"))
        for cid_k in (turn_prog_cids or [pcid])
    )
    stopped_any = any(
        bool((relay_by_call.get(cid_k) or {}).get("program_stopped"))
        for cid_k in (turn_prog_cids or [pcid])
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
        "relay": {
            "program_actions_recorded": rec_prog_actions,
            "origin_receipts_count": len(sub_actions),
            "consistent": (
                None
                if rec_prog_actions is None or not raw_receipts
                else rec_prog_actions == len(sub_actions)
            ),
            "refused": refused_map,
            "ended_episode": ended_ep_any,
            "program_stopped": stopped_any,
            "elapsed_s": relay_row.get("elapsed_s"),
            "primary_outcome": None,
        },
        "sub_actions": sub_actions,
    }
    return program_info, current_locate_overlay
