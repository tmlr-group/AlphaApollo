"""Programmatic control and relay telemetry metrics (P_consistency, S-0..S-3, M-5t)."""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Any

from .actions import (
    arm_grasp_no_contact,
    classify_shell_exit,
    program_source_text,
    receipt_has_slip_suspected,
)
from .constants import (
    FINAL_REFUSAL_CODES,
    MOTION_TOOLS,
    PROGRAM_TOOLS,
    S2_CLASSES,
    SENSING_TOOLS,
    SHIPPED_SCRIPT_RE,
    TRACEBACK_MARK,
    safe_mean,
    safe_median,
)
from .kinematics import analyze_rigid_transports

_SKILL_MD_RE = re.compile(r"(?:^|/)SKILL\.md$")


def _grasp_no_contact_receipt(r_row: dict[str, Any]) -> bool:
    res = r_row.get("result") if isinstance(r_row.get("result"), dict) else {}
    if r_row.get("tool") != "grasp" or not res.get("executed"):
        return False
    r_args = r_row.get("args") if isinstance(r_row.get("args"), dict) else {}
    arms_res = res.get("arms") if isinstance(res.get("arms"), dict) else {}
    return any(arm_grasp_no_contact(arms_res.get(arm)) for arm in (r_args.get("arms") or []))


def _index_turns_by_call(turns: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    turn_by_call: dict[str, dict[str, Any]] = {}
    for t in turns:
        for tc in t.get("tool_calls") or []:
            cid = tc.get("id")
            if isinstance(cid, str) and cid:
                turn_by_call[cid] = t
    return turn_by_call


def _collect_outer_program_calls(
    *,
    turns: list[dict[str, Any]],
    raw_receipts: list[dict[str, Any]],
    exec_turns: list[Any] | None,
    turn_by_call: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    outer: list[dict[str, Any]] = []
    if exec_turns is not None:
        for et in exec_turns:
            if not isinstance(et, dict):
                continue
            req = et.get("request") or {}
            tid = req.get("tool_id")
            if tid in PROGRAM_TOOLS or et.get("program_actions") is not None:
                cid = req.get("call_id")
                t_match = turn_by_call.get(cid) if isinstance(cid, str) else None
                outer.append(
                    {
                        "call_id": cid,
                        "turn": t_match["index"] if t_match else None,
                        "tool": tid,
                        "arguments": req.get("arguments"),
                        "program_actions": int(et.get("program_actions") or 0),
                        "response": et.get("tool_response") or {},
                        "tool_error": bool(et.get("tool_error")),
                    }
                )
        return outer

    if raw_receipts:
        for r in raw_receipts:
            if r.get("tool") in PROGRAM_TOOLS:
                cid = r.get("call_id")
                t_match = turn_by_call.get(cid) if isinstance(cid, str) else None
                r_res_dict = r.get("result") if isinstance(r.get("result"), dict) else {}
                outer.append(
                    {
                        "call_id": cid,
                        "turn": t_match["index"] if t_match else None,
                        "tool": r.get("tool"),
                        "arguments": r.get("args"),
                        "program_actions": None,
                        "response": r_res_dict
                        or ((t_match.get("receipt") or {}) if t_match else {}),
                        "tool_error": bool(r_res_dict.get("error")),
                        "shell": r.get("shell"),
                    }
                )
        return outer

    for t in turns:
        for tc in t.get("tool_calls") or []:
            if tc.get("name") in PROGRAM_TOOLS:
                outer.append(
                    {
                        "call_id": tc.get("id"),
                        "turn": t["index"],
                        "tool": tc.get("name"),
                        "arguments": tc.get("args"),
                        "program_actions": None,
                        "response": t.get("receipt") or {},
                        "tool_error": bool((t.get("receipt") or {}).get("error")),
                    }
                )
    return outer


def _index_origin_receipts(
    raw_receipts: list[dict[str, Any]],
) -> tuple[list[int], dict[str, list[int]]]:
    origin_indices: list[int] = []
    origin_by_call: dict[str, list[int]] = {}
    for i, r in enumerate(raw_receipts):
        orig = r.get("origin")
        if isinstance(orig, dict):
            origin_indices.append(i)
            cid = orig.get("call_id")
            if isinstance(cid, str):
                origin_by_call.setdefault(cid, []).append(i)
    return origin_indices, origin_by_call


def _check_program_consistency(
    *,
    outer: list[dict[str, Any]],
    exec_turns: list[Any] | None,
    raw_receipts: list[dict[str, Any]],
    origin_indices: list[int],
    origin_by_call: dict[str, list[int]],
    turn_by_call: dict[str, dict[str, Any]],
) -> tuple[int | None, str, list[dict[str, Any]]]:
    recorded = (
        sum(int(o["program_actions"] or 0) for o in outer) if exec_turns is not None else None
    )
    if exec_turns is None or not raw_receipts:
        return recorded, "unchecked", []

    consistency = "ok" if recorded == len(origin_indices) else "INCONSISTENT"
    inconsistent_calls: list[dict[str, Any]] = []
    per_call = {o["call_id"]: int(o["program_actions"] or 0) for o in outer if o["call_id"]}
    for cid in sorted({*per_call, *origin_by_call}, key=str):
        if per_call.get(cid, 0) != len(origin_by_call.get(cid, [])):
            t_match = turn_by_call.get(cid)
            inconsistent_calls.append(
                {
                    "call_id": cid,
                    "turn": t_match["index"] if t_match else None,
                    "program_actions": per_call.get(cid, 0),
                    "origin_receipts": len(origin_by_call.get(cid, [])),
                }
            )
    return recorded, consistency, inconsistent_calls


def _compute_program_share(
    target_tools: tuple[str, ...],
    raw_receipts: list[dict[str, Any]],
    receipt_spans: list[tuple[int, int, int]],
    turns: list[dict[str, Any]],
) -> dict[str, Any]:
    n = prog_n = steps_sum = prog_steps = 0
    if raw_receipts:
        for i, r in enumerate(raw_receipts):
            if r.get("tool") not in target_tools:
                continue
            s_used = receipt_spans[i][2] if i < len(receipt_spans) else 0
            n += 1
            steps_sum += s_used
            if isinstance(r.get("origin"), dict):
                prog_n += 1
                prog_steps += s_used
    else:
        for t in turns:
            if t["primary_tool"] in target_tools and "error" not in (t.get("receipt") or {}):
                n += 1
                steps_sum += int(t.get("steps_used") or 0)
    return {
        "n": n,
        "program_n": prog_n,
        "call_share": round(prog_n / n, 4) if n > 0 else None,
        "steps": steps_sum,
        "program_steps": prog_steps,
        "step_share": round(prog_steps / steps_sum, 4) if steps_sum > 0 else None,
    }


def _compute_s3_summary(
    *,
    outer: list[dict[str, Any]],
    exec_turns: list[Any] | None,
    raw_receipts: list[dict[str, Any]],
    origin_by_call: dict[str, list[int]],
) -> dict[str, Any]:
    if exec_turns is not None:
        acted = [o for o in outer if (o["program_actions"] or 0) >= 1]
    else:
        acted = [
            {"call_id": c, "program_actions": len(ix)} for c, ix in origin_by_call.items() if ix
        ]
    s3_all = [float(o["program_actions"]) for o in acted]
    s3_phys = [
        float(
            sum(
                1
                for i in origin_by_call.get(str(o["call_id"]), [])
                if raw_receipts[i].get("tool") in MOTION_TOOLS
            )
        )
        for o in acted
    ]
    return {
        "acted_calls": len(s3_all),
        "mean_actions": round(safe_mean(s3_all), 2) if s3_all else None,
        "median_actions": round(safe_median(s3_all), 2) if s3_all else None,
        "max_actions": int(max(s3_all)) if s3_all else None,
        "mean_physical_actions": round(safe_mean(s3_phys), 2) if s3_phys else None,
    }


def _detect_skill_md_read_via_tool(
    exec_turns: list[Any] | None, turns: list[dict[str, Any]]
) -> bool:
    if exec_turns is not None:
        for et in exec_turns:
            req = (et.get("request") or {}) if isinstance(et, dict) else {}
            args = req.get("arguments") if isinstance(req.get("arguments"), dict) else {}
            if req.get("tool_id") == "read" and _SKILL_MD_RE.search(str(args.get("path", ""))):
                return True
        return False
    for t in turns:
        for tc in t.get("tool_calls") or []:
            args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            p_str = str(args.get("path") or args.get("file_path") or args.get("file") or "")
            if tc.get("name") == "read" and _SKILL_MD_RE.search(p_str):
                return True
    return False


def _build_s0_summary(
    *,
    outer: list[dict[str, Any]],
    exec_turns: list[Any] | None,
    turns: list[dict[str, Any]],
    shell_by_call: dict[str, Any],
    origin_by_call: dict[str, list[int]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    read_via_tool = _detect_skill_md_read_via_tool(exec_turns, turns)
    read_via_shell = False
    attempts: list[dict[str, Any]] = []

    for o in outer:
        cid = o["call_id"]
        shell = (shell_by_call.get(cid) if isinstance(cid, str) else None) or o.get("shell")
        resp = o["response"] if isinstance(o["response"], dict) else {}
        res_str = resp.get("result") if isinstance(resp.get("result"), str) else ""
        err_str = resp.get("error") if isinstance(resp.get("error"), str) else ""
        text = "\n".join(
            part
            for part in (
                str(resp.get("stdout") or ""),
                str(resp.get("stderr") or ""),
                res_str,
                err_str,
            )
            if part
        )
        _, cls_name = classify_shell_exit(
            shell,
            combined_output=text,
            fallback_exit_code=resp.get("exit_code"),
            error_str=err_str,
            result_str=res_str,
        )
        src = program_source_text(o["arguments"])
        if "SKILL.md" in src:
            read_via_shell = True
        acted_cnt = (
            len(origin_by_call.get(str(cid), []))
            if o["program_actions"] is None
            else int(o["program_actions"] or 0)
        )
        attempts.append(
            {
                "call_id": cid,
                "turn": o.get("turn"),
                "tool": o["tool"],
                "exit_class": cls_name,
                "traceback": TRACEBACK_MARK in text,
                "tool_error": bool(o.get("tool_error")),
                "timed_out": bool(isinstance(shell, dict) and shell.get("timed_out")),
                "runner_error": shell.get("runner_error") if isinstance(shell, dict) else None,
                "shipped_script": bool(SHIPPED_SCRIPT_RE.search(src)),
                "acted": acted_cnt >= 1,
            }
        )

    exit_counts = {"exit0": 0, "nonzero": 0, "no_exit_code": 0, "unknown": 0}
    for a in attempts:
        ec_k = a["exit_class"] if a["exit_class"] in exit_counts else "unknown"
        exit_counts[ec_k] += 1

    att_by_call = {a["call_id"]: a for a in attempts if a.get("call_id")}
    s0 = {
        "attempts": len(attempts),
        "acted_calls": sum(1 for a in attempts if a["acted"]),
        "exit_counts": exit_counts,
        "traceback_calls": sum(1 for a in attempts if a["traceback"]),
        "timed_out_calls": sum(1 for a in attempts if a["timed_out"]),
        "runner_error_calls": sum(1 for a in attempts if a.get("runner_error")),
        "shipped_script_calls": sum(1 for a in attempts if a["shipped_script"]),
        "read_skill_md": bool(read_via_tool or read_via_shell),
        "read_skill_md_via_read_tool": read_via_tool,
        "read_skill_md_via_shell": read_via_shell,
        "calls": attempts,
    }
    return s0, att_by_call


def _classify_s2_outcomes(
    *,
    relay_by_call: dict[str, dict[str, Any]],
    origin_by_call: dict[str, list[int]],
    att_by_call: dict[str, dict[str, Any]],
    raw_receipts: list[dict[str, Any]],
    slip_calls: set[str],
    turn_by_call: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    relay_source: OrderedDict[str, dict[str, Any]] = OrderedDict(relay_by_call.items())
    for cid, ix_list in origin_by_call.items():
        if cid not in relay_source and ix_list:
            relay_source[cid] = {"call_id": cid, "actions": len(ix_list), "refused": {}}

    s2_calls: list[dict[str, Any]] = []
    s2_counts: dict[str, int] = {k: 0 for k in S2_CLASSES}
    refusal_totals: dict[str, int] = {}

    for cid, rc_entry in relay_source.items():
        refused = {
            str(k): int(v)
            for k, v in (rc_entry.get("refused") or {}).items()
            if isinstance(v, (int, float))
        }
        actions_cnt = int(rc_entry.get("actions") or 0)
        if actions_cnt == 0 and not refused:
            continue

        att = att_by_call.get(cid) or {}
        ix_list = origin_by_call.get(cid, [])
        no_contact = any(_grasp_no_contact_receipt(raw_receipts[i]) for i in ix_list)
        slip_gripwatch = any(
            receipt_has_slip_suspected(raw_receipts[i].get("result")) for i in ix_list
        )
        slip = cid in slip_calls
        final_ref = next((c for c in FINAL_REFUSAL_CODES if c in refused), None)
        if final_ref is not None:
            primary = f"refused_{final_ref}"
        elif rc_entry.get("ended_episode"):
            primary = "ended_episode"
        elif (
            att.get("exit_class") in ("nonzero", "no_exit_code")
            or att.get("traceback")
            or att.get("tool_error")
        ):
            primary = "error"
        elif no_contact:
            primary = "grasp_no_contact"
        elif slip:
            primary = "slip"
        else:
            primary = "completed"

        s2_counts[primary] = s2_counts.get(primary, 0) + 1
        for r_code, r_cnt in refused.items():
            refusal_totals[r_code] = refusal_totals.get(r_code, 0) + r_cnt

        t_match = turn_by_call.get(cid)
        t_idx = t_match["index"] if t_match else None
        if t_match and isinstance(t_match.get("program"), dict):
            t_match["program"]["relay"]["primary_outcome"] = primary
            t_match["program"]["relay"]["grasp_no_contact"] = no_contact
            t_match["program"]["relay"]["slip"] = slip
            t_match["program"]["relay"]["slip_suspected"] = slip_gripwatch

        s2_calls.append(
            {
                "call_id": cid,
                "turn": t_idx,
                "actions": actions_cnt,
                "primary": primary,
                "grasp_no_contact": no_contact,
                "slip": slip,
                "slip_suspected": slip_gripwatch,
                "program_stopped": bool(rc_entry.get("program_stopped")),
                "refused": refused,
            }
        )

    return {
        "total_acting_or_refused": len(s2_calls),
        "counts": {k: v for k, v in s2_counts.items() if v > 0},
        "refusal_codes": refusal_totals,
        "calls": s2_calls,
    }


def _summarize_m5t(has_rigid_truth: bool, transports: list[dict[str, Any]]) -> dict[str, Any]:
    m5t_vals = [float(x["turns"]) for x in transports]
    m5c_vals = [float(x["calls"]) for x in transports]
    m5s_vals = [float(x["steps"]) for x in transports]
    return {
        "has_rigid_truth": has_rigid_truth,
        "transports_n": len(transports),
        "program_transports_n": sum(1 for x in transports if x["used_program"]),
        "mean_turns": round(safe_mean(m5t_vals), 2) if m5t_vals else None,
        "median_turns": round(safe_median(m5t_vals), 2) if m5t_vals else None,
        "mean_calls": round(safe_mean(m5c_vals), 2) if m5c_vals else None,
        "mean_steps": round(safe_mean(m5s_vals), 1) if m5s_vals else None,
        "transports": transports,
    }


def compute_program_metrics(
    *,
    turns: list[dict[str, Any]],
    control_steps: list[dict[str, Any]],
    raw_receipts: list[dict[str, Any]],
    receipt_spans: list[tuple[int, int, int]],
    rob_exec: dict[str, Any],
    init_rigid: dict[str, list[float]],
    step_rigids: list[dict[str, list[float]]],
    task_no: str,
) -> dict[str, Any]:
    """Compute program consistency, S-0..S-3, and rigid-body M-5t telemetry."""
    exec_turns = rob_exec.get("turns") if isinstance(rob_exec.get("turns"), list) else None
    ws_calls = (rob_exec.get("workspace") or {}).get("calls") or []
    relay_calls = (rob_exec.get("robot_relay") or {}).get("calls") or []
    shell_by_call = {
        c.get("call_id"): c.get("shell")
        for c in ws_calls
        if isinstance(c, dict) and isinstance(c.get("call_id"), str)
    }
    relay_by_call = {
        c.get("call_id"): c
        for c in relay_calls
        if isinstance(c, dict) and isinstance(c.get("call_id"), str)
    }
    turn_by_call = _index_turns_by_call(turns)

    outer = _collect_outer_program_calls(
        turns=turns,
        raw_receipts=raw_receipts,
        exec_turns=exec_turns,
        turn_by_call=turn_by_call,
    )
    origin_indices, origin_by_call = _index_origin_receipts(raw_receipts)
    recorded, consistency, inconsistent_calls = _check_program_consistency(
        outer=outer,
        exec_turns=exec_turns,
        raw_receipts=raw_receipts,
        origin_indices=origin_indices,
        origin_by_call=origin_by_call,
        turn_by_call=turn_by_call,
    )

    s1a = _compute_program_share(MOTION_TOOLS, raw_receipts, receipt_spans, turns)
    s1b = _compute_program_share(MOTION_TOOLS + SENSING_TOOLS, raw_receipts, receipt_spans, turns)
    s3 = _compute_s3_summary(
        outer=outer,
        exec_turns=exec_turns,
        raw_receipts=raw_receipts,
        origin_by_call=origin_by_call,
    )
    s0, att_by_call = _build_s0_summary(
        outer=outer,
        exec_turns=exec_turns,
        turns=turns,
        shell_by_call=shell_by_call,
        origin_by_call=origin_by_call,
    )

    has_rigid_truth, slip_calls, transports = analyze_rigid_transports(
        control_steps=control_steps,
        raw_receipts=raw_receipts,
        init_rigid=init_rigid,
        step_rigids=step_rigids,
        task_no=task_no,
    )
    s2 = _classify_s2_outcomes(
        relay_by_call=relay_by_call,
        origin_by_call=origin_by_call,
        att_by_call=att_by_call,
        raw_receipts=raw_receipts,
        slip_calls=slip_calls,
        turn_by_call=turn_by_call,
    )

    return {
        "has_programs": bool(outer or origin_indices or s2["calls"]),
        "consistency": consistency,
        "origin_receipts": len(origin_indices),
        "program_actions_recorded": recorded,
        "inconsistent_calls": inconsistent_calls,
        "s0": s0,
        "s1a": s1a,
        "s1b": s1b,
        "s2": s2,
        "s3": s3,
        "m5t": _summarize_m5t(has_rigid_truth, transports),
    }
