"""Program / bash turn metadata and relayed robot sub-action parsing."""

from __future__ import annotations

from typing import Any

from .actions import (
    build_locate_overlay,
    classify_shell_exit,
    extract_program_code,
    is_action_warn,
    program_source_text,
    summarize_tool_call,
)
from .constants import PROGRAM_TOOLS, SHIPPED_SCRIPT_RE, TRACEBACK_MARK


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
