"""Episode turn/step timeline parsing and ``/api/episode`` payload assembly."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .actions import (
    build_locate_overlay,
    index_receipts,
    parse_turn_program,
    summarize_tool_call,
)
from .constants import CAM_TO_ROLE
from .diagnostics import compute_diagnostics
from .kinematics import build_step_entry
from .loaders import (
    index_robotics_execution,
    load_episode_json,
    load_native_artifacts,
    load_workspace_artifacts,
)
from .program_metrics import compute_program_metrics


def _extract_initial_prompts(raw_turns: list[dict[str, Any]]) -> tuple[str, str, list[str]]:
    system_prompt = ""
    task_prompt = ""
    declared_tools: list[str] = []
    if not raw_turns:
        return system_prompt, task_prompt, declared_tools
    req0 = raw_turns[0].get("generation_request") or {}
    for tdef in req0.get("tools") or []:
        if not isinstance(tdef, dict):
            continue
        fn = tdef.get("function") if isinstance(tdef.get("function"), dict) else {}
        tname = fn.get("name") or tdef.get("name")
        if isinstance(tname, str) and tname and tname not in declared_tools:
            declared_tools.append(tname)
    msgs0 = req0.get("messages") or []
    if len(msgs0) >= 1 and isinstance(msgs0[0].get("content"), str):
        system_prompt = msgs0[0]["content"]
    if len(msgs0) >= 2:
        c1 = msgs0[1].get("content")
        if isinstance(c1, str):
            task_prompt = c1
        elif isinstance(c1, list):
            task_prompt = "\n\n".join(
                b.get("text", "") for b in c1 if isinstance(b, dict) and b.get("type") == "text"
            )
    return system_prompt, task_prompt, declared_tools


def _resolve_returned_cameras(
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


def parse_episode(ep_id: str, ep_dir: Path) -> dict[str, Any]:
    """Parse an episode directory into the complete JSON payload served by ``/api/episode``."""
    t_start = time.monotonic()
    d = load_episode_json(ep_dir)
    native = load_native_artifacts(ep_dir)
    workspace = load_workspace_artifacts(ep_dir)

    raw_actions = d.get("actions") or []
    control_steps: list[dict[str, Any]] = []
    reset_obs = (d.get("reset") or {}).get("observation") or {}
    control_steps.append(
        build_step_entry(
            step_idx=0,
            obs=reset_obs,
            cmd_action=None,
            skeleton=native.init_skeleton,
            native_score=0.0,
        )
    )
    for i, act_rec in enumerate(raw_actions):
        step_idx = i + 1
        trans = act_rec.get("transition") or {}
        obs = trans.get("observation") or {}
        info = trans.get("info") or {}
        sc = info.get("native_score")
        if sc is None and i < len(native.step_scores):
            sc = native.step_scores[i]
        skel = native.step_skeletons[i] if i < len(native.step_skeletons) else {}
        control_steps.append(
            build_step_entry(
                step_idx=step_idx,
                obs=obs,
                cmd_action=act_rec.get("action"),
                skeleton=skel,
                native_score=float(sc) if isinstance(sc, (int, float)) else 0.0,
            )
        )

    driver_attempt = (d.get("driver_attempts") or [{}])[-1]
    agent_evidence = ((driver_attempt.get("decision") or {}).get("evidence") or {}).get(
        "agent"
    ) or {}
    tr = agent_evidence.get("trajectory") or {}
    rob_idx = index_robotics_execution(agent_evidence)
    receipt_spans, origin_by_call, outer_receipt_by_call = index_receipts(workspace.raw_receipts)

    raw_turns = tr.get("turns") or []
    ext_meta = (tr.get("metadata") or {}).get("external") or {}
    usage_by_msg = ext_meta.get("usage_by_message") or []

    system_prompt, task_prompt, declared_tools = _extract_initial_prompts(raw_turns)
    context_md = workspace.context_md
    if not context_md and reset_obs:
        context_md = (
            (reset_obs.get("backend_metadata") or {}).get("detailed_instruction")
        ) or task_prompt

    delivered_step: dict[str, int] = {"head": 0, "left_wrist": 0, "right_wrist": 0}
    last_locate_overlay: dict[str, Any] | None = None
    cumulative_images_in_ctx = 3

    turns_out: list[dict[str, Any]] = []
    locate_points_3d: list[dict[str, Any]] = []
    max_episode_steps = None

    for idx, t in enumerate(raw_turns):
        gen_req = t.get("generation_request") or {}
        gen_resp = t.get("generation_response") or {}
        env_trans = t.get("environment_transition") or {}
        trans_meta = env_trans.get("metadata") or {}
        obs_meta = trans_meta.get("observation") or {}
        rob_turn = ((trans_meta.get("robotics_execution") or {}).get("turn")) or {}

        if max_episode_steps is None and obs_meta.get("max_episode_steps"):
            max_episode_steps = int(obs_meta["max_episode_steps"])

        prev_step_after = turns_out[-1]["step_after"] if turns_out else 0
        step_before = rob_turn.get("episode_steps_before")
        if step_before is None:
            step_before = prev_step_after
        step_after = rob_turn.get("episode_steps_after")
        if step_after is None:
            step_after = obs_meta.get("episode_steps_used")
        if step_after is None:
            step_after = step_before
        step_before = max(0, min(int(step_before), len(control_steps) - 1))
        step_after = max(0, min(int(step_after), len(control_steps) - 1))

        planner_input_views = {}
        for cam in ("head", "left_wrist", "right_wrist"):
            d_step = max(0, min(delivered_step[cam], len(control_steps) - 1))
            planner_input_views[cam] = {
                "step": d_step,
                "hash": control_steps[d_step]["views"].get(cam),
                "is_stale": d_step < step_before,
            }
        planner_locate_seen = last_locate_overlay

        raw_tcs = gen_resp.get("tool_calls") or []
        parsed_tcs = []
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

        obs_str = env_trans.get("observation")
        receipt: dict[str, Any] = {}
        if isinstance(obs_str, str) and obs_str.strip():
            try:
                parsed_obs = json.loads(obs_str)
                if isinstance(parsed_obs, dict):
                    receipt = parsed_obs
            except ValueError:
                receipt = {"_text": obs_str}

        primary_tool = parsed_tcs[0]["name"] if parsed_tcs else None
        primary_args = parsed_tcs[0]["args"] if parsed_tcs else {}
        primary_call_id = parsed_tcs[0]["id"] if parsed_tcs else ""

        program_info, current_locate_overlay = parse_turn_program(
            turn_index=idx,
            parsed_tcs=parsed_tcs,
            receipt=receipt,
            obs_str=obs_str,
            control_steps=control_steps,
            raw_receipts=workspace.raw_receipts,
            receipt_spans=receipt_spans,
            origin_by_call=origin_by_call,
            outer_receipt_by_call=outer_receipt_by_call,
            exec_turns_raw=rob_idx.exec_turns_raw,
            exec_turn_by_call=rob_idx.exec_turn_by_call,
            shell_by_call=rob_idx.shell_by_call,
            relay_by_call=rob_idx.relay_by_call,
            locate_points_3d=locate_points_3d,
        )
        returned_cameras, current_locate_overlay = _resolve_returned_cameras(
            turn_index=idx,
            step_after=step_after,
            primary_tool=primary_tool,
            primary_args=primary_args,
            primary_call_id=primary_call_id,
            receipt=receipt,
            env_trans=env_trans,
            program_info=program_info,
            origin_by_call=origin_by_call,
            locate_points_3d=locate_points_3d,
            current_locate_overlay=current_locate_overlay,
        )

        for cam in returned_cameras:
            delivered_step[cam] = step_after
        last_locate_overlay = current_locate_overlay

        for s in range(step_before + 1, step_after + 1):
            if 0 <= s < len(control_steps):
                control_steps[s]["turn_index"] = idx

        usage = usage_by_msg[idx] if idx < len(usage_by_msg) else (gen_resp.get("usage") or {})
        msg_count = len(gen_req.get("messages") or [])
        ctx_images_before = cumulative_images_in_ctx
        cumulative_images_in_ctx += len(returned_cameras)

        turns_out.append(
            {
                "index": idx,
                "step_before": step_before,
                "step_after": step_after,
                "steps_used": max(0, step_after - step_before),
                "assistant_text": gen_resp.get("content") or "",
                "reasoning_content": gen_resp.get("reasoning_content") or "",
                "finish_reason": gen_resp.get("finish_reason"),
                "tool_calls": parsed_tcs,
                "primary_tool": primary_tool or "text_only",
                "observation_raw": obs_str or "",
                "receipt": receipt,
                "planner_input_views": planner_input_views,
                "planner_locate_seen": planner_locate_seen,
                "returned_cameras": returned_cameras,
                "locate_overlay": current_locate_overlay,
                "program": program_info,
                "context_stats": {
                    "message_count": msg_count,
                    "images_in_context": ctx_images_before,
                },
                "usage": {
                    "input": usage.get("input") or usage.get("prompt_tokens") or 0,
                    "cacheRead": usage.get("cacheRead") or 0,
                    "output": usage.get("output") or usage.get("completion_tokens") or 0,
                    "reasoning": usage.get("reasoning") or 0,
                    "totalTokens": usage.get("totalTokens") or usage.get("total_tokens") or 0,
                    "cost_usd": ((usage.get("cost") or {}).get("total"))
                    if isinstance(usage.get("cost"), dict)
                    else 0.0,
                },
            }
        )

    tot_in = sum(u.get("input", 0) for u in usage_by_msg)
    tot_cache = sum(u.get("cacheRead", 0) for u in usage_by_msg)
    tot_out = sum(u.get("output", 0) for u in usage_by_msg)
    tot_tokens = sum(u.get("totalTokens", 0) for u in usage_by_msg)
    tot_cost = sum(
        ((u.get("cost") or {}).get("total", 0.0))
        for u in usage_by_msg
        if isinstance(u.get("cost"), dict)
    )

    case_info = native.case_data.get("case") or {}
    task_no = str(case_info.get("task_no") or ep_dir.name.split("-")[0] or "")
    program_metrics = compute_program_metrics(
        turns=turns_out,
        control_steps=control_steps,
        raw_receipts=workspace.raw_receipts,
        receipt_spans=receipt_spans,
        rob_exec=rob_idx.rob_exec,
        init_rigid=native.init_rigid,
        step_rigids=native.step_rigids,
        task_no=task_no,
    )
    diagnostics = compute_diagnostics(
        turns_out,
        control_steps,
        declared_tools=declared_tools,
        system_prompt=system_prompt,
        recipe_yaml=workspace.recipe_yaml,
        program_metrics=program_metrics,
    )
    res = d.get("result") or {}
    wall_s = None
    if turns_out:
        rem_last = next(
            (
                t["receipt"].get("seconds_remaining")
                for t in reversed(turns_out)
                if t["receipt"].get("seconds_remaining") is not None
            ),
            None,
        )
        if isinstance(rem_last, (int, float)):
            wall_s = max(0, int(6000 - rem_last))

    parse_ms = round((time.monotonic() - t_start) * 1000, 1)

    return {
        "id": ep_id,
        "name": ep_dir.name,
        "path": str(ep_dir),
        "parse_ms": parse_ms,
        "meta": {
            "task": case_info.get("task") or (d.get("episode") or {}).get("task_id") or ep_dir.name,
            "case_id": case_info.get("case_id") or "",
            "layout_id": case_info.get("layout_id"),
            "variant": case_info.get("variant") or "",
            "agent": ext_meta.get("agent") or "direct",
            "model": ext_meta.get("model")
            or ((raw_turns[0].get("generation_request") or {}).get("model") if raw_turns else ""),
            "provider": ext_meta.get("provider") or "",
            "outcome": res.get("outcome") or "",
            "validity": res.get("validity") or "",
            "terminal_reason": res.get("terminal_reason") or tr.get("termination_reason") or "",
            "native_score": native.eval_data.get("native_score", res.get("native_score")),
            "score_tiers": native.eval_data.get("score_tiers") or [],
            "eval_reason": native.eval_data.get("reason") or "",
            "policy_steps": res.get("policy_steps", len(raw_actions)),
            "max_episode_steps": max_episode_steps or len(raw_actions),
            "turn_count": len(turns_out),
            "wall_s": wall_s,
            "final_text": tr.get("final_text") or "",
            "usage_totals": {
                "input": tot_in,
                "cacheRead": tot_cache,
                "output": tot_out,
                "totalTokens": tot_tokens,
                "cache_hit_ratio": round(tot_cache / (tot_in + tot_cache), 4)
                if (tot_in + tot_cache) > 0
                else 0.0,
                "cost_usd": round(tot_cost, 4),
                "est_credits": round(tot_cost * 25.0, 2),
            },
        },
        "prompts": {
            "system_prompt": system_prompt,
            "task_prompt": task_prompt,
            "context_md": context_md,
            "recipe_yaml": workspace.recipe_yaml,
            "source_txt": workspace.source_txt,
        },
        "diagnostics": diagnostics,
        "locate_points_3d": locate_points_3d,
        "turns": turns_out,
        "steps": control_steps,
    }
