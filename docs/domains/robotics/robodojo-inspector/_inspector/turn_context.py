"""Multimodal planner turn context reconstruction for the inspector API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pretty_text(txt: str) -> str:
    s = txt.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            outer = json.loads(s)
            if (
                isinstance(outer, dict)
                and set(outer.keys()) == {"content"}
                and isinstance(outer["content"], str)
            ):
                try:
                    inner = json.loads(outer["content"])
                    return json.dumps(inner, indent=2, ensure_ascii=False)
                except ValueError:
                    return outer["content"]
            return json.dumps(outer, indent=2, ensure_ascii=False)
        except ValueError:
            pass
    return txt


def _index_turns_by_tool_call_id(
    parsed_turns: list[dict[str, Any]],
) -> dict[str, tuple[dict[str, Any], bool]]:
    """Map each tool_call id to ``(parsed_turn, attach_cameras)``."""
    turn_by_tc_id: dict[str, tuple[dict[str, Any], bool]] = {}
    for pt_entry in parsed_turns:
        prog_obj = pt_entry.get("program")
        prog_acted = bool(
            isinstance(prog_obj, dict)
            and (
                (prog_obj.get("relay") or {}).get("program_actions_recorded")
                or prog_obj.get("sub_actions")
            )
        )
        cam_owner_id = (
            prog_obj.get("call_id")
            if prog_acted and isinstance(prog_obj, dict) and prog_obj.get("call_id")
            else (
                pt_entry["tool_calls"][0]["id"]
                if pt_entry.get("tool_calls") and pt_entry["tool_calls"][0].get("id")
                else None
            )
        )
        for tc_entry in pt_entry.get("tool_calls") or []:
            cid_entry = tc_entry.get("id")
            if isinstance(cid_entry, str) and cid_entry:
                turn_by_tc_id[cid_entry] = (pt_entry, cid_entry == cam_owner_id)
    return turn_by_tc_id


def _format_message_blocks(content: Any, total_img_blocks: int) -> tuple[list[dict[str, Any]], int]:
    blocks_out: list[dict[str, Any]] = []
    if isinstance(content, str) and content:
        blocks_out.append({"type": "text", "text": _pretty_text(content)})
    elif isinstance(content, list):
        for b in content:
            if not isinstance(b, dict):
                blocks_out.append({"type": "text", "text": str(b)})
                continue
            btype = b.get("type", "unknown")
            if btype == "text":
                blocks_out.append({"type": "text", "text": _pretty_text(b.get("text", ""))})
            elif btype in ("image_url", "image", "input_image"):
                total_img_blocks += 1
                blocks_out.append(
                    {
                        "type": "image_placeholder",
                        "summary": f"[Inline image #{total_img_blocks}]",
                    }
                )
            else:
                blocks_out.append({"type": btype, "text": json.dumps(b, ensure_ascii=False)[:400]})
    return blocks_out, total_img_blocks


def _collect_tool_images(
    pt: dict[str, Any], parsed_steps: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    st_after = pt["step_after"]
    step_views = parsed_steps[st_after]["views"] if 0 <= st_after < len(parsed_steps) else {}
    mark_note = " (locate marks)" if pt["primary_tool"] == "locate" else ""
    attached: list[dict[str, Any]] = []
    for cam in pt.get("returned_cameras") or []:
        h = step_views.get(cam)
        if h:
            attached.append(
                {
                    "camera": cam,
                    "step": st_after,
                    "hash": h,
                    "label": f"{cam} @ step {st_after}{mark_note}",
                }
            )
    return attached


def build_turn_context(
    *,
    ep_id: str,
    ep_dir: Path,
    turn_idx: int,
    parsed: dict[str, Any],
) -> dict[str, Any]:
    """Reconstruct the full multimodal message stack seen by the planner at ``turn_idx``."""
    ep_json = next((ep_dir / "run" / "episodes").glob("*/episode.json"), None)
    if ep_json is None:
        raise FileNotFoundError("episode.json missing")
    d = json.loads(ep_json.read_text(encoding="utf-8"))
    tr = d["driver_attempts"][-1]["decision"]["evidence"]["agent"]["trajectory"]
    turns = tr.get("turns") or []
    if not 0 <= turn_idx < len(turns):
        raise ValueError(f"turn index {turn_idx} out of range (0..{len(turns) - 1})")
    req = turns[turn_idx].get("generation_request") or {}
    parsed_turns = parsed["turns"]
    parsed_steps = parsed["steps"]
    turn_by_tc_id = _index_turns_by_tool_call_id(parsed_turns)

    formatted_msgs = []
    total_img_blocks = 0
    tool_msg_seq = 0
    for idx, m in enumerate(req.get("messages") or []):
        role = m.get("role", "unknown")
        blocks_out, total_img_blocks = _format_message_blocks(m.get("content"), total_img_blocks)

        attached_images: list[dict[str, Any]] = []
        if idx == 1 and role == "user" and parsed_steps:
            attached_images = [
                {"camera": cam, "step": 0, "hash": h, "label": f"{cam} @ step 0"}
                for cam in ("head", "left_wrist", "right_wrist")
                if (h := parsed_steps[0]["views"].get(cam))
            ]
        elif role == "tool":
            tc_id = m.get("tool_call_id")
            matched = turn_by_tc_id.get(tc_id) if isinstance(tc_id, str) and tc_id else None
            if matched is not None:
                pt, attach_cams = matched
                tool_msg_seq = max(tool_msg_seq, int(pt["index"]) + 1)
            elif tool_msg_seq < len(parsed_turns):
                pt, attach_cams = parsed_turns[tool_msg_seq], True
                tool_msg_seq += 1
            else:
                pt, attach_cams = None, False
            if pt is not None and attach_cams:
                attached_images = _collect_tool_images(pt, parsed_steps)
        total_img_blocks += len(attached_images)

        formatted_msgs.append(
            {
                "index": idx,
                "role": role,
                "name": m.get("name"),
                "tool_call_id": m.get("tool_call_id"),
                "tool_calls": m.get("tool_calls"),
                "blocks": blocks_out,
                "images": attached_images,
            }
        )
    return {
        "episode_id": ep_id,
        "turn_index": turn_idx,
        "model": req.get("model") or parsed["meta"].get("model"),
        "sampling": req.get("sampling"),
        "message_count": len(formatted_msgs),
        "image_block_count": total_img_blocks,
        "messages": formatted_msgs,
    }
