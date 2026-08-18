"""Project a robotics comparison viewer bundle into the demo Workbench."""

from __future__ import annotations

import json
import math
from pathlib import Path

_CONDITION_ORDER = ("agentic", "direct")
_MAX_VISIBLE_EVENTS = 160


def build_vla_view(bundle_dir: Path, case_id: str | None = None) -> dict:
    """Read one normalized, sanitized robotics viewer bundle."""

    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"VLA bundle has no manifest.json: {bundle_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported VLA bundle schema: {manifest.get('schema_version')!r}")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"VLA bundle has no cases: {manifest_path}")
    case_by_id = {str(case["id"]): case for case in cases}
    selected_id = case_id if case_id in case_by_id else str(manifest.get("default_case", ""))
    if selected_id not in case_by_id:
        selected_id = str(cases[0]["id"])
    case_summary = case_by_id[selected_id]
    case_path = _bundle_file(bundle_dir, str(case_summary["case_json"]))
    payload = json.loads(case_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"unsupported VLA case schema: {payload.get('schema_version')!r}")
    if str(payload.get("case_id")) != selected_id:
        raise ValueError(
            f"VLA manifest case {selected_id!r} points to mismatched {payload.get('case_id')!r}"
        )

    conditions = []
    source_conditions = payload.get("conditions", {})
    for condition_id in _CONDITION_ORDER:
        condition = source_conditions.get(condition_id)
        if not isinstance(condition, dict):
            raise ValueError(f"VLA case {selected_id} has no {condition_id} condition")
        video = condition.get("video")
        if not isinstance(video, dict) or not video.get("path"):
            raise ValueError(f"VLA case {selected_id} {condition_id} has no video")
        _bundle_file(case_path.parent, str(video["path"]))
        conditions.append(
            {
                "id": condition_id,
                "display_name": condition.get("display_name", condition_id),
                "official_success": condition.get("official_success"),
                "termination_reason": condition.get("termination_reason", "unknown"),
                "environment_steps": condition.get("environment_steps"),
                "vla_calls": condition.get("vla_calls"),
                "tool_calls": condition.get("tool_calls"),
                "wall_time_s": condition.get("wall_time_s"),
                "tool_grant": condition.get("tool_grant", []),
                "video": {
                    "url": f"/vla-media/{selected_id}/{condition_id}/episode.mp4",
                    "duration_s": video.get("duration_s"),
                    "fps": video.get("fps"),
                    "preview_segments": video.get("preview_segments", []),
                },
                "events": _visible_events(condition),
                "event_count": len(condition.get("events", [])),
                "provenance": condition.get("provenance", {}),
            }
        )

    return {
        "schema_version": manifest["schema_version"],
        "title": manifest.get("title", "AlphaApollo Robotics Comparison"),
        "case_id": selected_id,
        "case_title": payload.get("title", case_summary.get("title", selected_id)),
        "task_instruction": payload.get("task_instruction", ""),
        "comparison_status": payload.get("comparison_status", "unknown"),
        "positive_demo_eligibility": payload.get("positive_demo_eligibility", False),
        "provenance_notice": payload.get("provenance_notice", ""),
        "decisive_failure": payload.get("decisive_failure", {}),
        "instance_identity": payload.get("instance_identity", {}),
        "cases": [
            {
                "id": str(case["id"]),
                "title": case.get("title", case["id"]),
                "task_instruction": case.get("task_instruction", ""),
            }
            for case in cases
        ],
        "conditions": conditions,
    }


def resolve_vla_video(bundle_dir: Path, case_id: str, condition_id: str) -> Path:
    """Resolve only a declared case/condition episode path below the bundle."""

    if condition_id not in _CONDITION_ORDER:
        raise FileNotFoundError(condition_id)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    case_summary = next(
        (case for case in manifest.get("cases", []) if str(case.get("id")) == case_id), None
    )
    if case_summary is None:
        raise FileNotFoundError(case_id)
    case_path = _bundle_file(bundle_dir, str(case_summary["case_json"]))
    payload = json.loads(case_path.read_text(encoding="utf-8"))
    if str(payload.get("case_id")) != case_id:
        raise ValueError(f"VLA case identity mismatch for {case_id}")
    video_path = payload["conditions"][condition_id]["video"]["path"]
    return _bundle_file(case_path.parent, str(video_path))


def _bundle_file(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"VLA bundle file is missing or escapes its root: {relative}")
    return path


def _visible_events(condition: dict) -> list[dict]:
    events = condition.get("events", [])
    if not isinstance(events, list):
        return []
    if len(events) <= _MAX_VISIBLE_EVENTS:
        selected = events
    else:
        segments = condition.get("video", {}).get("preview_segments", [])
        selected = [
            event
            for event in events
            if any(
                float(segment.get("start_s", 0))
                <= float(event.get("source_time_s", 0))
                <= float(segment.get("end_s", 0))
                for segment in segments
            )
        ]
        selected = [events[0], *selected, events[-1]]
        if len(selected) > _MAX_VISIBLE_EVENTS:
            stride = math.ceil(len(selected) / _MAX_VISIBLE_EVENTS)
            selected = [*selected[::stride], selected[-1]]
    seen: set[str] = set()
    projected = []
    for index, event in enumerate(selected):
        event_id = str(event.get("id", f"event-{index}"))
        if event_id in seen:
            continue
        seen.add(event_id)
        source_time = event.get("source_time_s")
        end_time = event.get("source_end_time_s")
        projected.append(
            {
                "id": event_id,
                "category": event.get("category", "execution"),
                "kind": event.get("kind", "event"),
                "label": event.get("label", event.get("kind", "event")),
                "text": event.get("text", ""),
                "time_s": source_time if isinstance(source_time, (int, float)) else 0,
                "end_time_s": end_time if isinstance(end_time, (int, float)) else None,
                "status": event.get("status", "complete"),
            }
        )
    return projected


__all__ = ["build_vla_view", "resolve_vla_video"]
