"""Artifact helpers shared by the Issue 269 Direct and Agent case runners."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .spec import CASE_ORDER


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def install_case_manifest(dataset_root: Path, condition_root: Path) -> None:
    run_root = condition_root.parent
    source = dataset_root / "case_manifest.json"
    target = run_root / "case_manifest.json"
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise RuntimeError("run root case_manifest.json does not match the prepared dataset")
        return
    run_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def finalize_case_recording(
    condition_root: Path, case_id: str, *, normalize_workflow_task_id: bool = False
) -> None:
    """Promote one recorder ``episode-NNN`` directory to ``artifacts/<case>``."""

    case_dir = condition_root / "artifacts" / case_id
    if not case_dir.is_dir():
        return
    episodes = sorted(path for path in case_dir.glob("episode-*") if path.is_dir())
    if not episodes:
        # Already normalized, for example when a caller retries summary writing.
        if (case_dir / "episode.json").is_file():
            return
        raise RuntimeError(f"case recording directory has no episode: {case_id}")
    if len(episodes) != 1:
        raise RuntimeError(f"case recording must contain exactly one episode: {case_id}")
    episode_dir = episodes[0]
    expected = {"episode.json", "trace.jsonl", "episode.mp4"}
    files = {path.name for path in episode_dir.iterdir() if path.is_file()}
    if files != expected:
        raise RuntimeError(
            f"case recording file set mismatch for {case_id}: "
            f"missing={sorted(expected - files)}, extra={sorted(files - expected)}"
        )
    episode_path = episode_dir / "episode.json"
    episode = json.loads(episode_path.read_text(encoding="utf-8"))
    recorded_task_id = episode.get("task_id")
    if recorded_task_id != case_id:
        qualified_prefix = f"{case_id}:"
        if not (
            normalize_workflow_task_id
            and isinstance(recorded_task_id, str)
            and recorded_task_id.startswith(qualified_prefix)
        ):
            raise RuntimeError(
                f"case recording task mismatch: expected {case_id!r}, got {recorded_task_id!r}"
            )
        episode["workflow_task_id"] = recorded_task_id
        episode["task_id"] = case_id
        episode_path.write_text(
            json.dumps(episode, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    for name in sorted(expected):
        target = case_dir / name
        if target.exists():
            raise FileExistsError(f"normalized case artifact already exists: {target}")
        (episode_dir / name).replace(target)
    episode_dir.rmdir()


def episode_summary(condition_root: Path, case_id: str) -> dict[str, Any]:
    path = condition_root / "artifacts" / case_id / "episode.json"
    if not path.is_file():
        return {
            "case_id": case_id,
            "success": False,
            "termination_reason": "episode_artifact_missing",
            "environment_steps": 0,
        }
    episode = json.loads(path.read_text(encoding="utf-8"))
    summary = episode.get("summary") or {}
    trace_path = path.with_name("trace.jsonl")
    trace = read_jsonl(trace_path)
    terminal = trace[-1] if trace else {}
    return {
        "case_id": case_id,
        "success": terminal.get("success") is True,
        "termination_reason": summary.get("reason") or "unknown",
        "environment_steps": summary.get("steps_recorded", 0),
        "frames_recorded": summary.get("frames_recorded", 0),
        "environment": episode.get("environment", {}),
    }


def write_condition_summary(condition_root: Path, *, condition: str) -> dict[str, Any]:
    cases = [
        episode_summary(condition_root, case_id)
        for case_id in CASE_ORDER
        if (condition_root / "artifacts" / case_id).is_dir()
    ]
    payload = {
        "schema_version": 1,
        "condition": condition,
        "case_order": list(CASE_ORDER),
        "cases": cases,
        "completed_cases": [case["case_id"] for case in cases],
        "successes": sum(case["success"] for case in cases),
    }
    condition_root.mkdir(parents=True, exist_ok=True)
    (condition_root / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def sanitized_error(exc: BaseException, *, secrets: tuple[str, ...] = ()) -> str:
    text = f"{type(exc).__name__}: {exc}"
    for value in secrets:
        if value:
            text = text.replace(value, "<redacted>")
    return text


def refuse_existing_case(condition_root: Path, case_id: str) -> None:
    path = condition_root / "artifacts" / case_id
    if path.exists():
        raise FileExistsError(
            f"case artifact already exists: {path}; use a new run ID instead of overwriting"
        )
