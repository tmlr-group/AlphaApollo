"""Export only validated Robotics evidence, retaining exact execution joins."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def _index_recordings(
    recording_root: Path | None,
) -> tuple[dict[str, list[tuple[Path, dict]]], list[str], Path | None]:
    """Index valid episode recordings by execution ID and record unreadable entries."""
    recordings: dict[str, list[tuple[Path, dict]]] = {}
    rejections: list[str] = []
    if recording_root is None:
        return recordings, rejections, None
    resolved_root = recording_root.resolve()
    for path in sorted(resolved_root.rglob("episode.json")):
        try:
            if not path.resolve().is_relative_to(resolved_root):
                raise ValueError("unsafe recording location")
            data = json.loads(path.read_bytes())
            identity = data.get("execution", {}).get("episode_execution_id")
            if not isinstance(identity, str) or not identity:
                raise ValueError("unavailable execution identity")
            recordings.setdefault(identity, []).append((path.parent, data))
        except (OSError, ValueError, TypeError, AttributeError):
            rejections.append(path.relative_to(resolved_root).as_posix())
    return recordings, rejections, resolved_root


def _copy_available_artifacts(
    artifacts: dict,
    *,
    artifact_root: Path | None,
    output: Path,
) -> None:
    if artifact_root is None:
        return
    for reference in artifacts["references"]:
        if reference["status"] != "available":
            continue
        digest = reference["id"]
        destination = output / "artifacts" / digest[:2] / digest
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = (artifact_root / digest[:2] / digest).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("artifact changed during export")
        destination.write_bytes(content)


def _attach_episode_recording(
    condition: dict,
    evidence: dict,
    *,
    identity: str | None,
    case_dir: Path,
    recording_root: Path | None,
    recordings: dict[str, list[tuple[Path, dict]]],
    recording_rejections: list[str],
    associated_recordings: set[Path],
) -> None:
    reset = evidence.get("reset") or {}
    declared = reset.get("info", {}).get("environment", {}).get("recording", {})
    video = condition["video"]
    if declared.get("supported") is False:
        video["status"] = "unsupported"
    elif declared.get("status") == "not_requested":
        video["status"] = "not_requested"
    matches = recordings.get(identity, []) if identity else []
    if len(matches) > 1:
        video["status"] = "ambiguous"
        return
    if matches:
        directory, recording = matches[0]
        associated_recordings.add(directory)
        summary = recording.get("summary")
        video["status"] = (
            "recording_failed"
            if (
                not isinstance(summary, dict)
                or not {"reason", "steps_recorded", "frames_recorded"}.issubset(summary)
                or not summary.get("reason")
                or summary.get("aborted")
                or summary.get("recorder_error")
                or summary.get("error")
                or summary.get("video_error")
                or summary.get("reason") in {"recording_failed", "reset_failed"}
            )
            else "missing"
        )
        movie = directory / "episode.mp4"
        if movie.is_file() and movie.resolve().is_relative_to(recording_root):
            shutil.copyfile(movie, case_dir / "episode.mp4")
            video.update(path="episode.mp4", fps=recording.get("fps"), duration_s=None)
            if video["status"] != "recording_failed":
                video["status"] = "available"
        (case_dir / "recording.json").write_text(json.dumps(recording, indent=2))
        trace = directory / "trace.jsonl"
        if trace.is_file() and trace.resolve().is_relative_to(recording_root):
            shutil.copyfile(trace, case_dir / "trace.jsonl")
    elif video["status"] == "unavailable" and (identity is None or recording_rejections):
        video["status"] = "ambiguous" if recording_root else video["status"]


def _populate_validated_condition(
    condition: dict,
    item,
    *,
    case_dir: Path,
    output: Path,
    artifact_root: Path | None,
    recording_root: Path | None,
    recordings: dict[str, list[tuple[Path, dict]]],
    recording_rejections: list[str],
    associated_recordings: set[Path],
    robotics_artifact_coverage,
) -> None:
    evidence = item.evidence
    accounting = item.accounting
    metrics = accounting["metrics"]
    execution = evidence.get("execution") or {}
    identity = execution.get("episode_execution_id")
    condition.update(
        official_success=item.projection.correct,
        termination_reason=item.record.termination_reason,
        environment_steps=metrics["confirmed_policy_steps"]["value"],
        # Providers can include perception; do not relabel that count as VLA.
        vla_calls=None,
        tool_calls=metrics["handler_entries"]["value"],
        wall_time_s=item.record.wall_seconds,
        accounting=accounting,
        evidence_path="evidence.json",
    )
    condition["provenance"]["execution"] = {
        "episode_execution_id": identity,
        "retry_ordinal": execution.get("retry_ordinal"),
        "scope": "final_persisted_retry",
    }
    (case_dir / "evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False))
    condition["artifacts"] = robotics_artifact_coverage(evidence, artifact_root)
    _copy_available_artifacts(condition["artifacts"], artifact_root=artifact_root, output=output)
    if accounting["status"] != "rejected":
        condition["events"] = _robotics_execution_events(evidence)
    else:
        condition["events"].append(
            {
                "id": "accounting-rejection",
                "kind": "accounting_rejected",
                "status": "rejected",
                "text": str(accounting["rejection"]),
            }
        )
    _attach_episode_recording(
        condition,
        evidence,
        identity=identity,
        case_dir=case_dir,
        recording_root=recording_root,
        recordings=recordings,
        recording_rejections=recording_rejections,
        associated_recordings=associated_recordings,
    )


def _export_episode_case(
    entry: dict,
    *,
    run_dir: Path,
    output: Path,
    manifest: dict,
    plan: dict,
    artifact_root: Path | None,
    recording_root: Path | None,
    recordings: dict[str, list[tuple[Path, dict]]],
    recording_rejections: list[str],
    associated_recordings: set[Path],
    read_episode,
    robotics_artifact_coverage,
) -> tuple[dict, bool, bool]:
    episode = entry["episode"]
    case_id = hashlib.sha256(
        f"{plan['run_manifest_digest']}:{episode['episode_id']}".encode()
    ).hexdigest()[:24]
    case_dir = output / "cases" / case_id
    case_dir.mkdir(parents=True)
    item = read_episode(
        run_dir,
        entry,
        manifest_digest=plan["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
    )
    condition = {
        "display_name": manifest["method"].get("type", "evaluation"),
        "official_success": None,
        "termination_reason": "unavailable",
        "environment_steps": None,
        "vla_calls": None,
        "tool_calls": None,
        "wall_time_s": None,
        "events": [],
        "tool_grant": [],
        "video": {"status": "unavailable"},
        "provenance": {"episode": episode, "run_manifest_digest": plan["run_manifest_digest"]},
    }
    is_validated = item.rejection is None
    is_valid = False
    if item.rejection is not None:
        condition["rejection"] = {"code": item.rejection.code, "path": item.rejection.path}
        condition["events"].append(
            {
                "id": "rejection",
                "kind": "rejected_evidence",
                "status": "rejected",
                "text": item.rejection.code,
            }
        )
    else:
        is_valid = item.projection.correct is not None
        _populate_validated_condition(
            condition,
            item,
            case_dir=case_dir,
            output=output,
            artifact_root=artifact_root,
            recording_root=recording_root,
            recordings=recordings,
            recording_rejections=recording_rejections,
            associated_recordings=associated_recordings,
            robotics_artifact_coverage=robotics_artifact_coverage,
        )
    title = f"{episode['suite']} · {episode['task_uid']} · rollout {episode['rollout_index']}"
    case = {
        "schema_version": 1,
        "case_id": case_id,
        "title": title,
        "task_instruction": episode.get("task", {}).get("instruction", ""),
        "comparison_status": "single_run",
        "instance_identity": episode,
        "provenance_notice": (
            "Validated persisted evidence; final retry only. "
            "Unknown times are not synchronized to video."
        ),
        "conditions": {"evaluation": condition},
    }
    (case_dir / "case.json").write_text(json.dumps(case, indent=2, allow_nan=False))
    case_entry = {
        "id": case_id,
        "title": title,
        "task_instruction": case["task_instruction"],
        "case_json": f"cases/{case_id}/case.json",
    }
    return case_entry, is_validated, is_valid


def export_robotics_bundle(
    run_dir: Path,
    output: Path,
    *,
    recording_root: Path | None = None,
    artifact_root: Path | None = None,
) -> dict:
    """Export verified Episodes to the existing viewer format, without pairing runs.

    Each planned rollout is a distinct case. Only an exact execution ID joins a
    recorder; logical Episode names and recorder directory order are insufficient.
    Native action boundaries supply execution events once, not a second copy of
    the controller action ledger. Full evidence retains observations and links.
    """
    from alphaapollo.workflows.setup.robotics.records import (
        read_episode,
        read_robotics_episode_plan,
        robotics_artifact_coverage,
    )

    run_dir, output = run_dir.resolve(), output.resolve()
    if output == run_dir or output.is_relative_to(run_dir) or run_dir.is_relative_to(output):
        raise ValueError("bundle output must be outside the input run")
    if output.exists():
        raise ValueError("bundle output already exists; choose a new directory")
    manifest, plan = read_robotics_episode_plan(run_dir)
    recordings, recording_rejections, recording_root = _index_recordings(recording_root)
    associated_recordings: set[Path] = set()

    output.mkdir(parents=True)
    cases = []
    validated = 0
    valid = 0
    for entry in plan["entries"]:
        case_entry, is_validated, is_valid = _export_episode_case(
            entry,
            run_dir=run_dir,
            output=output,
            manifest=manifest,
            plan=plan,
            artifact_root=artifact_root,
            recording_root=recording_root,
            recordings=recordings,
            recording_rejections=recording_rejections,
            associated_recordings=associated_recordings,
            read_episode=read_episode,
            robotics_artifact_coverage=robotics_artifact_coverage,
        )
        validated += int(is_validated)
        valid += int(is_valid)
        cases.append(case_entry)
    unassociated_recordings = sorted(
        recording_rejections
        + [
            (directory / "episode.json").relative_to(recording_root).as_posix()
            for matches in recordings.values()
            for directory, _ in matches
            if directory not in associated_recordings
        ]
    )
    bundle = {
        "schema_version": 1,
        "title": "Robotics evaluation evidence",
        "cases": cases,
        "validated_episodes": validated,
        "valid_episodes": valid,
        "expected_episodes": len(cases),
        "unassociated_recordings": unassociated_recordings,
    }
    (output / "manifest.json").write_text(json.dumps(bundle, indent=2))
    return bundle


def _robotics_execution_events(evidence: dict) -> list[dict]:
    """Retain causal IDs and stable recorded order; never invent a global clock."""
    execution = evidence.get("execution") or {}
    rows = list((execution.get("boundaries") or {}).get("occurrences", []))
    events = []
    for driver in evidence["driver_attempts"]:
        detail = (driver.get("decision") or {}).get("evidence", {}).get("agent", {})
        ledger = detail.get("robotics_execution") or {}
        for turn in ledger.get("turns", []):
            if turn.get("request_id"):
                events.append(
                    {
                        "id": turn["request_id"],
                        "kind": "request",
                        "label": "Tool request",
                        "text": json.dumps(turn, ensure_ascii=False),
                        "details": turn,
                        "status": turn.get("completion", "unknown"),
                        "source_time_s": None,
                    }
                )
        rows.extend((ledger.get("boundaries") or {}).get("occurrences", []))
    for row in rows:
        events.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "label": row.get("tool_id", row["kind"]),
                "text": json.dumps(row, ensure_ascii=False),
                "details": row,
                "status": row["status"],
                "source_time_s": None,
            }
        )
    return events
