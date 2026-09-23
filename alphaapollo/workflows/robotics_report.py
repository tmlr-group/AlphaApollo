"""Offline Robotics readback. Run with ``python -m alphaapollo.workflows.robotics_report``.

This entry never constructs resources, invokes models/backends, or recovers memory.
The saved plan defines missing coverage even if an entire task has no files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.robotics.manifests import (
    robot_episode_fingerprint,
    robot_episode_plan_digest,
)
from alphaapollo.workflows._robotics.readback import read_episode
from alphaapollo.workflows.memory._journal import JournalDecodeError, read_journal_records
from alphaapollo.workflows.report import build_report, format_report_markdown

_STATUSES = {
    "recall": {"context_returned", "empty_context", "failed"},
    "stage": {"staged"},
    "settle": {
        "not_staged",
        "rejected",
        "projection_skipped",
        "write_completed",
        "write_unconfirmed",
    },
}


def _read_memory_diagnostics(path: Path, *, run_id: str, episode_ids: list[str]) -> dict:
    episodes = {identity: {"status": "unavailable", "events": []} for identity in episode_ids}
    result = {
        "scope": "logical_episode",
        "status": "unavailable",
        "episodes": episodes,
        "rejections": [],
        "retrieval_hits": None,
    }
    try:
        records = read_journal_records(path)
    except OSError:
        return result
    except JournalDecodeError as error:
        result["rejections"].append({"line": error.line_number, "code": "invalid_journal_event"})
        return result
    intents, committed, sequences = set(), set(), set()
    last_sequence = 0
    for record in records:
        index, event = record.line_number, record.value
        try:
            if not isinstance(event, dict):
                raise ValueError("invalid_event")
            if event.get("run_id") != run_id:
                raise ValueError("run_identity_mismatch")
            sequence = event.get("sequence")
            if (
                event.get("version") != 1
                or type(sequence) is not int
                or sequence <= last_sequence
                or sequence in sequences
            ):
                raise ValueError("invalid_sequence")
            sequences.add(sequence)
            last_sequence = sequence
            kind, entry_id = event.get("kind"), event.get("entry_id")
            if kind in {"write_intent", "write_committed"}:
                if not isinstance(entry_id, str) or not entry_id:
                    raise ValueError("invalid_entry_id")
                (intents if kind == "write_intent" else committed).add(entry_id)
            if kind != "robotics_episode_memory":
                continue
            episode_id = event.get("episode_id")
            if episode_id not in episodes or event.get("status") not in _STATUSES.get(
                event.get("operation"), set()
            ):
                raise ValueError("invalid_diagnostic")
            if event["status"] == "write_completed" and (
                entry_id not in intents or entry_id not in committed
            ):
                raise ValueError("unconfirmed_commit_reference")
            episodes[episode_id]["events"].append(
                {
                    key: event.get(key)
                    for key in (
                        "sequence",
                        "operation",
                        "status",
                        "entry_id",
                        "error_type",
                        "task_key",
                        "execution",
                    )
                }
            )
            episodes[episode_id]["status"] = "partial"
        except (ValueError, TypeError):
            result["rejections"].append({"line": index, "code": "invalid_journal_event"})
    if any(row["events"] for row in episodes.values()):
        result["status"] = "partial"
    return result


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def _schedule(entries: list[dict]) -> tuple:
    return tuple(
        tuple(
            entry["episode"][key]
            for key in (
                "episode_id",
                "suite",
                "task_uid",
                "task_index",
                "rollout_index",
                "initial_state_index",
            )
        )
        for entry in entries
    )


def read_plan(root: Path) -> tuple[dict, dict]:
    """Verify the complete planned schedule against its existing RunManifest."""
    manifest = json.loads((root / "run_manifest.json").read_bytes())
    plan = json.loads((root / "episode_plan.json").read_bytes())
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("unsupported Episode plan")
    if plan.get("run_manifest_digest") != _digest(manifest):
        raise ValueError("Episode plan RunManifest digest mismatch")
    entries = plan.get("entries")
    if not isinstance(entries, list) or len(entries) != manifest["schedule"]["episode_count"]:
        raise ValueError("Episode plan count differs from RunManifest")
    if robot_episode_plan_digest([entry["episode"] for entry in entries]) != manifest[
        "schedule"
    ].get("episode_specs_sha256"):
        raise ValueError("Episode plan inputs differ from RunManifest")
    schedule = _schedule(entries)
    if (
        len({row[0] for row in schedule}) != len(schedule)
        or _digest(schedule) != manifest["schedule"]["schedule_sha256"]
    ):
        raise ValueError("Episode plan schedule differs from RunManifest")
    profile = manifest["profile"]["resolved"]
    if (
        plan["seed_base"] != profile["simulator_seed"]
        or plan["rollouts_per_task"] != profile["rollouts_per_task"]
        or plan["decoding"] != {key: profile[key] for key in ("prediction_horizon", "replan_steps")}
    ):
        raise ValueError("Episode plan report configuration differs from RunManifest")
    memory = manifest["method"].get("memory")
    if plan["memory_policy"] != ("off" if memory is None else "legacy_diagnostic"):
        raise ValueError("Episode plan memory policy differs from RunManifest")
    expected_memory = (
        None
        if memory is None
        else {
            key: memory.get(key, False if key == "cross_run" else None)
            for key in ("mode", "cross_run", "profile", "top_k", "outcome_projection")
        }
    )
    if plan["memory"] != expected_memory:
        raise ValueError("Episode plan memory configuration differs from RunManifest")
    suites = {suite["name"]: suite for suite in profile["suites"]}
    formal_execution = (
        manifest["requested_scope"] == "formal"
        and manifest["deployment"].get("observed", {}).get("checkpoint_identity_verified") is True
    )
    formal_suites = (
        [suite["name"] for suite in profile["suites"] if suite["formal_score"]]
        if formal_execution
        else []
    )
    for index, entry in enumerate(entries):
        episode = entry["episode"]
        if (
            entry["index"] != index
            or entry["fingerprint"] != robot_episode_fingerprint(episode)
            or episode["run_manifest_digest"] != plan["run_manifest_digest"]
            or episode["driver_identity"] != manifest["method_identity"]
        ):
            raise ValueError("Episode plan identity/fingerprint mismatch")
        if (
            entry["suite_task_count"] != suites[episode["suite"]]["task_count"]
            or entry["rollouts_per_task"] != profile["rollouts_per_task"]
        ):
            raise ValueError("Episode plan denominator differs from RunManifest")
        if entry["formal_suites"] != formal_suites or episode["formal_scope"] != (
            formal_execution and suites[episode["suite"]]["formal_score"]
        ):
            raise ValueError("Episode plan formal scope differs from RunManifest")
        cache_key = _digest(
            {
                "run_manifest_digest": plan["run_manifest_digest"],
                "episode_fingerprint": entry["fingerprint"],
            }
        )
        if (
            entry["result"] != f"episodes/{cache_key}/result.json"
            or entry["evidence"] != f"episodes/{cache_key}/episode.json"
        ):
            raise ValueError("Episode plan record location mismatch")
    return manifest, plan


def _artifact_coverage(evidence: dict, artifact_root: Path | None) -> dict:
    references = {}

    def visit(value):
        if isinstance(value, dict):
            identity, digest = value.get("id"), value.get("hash")
            if isinstance(identity, str) and isinstance(digest, str) and len(digest) == 64:
                references[identity] = digest
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(evidence)
    rows = []
    for identity, digest in sorted(references.items()):
        status = "unavailable"
        if identity != digest or any(c not in "0123456789abcdef" for c in digest):
            status = "invalid_reference"
        elif artifact_root is not None:
            location = artifact_root / digest[:2] / digest
            try:
                if not location.resolve().is_relative_to(artifact_root.resolve()):
                    status = "invalid_location"
                else:
                    status = (
                        "available"
                        if hashlib.sha256(location.read_bytes()).hexdigest() == digest
                        else "digest_mismatch"
                    )
            except OSError:
                status = "missing"
        rows.append({"id": identity, "status": status})
    return {
        "status": "not_applicable"
        if not rows
        else "complete"
        if all(r["status"] == "available" for r in rows)
        else "partial",
        "references": rows,
    }


def build_evidence_report(
    root: Path, *, resumed_episode_ids: set[str] | None = None, artifact_root: Path | None = None
) -> dict[str, Any]:
    manifest, plan = read_plan(root)
    entries = plan["entries"]
    readbacks = [
        (
            entry,
            read_episode(
                root,
                entry,
                manifest_digest=plan["run_manifest_digest"],
                evaluator_identity=manifest["evaluator"]["identity"],
            ),
        )
        for entry in entries
    ]
    records = [item.record for _, item in readbacks if item.record is not None]
    options = dict(
        model=manifest["method_identity"],
        config_digest=plan["run_manifest_digest"],
        seed_base=plan["seed_base"],
        k=plan["rollouts_per_task"],
        code_sha=manifest["evaluator"]["identity"],
        decoding=plan["decoding"],
        robotics_schedule=_schedule(entries),
    )
    if records:
        report = build_report(records, **options)
    else:
        report = {
            "type": "robotics_evaluation",
            "status": "no_validated_records",
            "provenance": {
                "n_records": 0,
                "driver_identity": manifest["method_identity"],
                "run_manifest_digest": plan["run_manifest_digest"],
                "requested_scope": manifest["requested_scope"],
            },
            "suites": {},
            "tasks": {},
            "invalid_episodes": [],
            "overall": {"success_rate": None, "reason": "no_validated_records"},
        }
    counts = Counter(
        expected=len(entries),
        observed=0,
        valid_success=0,
        valid_failure=0,
        invalid=0,
        missing=0,
        rejected=0,
    )
    coverage, accounting, artifacts = [], {}, {}
    for entry, item in readbacks:
        episode = entry["episode"]
        row = {key: episode[key] for key in ("episode_id", "suite", "task_uid", "rollout_index")}
        if item.rejection is not None:
            category = "missing" if item.rejection.code.startswith("missing_") else "rejected"
            counts[category] += 1
            if (root / entry["evidence"]).exists():
                counts["observed"] += 1
            row.update(
                status=category,
                rejection={"code": item.rejection.code, "path": item.rejection.path},
            )
        else:
            counts["observed"] += 1
            projection = item.projection
            category = (
                "invalid"
                if projection.correct is None
                else "valid_success"
                if projection.correct
                else "valid_failure"
            )
            counts[category] += 1
            row["status"] = category
            accounting[episode["episode_id"]] = item.accounting
            artifacts[episode["episode_id"]] = _artifact_coverage(item.evidence, artifact_root)
        coverage.append(row)
    report["coverage"] = {**dict(counts), "excluded": counts["rejected"], "episodes": coverage}
    planned_records = {(root / entry["result"]).resolve() for entry in entries}
    extra_records = []
    planned_ids = {entry["episode"]["episode_id"] for entry in entries}
    for path in sorted((root / "episodes").glob("*/result.json")):
        if path.resolve() in planned_records:
            continue
        try:
            row = json.loads(path.read_bytes())
            code = (
                "duplicate_episode_record"
                if isinstance(row, dict) and row.get("problem_id") in planned_ids
                else "unplanned_record"
            )
        except (OSError, ValueError):
            code = "invalid_unplanned_record"
        extra_records.append({"location": path.relative_to(root).as_posix(), "code": code})
    report["coverage"]["extra_records"] = extra_records
    report["coverage"]["excluded"] += len(extra_records)
    report["artifacts"] = artifacts
    report["wall_time"] = {
        "scope": "outer_evaluator_including_invalid_retries",
        "unit": "seconds",
        "episodes": {record.problem_id: record.wall_seconds for record in records},
    }
    # Historical evidence is never presented as newly incurred cost on resume.
    report["accounting"] = {
        "scope": "final_persisted_retry",
        "current_run_totals": None,
        "current_run_totals_reason": "earlier_retries_and_cache_not_current_run_cost",
        "all_retry_totals": None,
        "all_retry_totals_reason": "earlier_retries_not_persisted",
        "resumed_episode_ids": sorted(resumed_episode_ids)
        if resumed_episode_ids is not None
        else None,
        "episodes": accounting,
    }
    report["memory"] = {
        "policy": plan["memory_policy"],
        "configuration": plan["memory"],
        "diagnostics": {"status": "not_applicable", "reason": "memory_off"}
        if plan["memory_policy"] == "off"
        else _read_memory_diagnostics(
            root / "workflow-memory.jsonl",
            run_id=manifest["schedule"]["run_id"],
            episode_ids=[entry["episode"]["episode_id"] for entry in entries],
        ),
    }
    return report


def format_evidence_report(report: dict[str, Any]) -> str:
    if report["provenance"]["n_records"]:
        base = format_report_markdown(report)
    else:
        base = "# Robotics evaluation\n\nNo validated Episode records; success rate unavailable.\n"
    coverage = report["coverage"]
    lines = [
        base,
        "",
        "## Evidence coverage",
        "",
        "| Expected | Observed | Success | Failure | Invalid | Missing | Rejected |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        "| "
        + " | ".join(
            str(coverage[key])
            for key in (
                "expected",
                "observed",
                "valid_success",
                "valid_failure",
                "invalid",
                "missing",
                "rejected",
            )
        )
        + " |",
        "",
        "Scope: final persisted retry per Episode. "
        "All-retry and current-run costs are unavailable.",
        "",
    ]
    for episode_id, accounting in report["accounting"]["episodes"].items():
        if accounting["rejection"] is not None:
            lines.append(
                f"- Accounting rejected for {episode_id}: "
                f"{accounting['rejection']['code']} at {accounting['rejection']['path']}"
            )
    lines.extend(["", "## Artifact availability", ""])
    for episode_id, artifacts in report.get("artifacts", {}).items():
        lines.append(f"- {episode_id}: {artifacts['status']}")
        for artifact in artifacts["references"]:
            if artifact["status"] != "available":
                lines.append(f"  - {artifact['id']}: {artifact['status']}")
    lines.extend(["", "## Excluded or missing evidence", ""])
    for row in coverage["episodes"]:
        if "rejection" in row:
            lines.append(
                f"- {row['episode_id']}: {row['rejection']['code']} at {row['rejection']['path']}"
            )
    memory = report["memory"]
    lines.extend(
        [
            "",
            "## Memory diagnostics",
            "",
            f"Policy: {memory['policy']}; evidence: {memory['diagnostics']['status']}.",
            "Returned context is not a retrieval hit; staged is not learned; "
            "unconfirmed writes may have reached storage.",
        ]
    )
    for episode_id, detail in memory["diagnostics"].get("episodes", {}).items():
        statuses = (
            ", ".join(f"{event['operation']}:{event['status']}" for event in detail["events"])
            or "unavailable"
        )
        lines.append(f"- {episode_id}: {statuses}")
    for rejection in memory["diagnostics"].get("rejections", []):
        lines.append(f"- Journal line {rejection['line']}: {rejection['code']}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument(
        "--artifact-root", type=Path, help="Relocated content-addressed artifact store; read only"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New report directory; input evidence is read-only",
    )
    args = parser.parse_args(argv)
    root, output = args.run_directory.resolve(), args.output.resolve()
    if output == root or root.is_relative_to(output) or output.is_relative_to(root / "episodes"):
        parser.error("output must be a separate report directory, outside input episodes")
    try:
        report = build_evidence_report(root, artifact_root=args.artifact_root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Cannot reconstruct report: {type(error).__name__}: {error}\n")
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output / "report.md").write_text(format_evidence_report(report), encoding="utf-8")
    return 0 if report["coverage"]["valid_success"] + report["coverage"]["valid_failure"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
