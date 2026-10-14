"""Robotics reporting from independently validated persisted records."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.workflows._robotics.records import (
    RoboticsRecord,
    read_episode,
    read_robotics_episode_plan,
    robotics_artifact_coverage,
    robotics_episode_schedule,
)


def _build_robotics_report(
    records: Sequence[RoboticsRecord],
    *,
    model: str,
    config_digest: str,
    code_sha: str | None,
    decoding: dict[str, Any] | None,
    robotics_schedule: Sequence[tuple[str, str, str, int, int, int]] | None,
) -> dict[str, Any]:
    """Render Reasoning-owned robotics metrics with Workflow provenance."""

    from alphaapollo.reasoning.robotics.metrics import (
        EpisodeMetricInput,
        aggregate_robotics_metrics,
    )

    metrics = aggregate_robotics_metrics(
        tuple(
            EpisodeMetricInput(
                episode_id=record.problem_id,
                correct=record.correct,
                evaluation=record.evaluation,  # type: ignore[arg-type]
            )
            for record in records
        ),
        schedule=robotics_schedule,
    )
    content = metrics.to_json()
    identity = content.pop("identity")
    schedule = content.pop("schedule", None)
    locations = {record.problem_id: record.trajectory_location for record in records}
    invalid_episodes = []
    for item in content.pop("invalid_episodes"):
        invalid_episodes.append(
            {
                **item,
                "evidence_location": locations[item["episode_id"]],
            }
        )
    return {
        "type": "robotics_evaluation",
        "status": content.pop("status"),
        "provenance": {
            "model": model,
            "driver_identity": identity["driver_identity"],
            "profile_id": identity["profile_id"],
            "profile_digest": identity["profile_digest"],
            "requested_scope": identity["requested_scope"],
            "run_manifest_digest": identity["run_manifest_digest"],
            "config_digest": config_digest,
            "code_sha": code_sha,
            "n_records": len(records),
            "decoding": decoding or {},
            **({"robotics_schedule": schedule} if schedule is not None else {}),
        },
        "suites": content["suites"],
        "tasks": content["tasks"],
        "invalid_episodes": invalid_episodes,
        "overall": content["overall"],
    }


def build_report_from_directory(
    root: Path, *, resumed_episode_ids: set[str] | None = None, artifact_root: Path | None = None
) -> dict[str, Any]:
    """Rebuild a Robotics report through the same verified records used by resume."""
    from alphaapollo.workflows._robotics.memory import read_episode_memory_diagnostics

    manifest, plan = read_robotics_episode_plan(root)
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
        robotics_schedule=robotics_episode_schedule(entries),
    )
    if records:
        report = build_report(records, **options)
    else:
        report = {
            "type": "robotics_evaluation",
            "status": "no_validated_records",
            "provenance": {
                "n_records": 0,
                "profile_id": manifest["profile"]["profile_id"],
                "profile_digest": manifest["profile"]["profile_digest"],
                "driver_identity": manifest["method_identity"],
                "run_manifest_digest": plan["run_manifest_digest"],
                "requested_scope": manifest["requested_scope"],
            },
            "suites": {},
            "tasks": {},
            "invalid_episodes": [],
            "overall": {
                "status": "UNAVAILABLE",
                "success_rate": None,
                "reason": "no_validated_records",
            },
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
            category = (
                "missing"
                if item.rejection.code in {"missing_record", "missing_evidence"}
                else "rejected"
            )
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
            artifacts[episode["episode_id"]] = robotics_artifact_coverage(
                item.evidence, artifact_root
            )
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
        else read_episode_memory_diagnostics(
            root / "workflow-memory.jsonl",
            run_id=manifest["schedule"]["run_id"],
            episode_ids=[entry["episode"]["episode_id"] for entry in entries],
        ),
    }
    return report


def _format_robotics_report_markdown(report: Mapping[str, Any]) -> str:
    prov = report["provenance"]
    lines = [
        "# AlphaApollo robotics evaluation report",
        "",
        f"- status: **{report['status']}**",
        f"- profile: `{prov['profile_id']}` / `{prov['profile_digest']}`",
        f"- driver: `{prov['driver_identity']}` | records: {prov['n_records']}",
        f"- requested scope: `{prov['requested_scope']}` | "
        f"run manifest: `{prov['run_manifest_digest']}`",
    ]
    if report["status"] == "no_validated_records":
        lines.extend(["", "No validated Episode records; success rate unavailable."])
    lines.extend(
        [
            "",
            "| Suite | scope | status | observed / expected | valid | invalid | successes | rate |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for name, summary in report["suites"].items():
        rate = summary.get("success_rate")
        rendered_rate = "NOT SCORED" if rate is None else f"{rate:.3f}"
        lines.append(
            f"| {name} | {'formal' if summary['formal_scope'] else 'diagnostic'} | "
            f"{summary['status']} | {summary['observed_episodes']} / "
            f"{summary['expected_episodes']} | {summary['valid_episodes']} | "
            f"{summary['invalid_episodes']} | {summary['successes']} | {rendered_rate} |"
        )
    overall = report["overall"]
    overall_rate = overall.get("success_rate")
    lines += [
        "",
        "## Overall formal score",
        "",
        f"- status: **{overall['status']}**",
        f"- success rate: **{'NOT SCORED' if overall_rate is None else f'{overall_rate:.3f}'}**",
    ]
    if overall["status"] == "NOT_APPLICABLE":
        lines += [
            "- this run used diagnostic resources; no formal benchmark score is claimed",
        ]
    tasks = report.get("tasks") or {}
    if tasks:
        lines += [
            "",
            "## Task results",
            "",
            "| Task | Suite | scope | status | observed / expected | invalid | successes | rate |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for task_uid, summary in tasks.items():
            rate = summary.get("success_rate")
            rendered_rate = "NOT SCORED" if rate is None else f"{rate:.3f}"
            lines.append(
                f"| {task_uid} | {summary['suite']} | {summary['score_scope'].lower()} | "
                f"{summary['status']} | "
                f"{summary['observed_episodes']} / {summary['expected_episodes']} | "
                f"{summary['invalid_episodes']} | {summary['successes']} | "
                f"{rendered_rate} |"
            )
    invalid = report.get("invalid_episodes") or []
    if invalid:
        lines += [
            "",
            "## Invalid episode evidence",
            "",
            "| Episode | validity | reason | evidence |",
            "|---|---|---|---|",
        ]
        for item in invalid:
            lines.append(
                f"| {item['episode_id']} | {item['validity']} | "
                f"{item.get('reason') or 'n/a'} | `{item['evidence_location']}` "
                f"(`{item['evidence_digest']}`) |"
            )
    accounting = report.get("accounting")
    if accounting:
        lines += [
            "",
            "## Execution accounting",
            "",
            "Counts cover the final persisted retry, including historical cached execution.",
            "Current-run totals are unavailable; client calls do not prove model execution.",
            "",
            "| Episode | Metric | Value | Coverage | Reason |",
            "|---|---|---|---|---|",
        ]
        for episode_id, projection in accounting["episodes"].items():
            for name, metric in projection["metrics"].items():
                value = "unavailable" if metric["value"] is None else str(metric["value"])
                lines.append(
                    f"| {episode_id} | {name} | {value} | {metric['coverage']} | "
                    f"{metric.get('reason') or ''} |"
                )
    lines.extend(_robotics_evidence_markdown(report))
    return "\n".join(lines) + "\n"


def _robotics_evidence_markdown(report: Mapping[str, Any]) -> list[str]:
    """Additional persisted-file diagnostics for the standard Robotics renderer."""
    coverage = report.get("coverage")
    if coverage is None:
        return []
    lines = [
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
    for row in coverage["extra_records"]:
        lines.append(f"- {row['location']}: {row['code']}")
    lines.append(f"- Excluded records: {coverage['excluded']}")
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
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Rebuild a Robotics report from saved evidence without execution resources."""
    parser = argparse.ArgumentParser(
        prog="python -m alphaapollo.workflows.robotics report",
        description="Rebuild a Robotics evaluation report from persisted evidence.",
    )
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
        report = build_report_from_directory(root, artifact_root=args.artifact_root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Cannot reconstruct report: {type(error).__name__}: {error}\n")
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output / "report.md").write_text(format_report_markdown(report), encoding="utf-8")
    return 0 if report["coverage"]["valid_success"] + report["coverage"]["valid_failure"] else 1


def build_report(
    records,
    *,
    model,
    config_digest,
    seed_base=0,
    k=1,
    code_sha=None,
    decoding=None,
    trajectory_note=None,
    robotics_schedule=None,
):
    if any(
        not isinstance(record, RoboticsRecord) or record.evaluation is None for record in records
    ):
        raise ValueError("a report cannot mix Workflow and robotics evaluation records")
    return _build_robotics_report(
        records,
        model=model,
        config_digest=config_digest,
        code_sha=code_sha,
        decoding=decoding,
        robotics_schedule=robotics_schedule,
    )


def format_report_markdown(report):
    if report.get("type") == "robotics_ensemble":
        from alphaapollo.workflows._robotics.ensemble import format_robotics_ensemble_report

        return format_robotics_ensemble_report(report)
    return _format_robotics_report_markdown(report)


def every_run_failed(report):
    if report.get("type") == "robotics_ensemble":
        return report.get("status") != "COMPLETE"
    if report.get("status") == "no_validated_records":
        return True
    total = int((report.get("provenance") or {}).get("n_records", 0))
    invalid = sum(int(s.get("invalid_episodes", 0)) for s in (report.get("suites") or {}).values())
    return total == 0 or invalid == total
