"""Validate saved Robotics plans and Episode files for reports and viewers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.robotics.accounting import project_robotics_accounting
from alphaapollo.reasoning.robotics.manifests import (
    EpisodeEvidenceRejection,
    EpisodeProjection,
    robot_episode_fingerprint,
    robot_episode_plan_digest,
    validate_episode_evidence,
)
from alphaapollo.workflows.records import RunRecord, load_run_record


@dataclass(frozen=True)
class EpisodeReadback:
    record: RunRecord | None = None
    projection: EpisodeProjection | None = None
    accounting: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    rejection: EpisodeEvidenceRejection | None = None


def read_episode(
    root: Path, entry: dict, *, manifest_digest: str, evaluator_identity: str
) -> EpisodeReadback:
    """Paths come from the persisted plan, relative to its current root.

    Absolute locations inside legacy RunRecords are never followed. The original
    evidence bytes must still match the record's digest after relocation.
    """

    def reject(code: str, path: str) -> EpisodeReadback:
        return EpisodeReadback(rejection=EpisodeEvidenceRejection(code, path))

    locations = {}
    for name in ("result", "evidence"):
        relative = Path(entry[name])
        location = (root / relative).resolve()
        if relative.is_absolute() or not location.is_relative_to(root.resolve()):
            return reject("unsafe_location", name)
        locations[name] = location
    try:
        content = locations["evidence"].read_bytes()
    except OSError:
        return reject("missing_evidence", "episode.json")
    try:
        evidence = json.loads(content)
    except (ValueError, UnicodeError):
        return reject("invalid_json", "episode.json")
    projection = validate_episode_evidence(
        evidence, expected_fingerprint=entry["fingerprint"], evaluator_identity=evaluator_identity
    )
    if isinstance(projection, EpisodeEvidenceRejection):
        return EpisodeReadback(rejection=projection)
    try:
        row = json.loads(locations["result"].read_bytes())
    except OSError:
        return reject("missing_record", "result.json")
    except (ValueError, UnicodeError):
        return reject("invalid_json", "result.json")
    if not isinstance(row, dict) or not isinstance(row.get("evaluation"), dict):
        return reject("invalid_record", "result.json")
    if row["evaluation"].get("evidence_digest") != hashlib.sha256(content).hexdigest():
        return reject("digest_mismatch", "result.json.evaluation.evidence_digest")
    record = load_run_record(
        locations["result"],
        problem_id=entry["episode"]["episode_id"],
        identity_digest=manifest_digest,
        fingerprint=entry["fingerprint"],
        evaluator_identity=evaluator_identity,
        expected_trajectory_location=locations["evidence"],
        expected_problem_index=entry["index"],
        expected_suite_task_count=entry["suite_task_count"],
        expected_rollouts_per_task=entry["rollouts_per_task"],
        expected_formal_suites=tuple(entry["formal_suites"]),
        allow_relocated_evidence=True,
    )
    if record is None:
        return reject("record_projection_mismatch", "result.json")
    return EpisodeReadback(
        record=replace(record, trajectory_location=entry["evidence"]),
        projection=projection,
        evidence=evidence,
        accounting=project_robotics_accounting(evidence),
    )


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
