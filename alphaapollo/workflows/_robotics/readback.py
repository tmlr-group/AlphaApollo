"""One file readback contract for reports and the independently owned viewer."""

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
