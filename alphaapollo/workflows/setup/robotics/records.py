"""Robotics result contract and verified historical evidence readback."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.planning.manifests import (
    EpisodeEvidenceRejection,
    EpisodeProjection,
    EvaluationEvidence,
    RoboticsRunManifest,
    build_episode_evidence_payload,
    robot_episode_fingerprint,
    robot_episode_plan_digest,
    validate_episode_evidence,
)
from alphaapollo.records.trajectory.metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
)
from alphaapollo.records.workflow.storage import _write_json

ROBOTICS_RESULT_SCHEMA_VERSION = 8
_PLAN_MODE_FIELDS = ("plan_mode", "n_branches", "vote", "retries_exhausted")


@dataclass(frozen=True, slots=True)
class RoboticsRecord:
    """Independent Robotics result envelope; legacy measurement columns retain v7 readback."""

    problem_id: str
    problem_index: int
    condition: str
    seed: int
    final_answer: str | None
    correct: bool | None
    verdict: str
    certified: bool = field(default=False, kw_only=True)
    rounds: int
    unreadable_verifier_outputs: int = field(default=0, kw_only=True)
    repeated_steps: int = field(default=0, kw_only=True)
    termination_reason: str
    output_truncated: bool = field(default=False, kw_only=True)
    solver_tool_calls: int
    verifier_tool_calls: int
    solver_tool_failures: int
    verifier_tool_failures: int
    solver_python_tool_failures: int = field(default=0, kw_only=True)
    verifier_python_tool_failures: int = field(default=0, kw_only=True)
    solver_python_tool_repairs: int = field(default=0, kw_only=True)
    verifier_python_tool_repairs: int = field(default=0, kw_only=True)
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    trajectory_location: str
    resumed: bool
    plan_mode: str | None = None
    n_branches: int | None = None
    vote: dict[str, Any] | None = None
    retries_exhausted: tuple[str, ...] | None = None
    metrics_evidence_status: str = field(default=METRICS_EVIDENCE_COMPLETE, kw_only=True)
    metrics_evidence_gaps: tuple[str, ...] = field(default=(), kw_only=True)
    evaluation: EvaluationEvidence | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.evaluation is not None and not isinstance(self.evaluation, EvaluationEvidence):
            raise TypeError("evaluation must be EvaluationEvidence or None")
        if self.metrics_evidence_status not in {
            METRICS_EVIDENCE_COMPLETE,
            METRICS_EVIDENCE_PARTIAL,
            METRICS_EVIDENCE_UNAVAILABLE,
        }:
            raise ValueError(f"invalid metrics evidence status {self.metrics_evidence_status!r}")
        if isinstance(self.metrics_evidence_gaps, (str, bytes)):
            raise TypeError("metrics_evidence_gaps must be a sequence of strings")
        gaps = tuple(self.metrics_evidence_gaps)
        if any(not isinstance(gap, str) or not gap for gap in gaps):
            raise ValueError("metrics_evidence_gaps must contain non-empty strings")
        if self.metrics_evidence_status == METRICS_EVIDENCE_COMPLETE and gaps:
            raise ValueError("complete metrics evidence cannot declare gaps")
        object.__setattr__(self, "metrics_evidence_gaps", gaps)

    def to_json(self) -> dict[str, Any]:
        data = {key: getattr(self, key) for key in self.__slots__ if key != "resumed"}
        for key in _PLAN_MODE_FIELDS:
            if data.get(key) is None:
                data.pop(key, None)
        if not self.metrics_evidence_gaps:
            data.pop("metrics_evidence_gaps", None)
        if self.evaluation is None:
            data.pop("evaluation", None)
        else:
            data["evaluation"] = self.evaluation.to_json()
        return data


def _record_payload(
    record: RoboticsRecord,
    *,
    identity_digest: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        **record.to_json(),
        "result_schema_version": ROBOTICS_RESULT_SCHEMA_VERSION,
        "config_digest": identity_digest,
        "problem_fingerprint": fingerprint,
    }


def _run_record_from_data(data: Mapping[str, Any], *, resumed: bool) -> RoboticsRecord:
    return RoboticsRecord(
        problem_id=data["problem_id"],
        problem_index=data["problem_index"],
        condition=data["condition"],
        seed=data["seed"],
        final_answer=data["final_answer"],
        correct=data["correct"],
        verdict=data["verdict"],
        certified=data.get("certified", False),
        rounds=data["rounds"],
        unreadable_verifier_outputs=data["unreadable_verifier_outputs"],
        repeated_steps=data["repeated_steps"],
        termination_reason=data["termination_reason"],
        output_truncated=data["output_truncated"],
        solver_tool_calls=data["solver_tool_calls"],
        verifier_tool_calls=data["verifier_tool_calls"],
        solver_tool_failures=data["solver_tool_failures"],
        verifier_tool_failures=data["verifier_tool_failures"],
        solver_python_tool_failures=data["solver_python_tool_failures"],
        verifier_python_tool_failures=data["verifier_python_tool_failures"],
        solver_python_tool_repairs=data["solver_python_tool_repairs"],
        verifier_python_tool_repairs=data["verifier_python_tool_repairs"],
        prompt_tokens=data["prompt_tokens"],
        completion_tokens=data["completion_tokens"],
        wall_seconds=data["wall_seconds"],
        trajectory_location=data["trajectory_location"],
        resumed=resumed,
        plan_mode=data.get("plan_mode"),
        n_branches=data.get("n_branches"),
        vote=data.get("vote"),
        retries_exhausted=(
            tuple(data["retries_exhausted"]) if data.get("retries_exhausted") else None
        ),
        metrics_evidence_status=data.get("metrics_evidence_status", METRICS_EVIDENCE_COMPLETE),
        metrics_evidence_gaps=tuple(data.get("metrics_evidence_gaps", ())),
        evaluation=_evaluation_evidence_from_json(data.get("evaluation")),
    )


def write_robotics_run_manifest(
    path: Path,
    manifest: RoboticsRunManifest,
    *,
    allow_existing: bool = True,
) -> str:
    """Atomically publish one resolved manifest without replacing a conflict.

    A fully flushed temporary inode is linked into place with no replacement.
    Concurrent writers can therefore publish the same identity idempotently
    when ``allow_existing`` is true, while a different identity fails without
    ever exposing a partial document. Non-resumable real runs set
    ``allow_existing`` false so only one process can reserve the output root.
    """

    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    if not isinstance(manifest, RoboticsRunManifest):
        raise TypeError("manifest must be a RoboticsRunManifest")
    if not isinstance(allow_existing, bool):
        raise TypeError("allow_existing must be a bool")
    payload = manifest.to_json()
    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    def verify_existing() -> None:
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"existing RunManifest is unreadable: {exc}") from exc
        try:
            existing_canonical = json.dumps(
                existing,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"existing RunManifest is unreadable: {exc}") from exc
        if existing_canonical != canonical_payload:
            raise ValueError("existing RunManifest conflicts with the resolved run identity")

    if path.exists():
        if not allow_existing:
            raise ValueError("RunManifest already exists for a non-resumable run")
        verify_existing()
        return manifest.digest

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if not allow_existing:
                raise ValueError("RunManifest already exists for a non-resumable run") from None
            verify_existing()
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return manifest.digest


def write_robot_episode_evidence(
    path: Path,
    result: object,
    *,
    evaluator_identity: str,
) -> str:
    """Persist one complete robot Episode trace and return its file digest.

    The trace is the evidence referenced by the canonical ``RoboticsRecord``. Keeping
    this write beside ``result.json`` persistence gives resume one lifecycle to
    validate instead of a second robotics-only cache.
    """

    from alphaapollo.domains.robotics.planning import EpisodeResult

    if not isinstance(result, EpisodeResult):
        raise TypeError("result must be an EpisodeResult")
    if not isinstance(evaluator_identity, str) or not evaluator_identity:
        raise ValueError("evaluator_identity must be a non-empty string")
    _write_json(
        path,
        build_episode_evidence_payload(
            result,
            evaluator_identity=evaluator_identity,
        ),
        indent=None,
    )
    return _file_sha256(path)


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise OSError(f"could not read persisted evidence {path}: {exc}") from exc


def _evaluation_evidence_from_json(value: object) -> EvaluationEvidence | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("evaluation evidence must be a mapping")
    return EvaluationEvidence.from_json(value)


def _robot_episode_record_fields(projection: EpisodeProjection) -> dict[str, Any]:
    """Project Episode-owned score fields for both persistence and verified readback."""
    return {
        "problem_id": projection.episode_id,
        "condition": "robotics_evaluation",
        "seed": projection.reset_seed,
        "final_answer": None,
        "correct": projection.correct,
        "verdict": projection.verdict,
        "certified": False,
        "rounds": projection.driver_calls,
        "unreadable_verifier_outputs": 0,
        "repeated_steps": projection.repeated_driver_calls,
        "termination_reason": projection.terminal_reason,
        "output_truncated": False,
        "solver_tool_calls": projection.action_calls,
        "verifier_tool_calls": 0,
        "solver_tool_failures": projection.action_failures,
        "verifier_tool_failures": 0,
        "solver_python_tool_failures": 0,
        "verifier_python_tool_failures": 0,
        "solver_python_tool_repairs": 0,
        "verifier_python_tool_repairs": 0,
        "prompt_tokens": projection.prompt_tokens,
        "completion_tokens": projection.completion_tokens,
        "metrics_evidence_status": METRICS_EVIDENCE_UNAVAILABLE,
        "metrics_evidence_gaps": (),
    }


def _robot_episode_projection_matches(
    record: RoboticsRecord, stored: Mapping[str, Any], projection: EpisodeProjection
) -> bool:
    """Compare the score row with the projection already validated by the reader."""
    evaluation = record.evaluation
    if evaluation is None:
        return False
    if any(
        not _projection_value_matches(getattr(record, key), expected)
        for key, expected in _robot_episode_record_fields(projection).items()
    ):
        return False
    expected_evaluation = projection.evaluation_evidence(
        suite_task_count=evaluation.suite_task_count,
        rollouts_per_task=evaluation.rollouts_per_task,
        formal_suites=evaluation.formal_suites,
        evidence_digest=evaluation.evidence_digest,
    )
    return expected_evaluation == evaluation and _projection_value_matches(
        stored.get("error"),
        projection.error,
    )


def _projection_value_matches(actual: object, expected: object) -> bool:
    return type(actual) is type(expected) and actual == expected


def write_run_record(
    path: Path,
    record: RoboticsRecord,
    *,
    identity_digest: str,
    fingerprint: str,
    evaluator_identity: str | None = None,
    error: str | None = None,
) -> None:
    """Persist any RoboticsRecord through the canonical result schema."""

    payload = _record_payload(record, identity_digest=identity_digest, fingerprint=fingerprint)
    if evaluator_identity is not None:
        if not isinstance(evaluator_identity, str) or not evaluator_identity:
            raise ValueError("evaluator_identity must be a non-empty string")
        payload["evaluator_identity"] = evaluator_identity
    if error is not None:
        payload["error"] = error
    _write_json(path, payload)


@dataclass(frozen=True)
class EpisodeReadback:
    """Verified record and optional Robotics evidence, or a structured rejection."""

    record: RoboticsRecord | None = None
    projection: EpisodeProjection | None = None
    accounting: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    rejection: EpisodeEvidenceRejection | None = None


@dataclass(frozen=True, slots=True)
class _EpisodeRecordContext:
    """Complete plan-derived expectations that an Episode cannot establish itself."""

    problem_index: int
    suite_task_count: int
    rollouts_per_task: int
    formal_suites: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, minimum in (
            ("problem_index", 0),
            ("suite_task_count", 1),
            ("rollouts_per_task", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an int >= {minimum}")
        if type(self.formal_suites) is not tuple:
            raise TypeError("formal_suites must be a tuple")
        if any(not isinstance(suite, str) or not suite.strip() for suite in self.formal_suites):
            raise ValueError("formal_suites must contain non-empty strings")
        if len(set(self.formal_suites)) != len(self.formal_suites):
            raise ValueError("formal_suites must be unique")

    def matches(self, record: RoboticsRecord) -> bool:
        evaluation = record.evaluation
        return evaluation is not None and all(
            _projection_value_matches(actual, expected)
            for actual, expected in (
                (record.problem_index, self.problem_index),
                (evaluation.suite_task_count, self.suite_task_count),
                (evaluation.rollouts_per_task, self.rollouts_per_task),
                (evaluation.formal_suites, self.formal_suites),
            )
        )


def load_run_record(
    path: Path,
    *,
    problem_id: str,
    identity_digest: str,
    fingerprint: str,
    evaluator_identity: str | None = None,
    expected_trajectory_location: str | Path | None = None,
    expected_problem_index: int | None = None,
    expected_suite_task_count: int | None = None,
    expected_rollouts_per_task: int | None = None,
    expected_formal_suites: tuple[str, ...] | None = None,
    allow_relocated_evidence: bool = False,
) -> RoboticsRecord | None:
    """Return a verified record, or a cache miss for rejected persisted data."""
    episode_context = None
    if (
        expected_problem_index is not None
        and expected_suite_task_count is not None
        and expected_rollouts_per_task is not None
        and expected_formal_suites is not None
    ):
        try:
            episode_context = _EpisodeRecordContext(
                problem_index=expected_problem_index,
                suite_task_count=expected_suite_task_count,
                rollouts_per_task=expected_rollouts_per_task,
                formal_suites=expected_formal_suites,
            )
        except (TypeError, ValueError):
            return None
    elif any(
        value is not None
        for value in (
            expected_problem_index,
            expected_suite_task_count,
            expected_rollouts_per_task,
            expected_formal_suites,
        )
    ):
        return None
    return _read_run_record(
        path,
        problem_id=problem_id,
        identity_digest=identity_digest,
        fingerprint=fingerprint,
        evaluator_identity=evaluator_identity,
        expected_trajectory_location=expected_trajectory_location,
        episode_context=episode_context,
        allow_relocated_evidence=allow_relocated_evidence,
    ).record


def _read_run_record(
    path: Path,
    *,
    problem_id: str,
    identity_digest: str,
    fingerprint: str,
    evaluator_identity: str | None = None,
    expected_trajectory_location: str | Path | None = None,
    episode_context: _EpisodeRecordContext | None = None,
    allow_relocated_evidence: bool = False,
) -> EpisodeReadback:
    """Read each file once; hash and validate the exact same evidence bytes.

    Cache callers discard rejection details. Reports retain them and may explicitly
    relocate evidence, without following an absolute path from the stored record.
    Optional execution accounting is computed only by the Episode report adapter.
    """

    def reject(code: str, location: str) -> EpisodeReadback:
        return EpisodeReadback(rejection=EpisodeEvidenceRejection(code, location))

    try:
        data = json.loads(path.read_bytes())
    except FileNotFoundError:
        return reject("missing_record", "result.json")
    except OSError:
        return reject("unreadable_record", "result.json")
    except (ValueError, UnicodeError):
        return reject("invalid_json", "result.json")
    if not isinstance(data, Mapping):
        return reject("invalid_record", "result.json")
    if (
        not _record_schema_compatible(data)
        or data.get("problem_id") != problem_id
        or data.get("config_digest") != identity_digest
        or data.get("problem_fingerprint") != fingerprint
        or (evaluator_identity is not None and data.get("evaluator_identity") != evaluator_identity)
    ):
        return reject("record_identity_mismatch", "result.json")
    try:
        record = _run_record_from_data(data, resumed=True)
    except (KeyError, TypeError, ValueError):
        return reject("invalid_record", "result.json")
    if record.evaluation is None:
        return reject("invalid_record", "result.json.evaluation")
    if episode_context is None or not episode_context.matches(record):
        return reject("record_projection_mismatch", "result.json.evaluation")
    seconds = record.wall_seconds
    if (
        type(seconds) not in {int, float}
        or seconds < 0
        or (isinstance(seconds, float) and not math.isfinite(seconds))
    ):
        return reject("invalid_duration", "result.json.wall_seconds")
    try:
        evidence_path = Path(record.trajectory_location)
        if expected_trajectory_location is not None:
            expected_path = Path(expected_trajectory_location).resolve()
            if not allow_relocated_evidence and evidence_path.resolve() != expected_path:
                return reject("evidence_location_mismatch", "result.json.trajectory_location")
            evidence_path = expected_path
    except (OSError, RuntimeError, TypeError, ValueError):
        return reject("invalid_location", "result.json.trajectory_location")
    try:
        content = evidence_path.read_bytes()
    except FileNotFoundError:
        return reject("missing_evidence", "episode.json")
    except OSError:
        return reject("unreadable_evidence", "episode.json")
    try:
        evidence = json.loads(content)
    except (ValueError, UnicodeError):
        return reject("invalid_json", "episode.json")
    stored_evaluator = data.get("evaluator_identity")
    if stored_evaluator is not None and (
        not isinstance(stored_evaluator, str) or not stored_evaluator.strip()
    ):
        return reject("record_identity_mismatch", "result.json.evaluator_identity")
    projection = validate_episode_evidence(
        evidence, expected_fingerprint=fingerprint, evaluator_identity=stored_evaluator
    )
    if isinstance(projection, EpisodeEvidenceRejection):
        return EpisodeReadback(rejection=projection)
    if hashlib.sha256(content).hexdigest() != record.evaluation.evidence_digest:
        return reject("digest_mismatch", "result.json.evaluation.evidence_digest")
    if projection.episode_id != problem_id or not _robot_episode_projection_matches(
        record, data, projection
    ):
        return reject("record_projection_mismatch", "result.json")
    return EpisodeReadback(record=record, evidence=evidence, projection=projection)


def read_episode(
    root: Path, entry: dict, *, manifest_digest: str, evaluator_identity: str
) -> EpisodeReadback:
    """Paths come from the persisted plan, relative to its current root.

    Absolute locations inside legacy RoboticsRecords are never followed. The original
    evidence bytes must still match the record's digest after relocation.
    """

    def reject(code: str, path: str) -> EpisodeReadback:
        return EpisodeReadback(rejection=EpisodeEvidenceRejection(code, path))

    root = root.resolve()
    locations = {}
    for name in ("result", "evidence"):
        try:
            relative = Path(entry[name])
            location = (root / relative).resolve()
        except (OSError, RuntimeError, TypeError, ValueError):
            return reject("unsafe_location", name)
        if relative.is_absolute() or not location.is_relative_to(root):
            return reject("unsafe_location", name)
        locations[name] = location
    try:
        episode_context = _EpisodeRecordContext(
            problem_index=entry["index"],
            suite_task_count=entry["suite_task_count"],
            rollouts_per_task=entry["rollouts_per_task"],
            formal_suites=tuple(entry["formal_suites"]),
        )
    except (TypeError, ValueError):
        return reject("record_projection_mismatch", "result.json.evaluation")
    result = _read_run_record(
        locations["result"],
        problem_id=entry["episode"]["episode_id"],
        identity_digest=manifest_digest,
        fingerprint=entry["fingerprint"],
        evaluator_identity=evaluator_identity,
        expected_trajectory_location=locations["evidence"],
        episode_context=episode_context,
        allow_relocated_evidence=True,
    )
    if result.rejection is not None:
        return result
    from alphaapollo.domains.robotics.planning.accounting import project_robotics_accounting

    return replace(
        result,
        record=replace(result.record, trajectory_location=entry["evidence"]),
        accounting=project_robotics_accounting(result.evidence),
    )


def _robotics_plan_settings(manifest: Mapping[str, Any]) -> dict[str, Any]:
    profile = manifest["profile"]["resolved"]
    memory = manifest["method"].get("memory")
    return {
        "seed_base": profile["simulator_seed"],
        "rollouts_per_task": profile["rollouts_per_task"],
        "decoding": {key: profile[key] for key in ("prediction_horizon", "replan_steps")},
        "memory_policy": "off" if memory is None else "legacy_diagnostic",
        "memory": None
        if memory is None
        else {
            key: memory.get(key, False if key == "cross_run" else None)
            for key in ("mode", "cross_run", "profile", "top_k", "outcome_projection")
        },
    }


def write_robotics_episode_plan(
    root: Path, entries: list[dict[str, Any]], manifest: RoboticsRunManifest
) -> None:
    """Publish the complete plan before execution, using resolved manifest settings."""
    _write_json(
        root / "episode_plan.json",
        {
            "schema_version": 1,
            "run_manifest_digest": manifest.digest,
            "entries": entries,
            **_robotics_plan_settings(manifest.to_json()),
        },
    )


def _robotics_plan_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def robotics_episode_schedule(entries: list[dict]) -> tuple:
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


def read_robotics_episode_plan(root: Path) -> tuple[dict, dict]:
    """Verify the complete planned schedule against its existing RunManifest."""
    manifest = json.loads((root / "run_manifest.json").read_bytes())
    plan = json.loads((root / "episode_plan.json").read_bytes())
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("unsupported Episode plan")
    if plan.get("run_manifest_digest") != _robotics_plan_digest(manifest):
        raise ValueError("Episode plan RunManifest digest mismatch")
    entries = plan.get("entries")
    if not isinstance(entries, list) or len(entries) != manifest["schedule"]["episode_count"]:
        raise ValueError("Episode plan count differs from RunManifest")
    if robot_episode_plan_digest([entry["episode"] for entry in entries]) != manifest[
        "schedule"
    ].get("episode_specs_sha256"):
        raise ValueError("Episode plan inputs differ from RunManifest")
    schedule = robotics_episode_schedule(entries)
    if (
        len({row[0] for row in schedule}) != len(schedule)
        or _robotics_plan_digest(schedule) != manifest["schedule"]["schedule_sha256"]
    ):
        raise ValueError("Episode plan schedule differs from RunManifest")
    if any(plan[key] != value for key, value in _robotics_plan_settings(manifest).items()):
        raise ValueError("Episode plan report configuration differs from RunManifest")
    profile = manifest["profile"]["resolved"]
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
        cache_key = _robotics_plan_digest(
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


def robotics_artifact_coverage(evidence: dict, artifact_root: Path | None) -> dict:
    """Verify referenced artifact bytes without opening a writable ArtifactStore."""
    references: dict[str, set[str]] = {}

    def visit(value):
        if isinstance(value, dict):
            identity, digest = value.get("id"), value.get("hash")
            if isinstance(identity, str) and isinstance(digest, str) and len(digest) == 64:
                references.setdefault(identity, set()).add(digest)
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(evidence)
    rows = []
    for identity, digests in sorted(references.items()):
        status = "unavailable"
        if digests != {identity} or any(c not in "0123456789abcdef" for c in identity):
            status = "invalid_reference"
        elif artifact_root is not None:
            location = artifact_root / identity[:2] / identity
            try:
                if not location.resolve().is_relative_to(artifact_root.resolve()):
                    status = "invalid_location"
                else:
                    status = (
                        "available" if _file_sha256(location) == identity else "digest_mismatch"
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


def _record_schema_compatible(data: Mapping[str, Any]) -> bool:
    # v7 is historical shared-ledger output; v8 is independently versioned.
    # Evidence validation and current manifest identity still gate resume.
    return type(data.get("result_schema_version")) is int and data["result_schema_version"] in {
        7,
        ROBOTICS_RESULT_SCHEMA_VERSION,
    }


def robotics_episode_to_run_record(
    result: object,
    *,
    problem_index: int,
    suite_task_count: int,
    rollouts_per_task: int,
    formal_suites: Sequence[str],
    evidence_digest: str,
    trajectory_location: str | Path,
    wall_seconds: float,
) -> RoboticsRecord:
    """Adapt a common robot Episode result to Apollo's canonical score row."""

    from alphaapollo.domains.robotics.planning.manifests import project_episode_result

    projection = project_episode_result(result)  # type: ignore[arg-type]
    evidence = projection.evaluation_evidence(
        suite_task_count=suite_task_count,
        rollouts_per_task=rollouts_per_task,
        formal_suites=tuple(formal_suites),
        evidence_digest=evidence_digest,
    )
    return RoboticsRecord(
        **_robot_episode_record_fields(projection),
        problem_index=problem_index,
        wall_seconds=wall_seconds,
        trajectory_location=str(Path(trajectory_location).resolve()),
        resumed=False,
        evaluation=evidence,
    )
