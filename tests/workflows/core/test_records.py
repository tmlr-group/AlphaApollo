from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.workflows.records import (
    RoboticsRunManifest,
    write_robotics_run_manifest,
)


def _manifest(**changes: object) -> RoboticsRunManifest:
    values: dict[str, object] = {
        "requested_scope": "diagnostic",
        "profile": {"id": "libero-profile", "digest": "a" * 64},
        "dataset": {"materialized_digest": "b" * 64},
        "evaluator": {"identity": "robot-evaluator-v1"},
        "schedule": {"digest": "c" * 64, "episodes": 1},
        "adapter": {"id": "libero-openpi", "source_revision": "deadbeef"},
        "deployment": {
            "type": "openpi",
            "lifecycle": "managed",
            "checkpoint_identity_verified": False,
        },
        "backend": {"type": "libero", "suite_version": "v1"},
        "method": {"type": "direct", "prediction_horizon": 10},
    }
    values.update(changes)
    return RoboticsRunManifest(**values)  # type: ignore[arg-type]


def test_run_manifest_write_is_idempotent_and_conflict_safe(tmp_path: Path) -> None:
    path = tmp_path / "run_manifest.json"
    manifest = _manifest()

    assert write_robotics_run_manifest(path, manifest) == manifest.digest
    first_bytes = path.read_bytes()
    assert write_robotics_run_manifest(path, manifest) == manifest.digest
    assert path.read_bytes() == first_bytes
    with pytest.raises(ValueError, match="non-resumable"):
        write_robotics_run_manifest(path, manifest, allow_existing=False)
    assert json.loads(path.read_text(encoding="utf-8"))["method_identity"] == (
        manifest.method_identity
    )

    with pytest.raises(ValueError, match="conflicts"):
        write_robotics_run_manifest(
            path,
            _manifest(method={"type": "agentic", "prediction_horizon": 10}),
        )
    assert path.read_bytes() == first_bytes


def test_artifact_integrity_distinguishes_unavailable_missing_and_corrupt(tmp_path):
    import hashlib

    from alphaapollo.workflows.records import robotics_artifact_coverage

    content = b"constructed artifact bytes"
    digest = hashlib.sha256(content).hexdigest()
    evidence = {"observation": {"artifact_refs": [{"id": digest, "hash": digest}]}}
    assert robotics_artifact_coverage(evidence, None)["references"][0]["status"] == "unavailable"
    assert robotics_artifact_coverage(evidence, tmp_path)["references"][0]["status"] == "missing"
    path = tmp_path / digest[:2] / digest
    path.parent.mkdir()
    path.write_bytes(content)
    assert robotics_artifact_coverage(evidence, tmp_path)["status"] == "complete"
    path.write_bytes(b"corrupt")
    assert (
        robotics_artifact_coverage(evidence, tmp_path)["references"][0]["status"]
        == "digest_mismatch"
    )
    assert path.read_bytes() == b"corrupt"  # Reporting never repairs evidence.


def _saved_episode(tmp_path):
    from alphaapollo.workflows.records import read_robotics_episode_plan
    from tests.workflows.test_robotics_report import _run

    root, _ = _run(tmp_path)
    manifest, plan = read_robotics_episode_plan(root)
    return root, manifest, plan["entries"][0]


def _load_episode_cache(root, manifest, entry, *, evaluator=True):
    from alphaapollo.workflows.records import load_run_record

    return load_run_record(
        root / entry["result"],
        problem_id=entry["episode"]["episode_id"],
        identity_digest=entry["episode"]["run_manifest_digest"],
        fingerprint=entry["fingerprint"],
        evaluator_identity=manifest["evaluator"]["identity"] if evaluator else None,
        expected_trajectory_location=root / entry["evidence"],
        expected_problem_index=entry["index"],
        expected_suite_task_count=entry["suite_task_count"],
        expected_rollouts_per_task=entry["rollouts_per_task"],
        expected_formal_suites=tuple(entry["formal_suites"]),
    )


@pytest.mark.parametrize("consumer", ["cache", "report"])
def test_episode_consumers_read_each_file_and_validate_evidence_once(
    tmp_path, monkeypatch, consumer
):
    from collections import Counter

    import alphaapollo.workflows.records as records

    root, manifest, entry = _saved_episode(tmp_path)
    reads = Counter()
    validations = []
    read_bytes = Path.read_bytes
    validate = records.validate_episode_evidence

    def track_read(path):
        reads[path.resolve()] += 1
        return read_bytes(path)

    def track_validation(*args, **kwargs):
        validations.append(True)
        return validate(*args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", track_read)
    monkeypatch.setattr(records, "validate_episode_evidence", track_validation)
    if consumer == "cache":
        assert _load_episode_cache(root, manifest, entry) is not None
    else:
        result = records.read_episode(
            root,
            entry,
            manifest_digest=entry["episode"]["run_manifest_digest"],
            evaluator_identity=manifest["evaluator"]["identity"],
        )
        assert result.rejection is None
        assert result.accounting["status"] == "available"
    assert reads == {(root / entry[name]).resolve(): 1 for name in ("result", "evidence")}
    assert len(validations) == 1


def test_record_evaluator_must_match_evidence_without_an_expected_evaluator(tmp_path):
    root, manifest, entry = _saved_episode(tmp_path)
    assert _load_episode_cache(root, manifest, entry, evaluator=False) is not None
    path = root / entry["result"]
    row = json.loads(path.read_bytes())
    row["evaluator_identity"] = "another-evaluator"
    path.write_text(json.dumps(row))
    assert _load_episode_cache(root, manifest, entry, evaluator=False) is None


def test_relocated_episode_readback_does_not_relax_resume_paths(tmp_path):
    import shutil

    from alphaapollo.workflows.records import read_episode

    root, manifest, entry = _saved_episode(tmp_path)
    moved = tmp_path / "moved"
    shutil.move(root, moved)
    assert _load_episode_cache(moved, manifest, entry) is None
    result = read_episode(
        moved,
        entry,
        manifest_digest=entry["episode"]["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
    )
    assert result.rejection is None
    assert result.record.trajectory_location == entry["evidence"]


@pytest.mark.parametrize("unreadable", ["result", "evidence"])
def test_unreadable_episode_files_are_not_reported_as_missing(tmp_path, monkeypatch, unreadable):
    from alphaapollo.workflows.records import read_episode

    root, manifest, entry = _saved_episode(tmp_path)
    target = (root / entry[unreadable]).resolve()
    read_bytes = Path.read_bytes

    def deny(path):
        if path.resolve() == target:
            raise PermissionError("constructed inaccessible file")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", deny)
    result = read_episode(
        root,
        entry,
        manifest_digest=entry["episode"]["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
    )
    assert result.rejection.code == (
        "unreadable_record" if unreadable == "result" else "unreadable_evidence"
    )
    assert _load_episode_cache(root, manifest, entry) is None


@pytest.mark.parametrize("field", ["seed_base", "memory", "decoding"])
def test_saved_plan_requires_explicit_manifest_bound_settings(tmp_path, field):
    from alphaapollo.workflows.records import read_robotics_episode_plan

    root, _, _ = _saved_episode(tmp_path)
    path = root / "episode_plan.json"
    plan = json.loads(path.read_bytes())
    del plan[field]
    path.write_text(json.dumps(plan))
    with pytest.raises((KeyError, ValueError)):
        read_robotics_episode_plan(root)
