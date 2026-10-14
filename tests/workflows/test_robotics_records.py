from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.workflows._robotics.records import RoboticsRunManifest, write_robotics_run_manifest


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

    from alphaapollo.workflows._robotics.records import robotics_artifact_coverage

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
    from alphaapollo.workflows._robotics.records import read_robotics_episode_plan
    from tests.workflows.test_robotics_report import _run

    root, _ = _run(tmp_path)
    manifest, plan = read_robotics_episode_plan(root)
    return root, manifest, plan["entries"][0]


def _load_episode_cache(root, manifest, entry, *, evaluator=True, **expected_changes):
    from alphaapollo.workflows._robotics.records import load_run_record

    expected = {
        "expected_problem_index": entry["index"],
        "expected_suite_task_count": entry["suite_task_count"],
        "expected_rollouts_per_task": entry["rollouts_per_task"],
        "expected_formal_suites": tuple(entry["formal_suites"]),
        **expected_changes,
    }
    return load_run_record(
        root / entry["result"],
        problem_id=entry["episode"]["episode_id"],
        identity_digest=entry["episode"]["run_manifest_digest"],
        fingerprint=entry["fingerprint"],
        evaluator_identity=manifest["evaluator"]["identity"] if evaluator else None,
        expected_trajectory_location=root / entry["evidence"],
        **expected,
    )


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

    from alphaapollo.workflows._robotics.records import read_episode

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
    from alphaapollo.workflows._robotics.records import read_episode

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
    from alphaapollo.workflows._robotics.records import read_robotics_episode_plan

    root, _, _ = _saved_episode(tmp_path)
    path = root / "episode_plan.json"
    plan = json.loads(path.read_bytes())
    del plan[field]
    path.write_text(json.dumps(plan))
    with pytest.raises((KeyError, ValueError)):
        read_robotics_episode_plan(root)


@pytest.mark.parametrize("schema_version", [7, 8])
@pytest.mark.parametrize("outcome", ["success", "failure", "invalid"])
def test_episode_record_serialization_and_readback_keep_the_scoring_contract(
    tmp_path, outcome, schema_version
):
    """Constructed controller results pin the stored fields independently of the mapper."""
    from dataclasses import replace

    from alphaapollo.reasoning.robotics.controller import DriverDecision, run_robot_episode
    from alphaapollo.reasoning.robotics.manifests import robot_episode_fingerprint
    from alphaapollo.workflows._robotics.records import (
        load_run_record,
        robotics_episode_to_run_record,
        write_robot_episode_evidence,
        write_run_record,
    )
    from tests.reasoning.robotics.test_controller import _action, _backend, _Driver, _transition
    from tests.reasoning.robotics.test_manifests import _reset_failure

    result = _reset_failure()
    invalid = outcome == "invalid"
    if not invalid:
        result = run_robot_episode(
            result.spec,
            _Driver(
                DriverDecision(
                    actions=(_action("a"), _action("b")),
                    usage={"prompt_tokens": 3, "completion_tokens": 2},
                )
            ),
            _backend(
                _transition(1),
                _transition(2),
                _transition(3, success=True if outcome == "success" else None),
            ),
        )
    evidence_path = tmp_path / "episode.json"
    digest = write_robot_episode_evidence(
        evidence_path, result, evaluator_identity="test-evaluator"
    )
    record = robotics_episode_to_run_record(
        result,
        problem_index=3,
        suite_task_count=4,
        rollouts_per_task=2,
        formal_suites=(),
        evidence_digest=digest,
        trajectory_location=evidence_path,
        wall_seconds=1.25,
    )
    expected = {
        "problem_id": "run:suite:000:000",
        "problem_index": 3,
        "condition": "robotics_evaluation",
        "seed": 7,
        "final_answer": None,
        "correct": None if invalid else outcome == "success",
        "verdict": outcome,
        "certified": False,
        "rounds": 0 if invalid else 2,
        "unreadable_verifier_outputs": 0,
        "repeated_steps": 0 if invalid else 1,
        "termination_reason": {
            "success": "task_success",
            "failure": "policy_horizon_exhausted",
            "invalid": "reset_error",
        }[outcome],
        "output_truncated": False,
        "solver_tool_calls": 0 if invalid else 3,
        "verifier_tool_calls": 0,
        "solver_tool_failures": 0,
        "verifier_tool_failures": 0,
        "solver_python_tool_failures": 0,
        "verifier_python_tool_failures": 0,
        "solver_python_tool_repairs": 0,
        "verifier_python_tool_repairs": 0,
        "prompt_tokens": 0 if invalid else 6,
        "completion_tokens": 0 if invalid else 4,
        "wall_seconds": 1.25,
        "trajectory_location": str(evidence_path.resolve()),
        "metrics_evidence_status": "unavailable",
        "evaluation": {
            "profile_id": "profile-v1",
            "profile_digest": "a" * 64,
            "suite": "suite",
            "task_uid": "suite:0:task",
            "task_index": 0,
            "rollout_index": 0,
            "initial_state_index": 0,
            "driver_identity": "fake-v1",
            "requested_scope": "diagnostic",
            "run_manifest_digest": "b" * 64,
            "validity": "SYSTEM_INVALID" if invalid else "VALID",
            "invalid_reason": "RuntimeError: reset failed" if invalid else None,
            "formal_scope": False,
            "suite_task_count": 4,
            "rollouts_per_task": 2,
            "formal_suites": (),
            "evidence_digest": digest,
        },
    }
    assert record.to_json() == expected
    fingerprint = robot_episode_fingerprint(result.spec.to_dict())
    record_path = tmp_path / "result.json"
    write_run_record(
        record_path,
        record,
        identity_digest="b" * 64,
        fingerprint=fingerprint,
        evaluator_identity="test-evaluator",
        error=result.error,
    )
    expected.update(
        result_schema_version=8,
        config_digest="b" * 64,
        problem_fingerprint=fingerprint,
        evaluator_identity="test-evaluator",
    )
    if invalid:
        expected["error"] = "RuntimeError: reset failed"
    assert json.loads(record_path.read_bytes()) == json.loads(json.dumps(expected))
    if schema_version == 7:
        expected["result_schema_version"] = 7
        record_path.write_text(json.dumps(expected))
    assert load_run_record(
        record_path,
        problem_id=result.spec.episode_id,
        identity_digest="b" * 64,
        fingerprint=fingerprint,
        evaluator_identity="test-evaluator",
        expected_trajectory_location=evidence_path,
        expected_problem_index=3,
        expected_suite_task_count=4,
        expected_rollouts_per_task=2,
        expected_formal_suites=(),
    ) == replace(record, resumed=True)


@pytest.mark.parametrize(
    "missing",
    ["all", "problem_index", "suite_task_count", "rollouts_per_task", "formal_suites"],
)
def test_episode_cache_requires_complete_external_context(tmp_path, missing):
    root, manifest, entry = _saved_episode(tmp_path)
    fields = ("problem_index", "suite_task_count", "rollouts_per_task", "formal_suites")
    changes = {f"expected_{field}": None for field in fields if missing in {"all", field}}
    assert _load_episode_cache(root, manifest, entry, **changes) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"expected_problem_index": False},
        {"expected_suite_task_count": True},
        {"expected_rollouts_per_task": True},
        {"expected_formal_suites": []},
    ],
)
def test_episode_cache_does_not_coerce_expected_context_types(tmp_path, changes):
    root, manifest, entry = _saved_episode(tmp_path)
    assert _load_episode_cache(root, manifest, entry, **changes) is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("problem_index", False),
        ("correct", 1),
        ("rounds", True),
        ("repeated_steps", False),
        ("output_truncated", 0),
        ("solver_tool_failures", False),
        ("prompt_tokens", False),
    ],
)
def test_episode_record_rejects_bool_int_substitution_in_cache_and_report(tmp_path, field, value):
    from alphaapollo.workflows._robotics.records import read_episode

    root, manifest, entry = _saved_episode(tmp_path)
    path = root / entry["result"]
    row = json.loads(path.read_bytes())
    assert row[field] == value and type(row[field]) is not type(value)
    row[field] = value
    path.write_text(json.dumps(row))
    assert _load_episode_cache(root, manifest, entry) is None
    result = read_episode(
        root,
        entry,
        manifest_digest=entry["episode"]["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
    )
    assert result.rejection.code == "record_projection_mismatch"


def test_episode_readback_hashes_and_validates_one_read_of_each_file(tmp_path, monkeypatch):
    from alphaapollo.workflows._robotics.records import read_episode

    root, manifest, entry = _saved_episode(tmp_path)
    reads = {root / entry["result"]: 0, root / entry["evidence"]: 0}
    read_bytes = Path.read_bytes

    def count(path):
        reads[path] += 1
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", count)
    result = read_episode(
        root,
        entry,
        manifest_digest=entry["episode"]["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
    )
    assert result.rejection is None
    assert set(reads.values()) == {1}
