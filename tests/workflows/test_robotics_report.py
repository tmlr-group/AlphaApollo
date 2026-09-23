"""Constructed backends through production persistence; no real inference claimed."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys

import pytest

from alphaapollo.reasoning.robotics.accounting import project_robotics_accounting
from alphaapollo.reasoning.robotics.manifests import (
    project_episode_evidence,
    robot_episode_fingerprint,
)
from alphaapollo.workflows._robotics.readback import read_plan
from alphaapollo.workflows._robotics.report import build_evidence_report
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.report import main
from alphaapollo.workflows.robotics import run_robotics_evaluation
from tests.workflows.test_robotics_evaluation import _input, _raw_config


def _run(tmp_path):
    config = parse_run_config(_raw_config(tmp_path))
    report = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    return tmp_path / "output", report


@pytest.mark.parametrize("state,exit_code", [("complete", 0), ("empty", 1), ("no_plan", 2)])
def test_report_module_cli_reads_persisted_run(tmp_path, state, exit_code):
    root, online = _run(tmp_path)
    if state == "empty":
        shutil.rmtree(root / "episodes")
    elif state == "no_plan":
        (root / "episode_plan.json").unlink()
    output = tmp_path / "report"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.workflows.report",
            str(root),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == exit_code, completed.stderr
    if state == "no_plan":
        assert "Cannot reconstruct report" in completed.stderr
        assert not output.exists()
    else:
        report = json.loads((output / "report.json").read_text())
        assert report["coverage"]["expected"] == online["coverage"]["expected"]
        assert report["coverage"]["valid_success"] == (2 if state == "complete" else 0)
        assert (output / "report.md").is_file()


def test_online_offline_and_relocated_report_use_the_same_validated_projection(tmp_path):
    root, online = _run(tmp_path)
    offline = build_evidence_report(root, resumed_episode_ids=set())
    assert online == offline
    moved = tmp_path / "relocated"
    shutil.move(root, moved)
    relocated = build_evidence_report(moved, resumed_episode_ids=set())
    assert relocated == online
    for accounting in relocated["accounting"]["episodes"].values():
        assert accounting["status"] == "available"
        metrics = accounting["metrics"]
        assert metrics["confirmed_policy_steps"]["value"] == 1
        assert metrics["confirmed_settling_steps"]["value"] == 1
        assert metrics["model_inferences"]["value"] is None
        assert metrics["normalized_requests"]["coverage"] == "not_applicable"


def test_offline_missing_all_records_is_not_zero_percent_and_cli_fails(tmp_path):
    root, _ = _run(tmp_path)
    shutil.rmtree(root / "episodes")
    report = build_evidence_report(root)
    assert report["coverage"]["expected"] == report["coverage"]["missing"] == 2
    assert report["overall"]["success_rate"] is None
    assert report["coverage"]["observed"] == 0
    assert main([str(root), "--output", str(tmp_path / "offline")]) == 1
    assert "unavailable" in (tmp_path / "offline" / "report.md").read_text()


@pytest.mark.parametrize(
    "mutation,code",
    [
        ("truncated", "invalid_json"),
        ("digest", "digest_mismatch"),
        ("score", "record_projection_mismatch"),
    ],
)
def test_offline_rejection_is_structured(tmp_path, mutation, code):
    root, _ = _run(tmp_path)
    _, plan = read_plan(root)
    entry = plan["entries"][0]
    evidence_path, record_path = root / entry["evidence"], root / entry["result"]
    if mutation == "truncated":
        evidence_path.write_text('{"episode":')
    elif mutation == "digest":
        evidence_path.write_text(evidence_path.read_text() + "\n")
    else:
        record = json.loads(record_path.read_text())
        record["correct"] = not record["correct"]
        record_path.write_text(json.dumps(record))
    report = build_evidence_report(root)
    assert report["coverage"]["rejected"] == 1
    rejected = [row for row in report["coverage"]["episodes"] if row["status"] == "rejected"]
    assert rejected[0]["rejection"]["code"] == code


def test_duplicate_files_are_excluded_without_double_counting(tmp_path):
    root, _ = _run(tmp_path)
    _, plan = read_plan(root)
    source = (root / plan["entries"][0]["result"]).parent
    shutil.copytree(source, root / "episodes" / "extra")
    report = build_evidence_report(root)
    assert report["coverage"]["observed"] == 2
    assert report["coverage"]["excluded"] == 1
    assert report["coverage"]["extra_records"][0]["code"] == "duplicate_episode_record"


@pytest.mark.parametrize(
    "mutation", ["parent", "duplicate", "steps", "shape", "boundary_shape", "metadata_shape"]
)
def test_accounting_tamper_does_not_change_controller_verdict(tmp_path, mutation):
    root, _ = _run(tmp_path)
    _, plan = read_plan(root)
    entry = plan["entries"][0]
    payload = json.loads((root / entry["evidence"]).read_text())
    before = project_episode_evidence(payload, expected_fingerprint=entry["fingerprint"])
    rows = payload["execution"]["boundaries"]["occurrences"]
    if mutation == "parent":
        rows[-1]["parent_id"] = "another-execution/driver/0"
    elif mutation == "duplicate":
        rows.append(copy.deepcopy(rows[-1]))
    elif mutation == "steps":
        rows[-1]["steps_after"] += 10
    elif mutation == "shape":
        rows[-1]["phase"] = []
    elif mutation == "boundary_shape":
        payload["execution"]["boundaries"] = [1]
    else:
        payload["execution"]["boundaries"]["metadata"] = [1]
    accounting = project_robotics_accounting(payload)
    assert accounting["status"] == "rejected"
    assert project_episode_evidence(payload, expected_fingerprint=entry["fingerprint"]) == before


def test_legacy_missing_extension_remains_scoreable_with_unknown_model_cost(tmp_path):
    root, _ = _run(tmp_path)
    _, plan = read_plan(root)
    payload = json.loads((root / plan["entries"][0]["evidence"]).read_text())
    payload.pop("execution")
    assert (
        project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(payload["episode"])
        )
        is not None
    )
    accounting = project_robotics_accounting(payload)
    assert accounting["metrics"]["model_inferences"]["value"] is None
    assert accounting["metrics"]["handler_entries"]["coverage"] == "unavailable"


def test_artifact_integrity_distinguishes_unavailable_missing_and_corrupt(tmp_path):
    import hashlib

    from alphaapollo.workflows._robotics.report import _artifact_coverage

    content = b"constructed artifact bytes"
    digest = hashlib.sha256(content).hexdigest()
    evidence = {"observation": {"artifact_refs": [{"id": digest, "hash": digest}]}}
    assert _artifact_coverage(evidence, None)["references"][0]["status"] == "unavailable"
    assert _artifact_coverage(evidence, tmp_path)["references"][0]["status"] == "missing"
    path = tmp_path / digest[:2] / digest
    path.parent.mkdir()
    path.write_bytes(content)
    assert _artifact_coverage(evidence, tmp_path)["status"] == "complete"
    path.write_bytes(b"corrupt")
    assert _artifact_coverage(evidence, tmp_path)["references"][0]["status"] == "digest_mismatch"
    assert path.read_bytes() == b"corrupt"  # Reporting never repairs evidence.


def test_memory_diagnostics_join_committed_writes_and_keep_missing_unavailable(
    tmp_path, monkeypatch
):
    from alphaapollo.workflows._robotics.report import _read_memory_diagnostics
    from alphaapollo.workflows.config import MemoryConfig
    from alphaapollo.workflows.memory import WorkflowMemorySession
    from alphaapollo.workflows.memory.episode import RoboticsEpisodeMemory
    from tests.workflows.memory.test_episode import _terminal_result

    path = tmp_path / "workflow-memory.jsonl"
    session = WorkflowMemorySession(
        MemoryConfig(adapter="robotics", profile="full"),
        workflow_name="fixture",
        run_id="run",
        journal_path=path,
    )
    memory = RoboticsEpisodeMemory(session)
    assert memory.recall(task_key="task", instruction="move", episode_id="episode")
    memory.stage(
        task_key="task", instruction="move", episode_id="episode", result=_terminal_result()
    )
    memory.settle(episode_id="episode", accepted=True)
    path.write_bytes(path.read_bytes() + b"\xe4")
    before = path.read_bytes()

    def forbid_session(*args, **kwargs):
        pytest.fail("reporting must not recover memory")

    monkeypatch.setattr("alphaapollo.workflows.memory.WorkflowMemorySession", forbid_session)
    report = _read_memory_diagnostics(path, run_id="run", episode_ids=["episode", "absent"])
    assert report["rejections"] == []
    assert [row["status"] for row in report["episodes"]["episode"]["events"]] == [
        "context_returned",
        "staged",
        "write_completed",
    ]
    assert report["episodes"]["absent"]["status"] == "unavailable"
    assert report["retrieval_hits"] is None
    assert path.read_bytes() == before


@pytest.mark.parametrize("tail", [b"", b"\xe4", b'{"incomplete":'])
def test_memory_unconfirmed_write_is_preserved_and_reporting_is_read_only(tmp_path, tail):
    from alphaapollo.workflows._robotics.report import _read_memory_diagnostics

    path = tmp_path / "journal.jsonl"
    event = {
        "version": 1,
        "run_id": "run",
        "sequence": 1,
        "kind": "robotics_episode_memory",
        "episode_id": "episode",
        "operation": "settle",
        "status": "write_unconfirmed",
        "entry_id": None,
    }
    content = json.dumps(event).encode() + b"\n" + tail
    path.write_bytes(content)
    report = _read_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert report["status"] == "partial"
    assert report["episodes"]["episode"]["events"][0]["status"] == "write_unconfirmed"
    assert path.read_bytes() == content
    path.write_bytes(content + b"\nmalformed\n")
    report = _read_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert report["status"] == "unavailable"
    assert report["rejections"]


def test_offline_report_does_not_construct_execution_resources_or_read_disabled_memory(
    tmp_path, monkeypatch
):
    import alphaapollo.workflows._robotics.report as reporting

    root, _ = _run(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("offline report touched execution or disabled memory")

    monkeypatch.setattr(
        "alphaapollo.workflows._robotics.run.compose_robotics_evaluation_resources", forbidden
    )
    monkeypatch.setattr(reporting, "_read_memory_diagnostics", forbidden)
    assert build_evidence_report(root)["coverage"]["valid_success"] == 2
