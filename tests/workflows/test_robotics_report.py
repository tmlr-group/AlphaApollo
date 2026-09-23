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
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.records import read_robotics_episode_plan
from alphaapollo.workflows.report import build_report_from_directory, format_report_markdown, main
from alphaapollo.workflows.robotics import run_robotics_evaluation
from tests.workflows.test_robotics_evaluation import (
    _input,
    _raw_config,
    _rewrite_evidence_with_matching_digest,
)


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
    offline = build_report_from_directory(root, resumed_episode_ids=set())
    assert online == offline
    moved = tmp_path / "relocated"
    shutil.move(root, moved)
    relocated = build_report_from_directory(moved, resumed_episode_ids=set())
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
    report = build_report_from_directory(root)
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
    _, plan = read_robotics_episode_plan(root)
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
    report = build_report_from_directory(root)
    assert report["coverage"]["rejected"] == 1
    rejected = [row for row in report["coverage"]["episodes"] if row["status"] == "rejected"]
    assert rejected[0]["rejection"]["code"] == code


def test_duplicate_files_are_excluded_without_double_counting(tmp_path):
    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
    source = (root / plan["entries"][0]["result"]).parent
    shutil.copytree(source, root / "episodes" / "extra")
    report = build_report_from_directory(root)
    assert report["coverage"]["observed"] == 2
    assert report["coverage"]["excluded"] == 1
    assert report["coverage"]["extra_records"][0]["code"] == "duplicate_episode_record"


@pytest.mark.parametrize(
    "mutation",
    [
        "parent",
        "duplicate",
        "steps",
        "shape",
        "boundary_shape",
        "metadata_shape",
        "duration_overflow",
    ],
)
def test_accounting_tamper_does_not_change_controller_verdict(tmp_path, mutation):
    root, original = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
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
    elif mutation == "duration_overflow":
        rows[-1]["local_wall_seconds"] = 10**400
    else:
        payload["execution"]["boundaries"]["metadata"] = [1]
    accounting = project_robotics_accounting(payload)
    assert accounting["status"] == "rejected"
    assert project_episode_evidence(payload, expected_fingerprint=entry["fingerprint"]) == before
    _rewrite_evidence_with_matching_digest(root / entry["evidence"], payload)
    output = tmp_path / "offline"
    assert main([str(root), "--output", str(output)]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["overall"] == original["overall"]
    assert report["coverage"]["valid_success"] == 2
    assert report["accounting"]["episodes"][payload["episode"]["episode_id"]] == accounting
    assert (output / "report.md").is_file()


def test_legacy_missing_extension_remains_scoreable_with_unknown_model_cost(tmp_path):
    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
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


def test_offline_report_does_not_construct_execution_resources_or_read_disabled_memory(
    tmp_path, monkeypatch
):
    import alphaapollo.workflows.memory.episode as memory_episode

    root, _ = _run(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("offline report touched execution or disabled memory")

    monkeypatch.setattr(
        "alphaapollo.workflows._robotics.run.compose_robotics_evaluation_resources", forbidden
    )
    monkeypatch.setattr(memory_episode, "read_episode_memory_diagnostics", forbidden)
    assert build_report_from_directory(root)["coverage"]["valid_success"] == 2


@pytest.mark.parametrize("encoded_seconds", ["1e999", "-1", '"unknown"', "true", "null"])
def test_bad_duration_rejects_only_one_record_and_cli_still_writes_report(
    tmp_path, encoded_seconds
):
    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
    path = root / plan["entries"][0]["result"]
    row = json.loads(path.read_bytes())
    row["wall_seconds"] = "REPLACE_DURATION"
    path.write_text(json.dumps(row).replace('"REPLACE_DURATION"', encoded_seconds))
    output = tmp_path / "rebuilt"
    assert main([str(root), "--output", str(output)]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["coverage"]["valid_success"] == 1
    assert report["coverage"]["rejected"] == report["coverage"]["excluded"] == 1
    rejected = report["coverage"]["episodes"][0]
    assert rejected["rejection"] == {"code": "invalid_duration", "path": "result.json.wall_seconds"}
    assert "invalid_duration" in (output / "report.md").read_text()


def test_missing_required_fields_are_rejected_evidence_not_missing_files(tmp_path):
    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
    path = root / plan["entries"][0]["evidence"]
    evidence = json.loads(path.read_bytes())
    del evidence["result"]["validity"]
    path.write_text(json.dumps(evidence))
    report = build_report_from_directory(root)
    assert report["coverage"]["observed"] == 2
    assert report["coverage"]["missing"] == 0
    assert report["coverage"]["rejected"] == report["coverage"]["excluded"] == 1
    assert report["coverage"]["episodes"][0]["rejection"]["code"] == "missing_result_fields"
    assert "missing_result_fields" in format_report_markdown(report)


def test_markdown_names_duplicate_and_unplanned_record_exclusions(tmp_path):
    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
    source = (root / plan["entries"][0]["result"]).parent
    shutil.copytree(source, root / "episodes" / "duplicate")
    extra = root / "episodes" / "unplanned" / "result.json"
    extra.parent.mkdir()
    extra.write_text(json.dumps({"problem_id": "outside-plan"}))
    report = build_report_from_directory(root)
    assert report["coverage"]["observed"] == 2
    assert report["coverage"]["excluded"] == 2
    markdown = format_report_markdown(report)
    assert "episodes/duplicate/result.json: duplicate_episode_record" in markdown
    assert "episodes/unplanned/result.json: unplanned_record" in markdown
    assert "Excluded records: 2" in markdown
