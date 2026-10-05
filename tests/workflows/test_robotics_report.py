"""Constructed backends through production persistence; no real inference claimed."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest

from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.reasoning.robotics.accounting import project_robotics_accounting
from alphaapollo.reasoning.robotics.manifests import (
    project_episode_evidence,
    robot_episode_fingerprint,
)
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.records import (
    EvaluationEvidence,
    RoboticsRecord,
    read_robotics_episode_plan,
)
from alphaapollo.workflows._robotics.report import (
    build_report,
    build_report_from_directory,
    every_run_failed,
    format_report_markdown,
    main,
)
from alphaapollo.workflows.robotics import run_robotics_evaluation
from tests.workflows.test_report import _rec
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
            "alphaapollo.workflows.robotics",
            "report",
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


@pytest.mark.parametrize("artifact_status", ["available", "missing", "digest_mismatch"])
def test_online_report_checks_the_configured_artifact_store(tmp_path, artifact_status):
    artifact_root = tmp_path / "artifacts"
    store = ArtifactStore(artifact_root)
    ref = store.ref(
        store.put(b"recorded observation", type_="application/octet-stream", created_by="test")
    )
    location = artifact_root / ref.id[:2] / ref.id
    if artifact_status == "missing":
        location.unlink()
    elif artifact_status == "digest_mismatch":
        location.write_bytes(b"corrupted observation")

    raw = _raw_config(tmp_path)
    raw["environment"]["options"]["artifact_root"] = str(artifact_root)
    backend = raw["environment"]["options"]["backend"]["options"]
    observations = [
        backend["initial_observation"],
        *(transition["observation"] for transition in backend["transitions"]),
    ]
    for observation in observations:
        observation["artifact_refs"] = [ref.model_dump(mode="json")]

    report = run_robotics_evaluation(parse_run_config(raw), inputs=[_input(0), _input(1)])
    assert report["coverage"]["valid_success"] == 2
    assert len(report["artifacts"]) == 2
    for coverage in report["artifacts"].values():
        assert coverage == {
            "status": "complete" if artifact_status == "available" else "partial",
            "references": [{"id": ref.id, "status": artifact_status}],
        }
    root = tmp_path / "output"
    assert report == build_report_from_directory(
        root, artifact_root=artifact_root, resumed_episode_ids=set()
    )
    assert json.loads((root / "report.json").read_text())["artifacts"] == report["artifacts"]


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
    import alphaapollo.workflows._robotics.memory as memory_episode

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


def test_bundle_exports_distinct_rollouts_without_video_and_unknown_times(tmp_path):
    from alphaapollo.workflows.visualize import export_robotics_bundle
    from demo.adapters.vla_view import build_vla_view
    from demo.ui.components import (
        vla_comparison,
        vla_loop_summary,
        vla_run_sidebar,
        vla_step_details,
        vla_task_summary,
        vla_workflow,
    )

    root, report = _run(tmp_path)
    output = tmp_path / "bundle"
    bundle = export_robotics_bundle(root, output)
    assert len(bundle["cases"]) == 2
    assert len({case["id"] for case in bundle["cases"]}) == 2
    for case in bundle["cases"]:
        view = build_vla_view(output, case["id"])
        assert case["task_instruction"]
        assert case["task_instruction"] in vla_run_sidebar(view)
        [condition] = view["conditions"]
        identity = condition["provenance"]["episode"]["episode_id"]
        assert condition["accounting"] == report["accounting"]["episodes"][identity]
        assert condition["video"]["url"] is None
        assert all(event["time_s"] is None for event in condition["events"])
        assert (
            len([event for event in condition["events"] if event["kind"] == "native_action"]) == 2
        )
        assert 'data-time="0' not in vla_comparison(view)
        assert vla_workflow(view) and vla_step_details(view)
        assert "None VLA calls" not in vla_loop_summary(view)
        assert "unknown VLA calls" in vla_loop_summary(view)
        assert "EVALUATION EVIDENCE" in vla_comparison(view)
        assert view["instance_identity"]["task"]["benchmark"].upper() in vla_task_summary(view)
        assert "LIBERO-PRO" not in vla_task_summary(view)


def test_bundle_joins_execution_identity_and_keeps_missing_video_visible(tmp_path):
    from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
    from alphaapollo.workflows.visualize import export_robotics_bundle
    from demo.adapters.vla_view import build_vla_view

    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
    evidence = json.loads((root / plan["entries"][0]["evidence"]).read_bytes())
    recording_root = tmp_path / "recordings"
    recorder = EpisodeRecorder(recording_root)
    directory = recorder.start({"execution": evidence["execution"]})
    recorder.finish(reason="backend_closed")
    (directory / "episode.mp4").write_bytes(b"constructed-video")
    bundle = export_robotics_bundle(root, tmp_path / "bundle", recording_root=recording_root)
    view = build_vla_view(tmp_path / "bundle", bundle["cases"][0]["id"])
    assert view["conditions"][0]["video"]["status"] == "available"
    (tmp_path / "bundle" / "cases" / view["case_id"] / "episode.mp4").unlink()
    assert (
        build_vla_view(tmp_path / "bundle", view["case_id"])["conditions"][0]["video"]["status"]
        == "missing"
    )
    recorder.start({"execution": evidence["execution"]})
    recorder.finish(reason="backend_closed")
    duplicate = export_robotics_bundle(root, tmp_path / "duplicate", recording_root=recording_root)
    assert (
        build_vla_view(tmp_path / "duplicate", duplicate["cases"][0]["id"])["conditions"][0][
            "video"
        ]["status"]
        == "ambiguous"
    )


def test_rejected_bundle_outcome_is_unknown_and_cli_signals_no_validated_records(tmp_path):
    from alphaapollo.workflows.visualize import main as export_main
    from demo.adapters.vla_view import build_vla_view
    from demo.ui.components import vla_comparison, vla_loop_summary

    root, _ = _run(tmp_path)
    shutil.rmtree(root / "episodes")
    output = tmp_path / "bundle"
    assert export_main([str(root), "--robotics-bundle", "-o", str(output)]) == 1
    view = build_vla_view(output)
    assert view["conditions"][0]["official_success"] is None
    assert "outcome unavailable" in vla_comparison(view)
    assert "UNKNOWN" in vla_loop_summary(view)


@pytest.mark.parametrize("state", ["aborted", "unfinished", "incomplete_summary", "recorder_error"])
def test_bundle_never_advertises_partial_recordings_as_available(tmp_path, state):
    from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
    from alphaapollo.workflows.visualize import export_robotics_bundle
    from demo.adapters.vla_view import build_vla_view

    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
    evidence = json.loads((root / plan["entries"][0]["evidence"]).read_bytes())
    recorder = EpisodeRecorder(tmp_path / "recordings")
    directory = recorder.start({"execution": evidence["execution"]})
    (directory / "episode.mp4").write_bytes(b"partial-video")
    if state == "aborted":
        recorder.abort(reason="step_failed", error=RuntimeError("frame failed"))
    elif state in {"incomplete_summary", "recorder_error"}:
        recorder.finish(reason="backend_closed")
        path = directory / "episode.json"
        metadata = json.loads(path.read_bytes())
        if state == "incomplete_summary":
            del metadata["summary"]["frames_recorded"]
        else:
            metadata["summary"]["recorder_error"] = "frame failed"
        path.write_text(json.dumps(metadata))
    try:
        output = tmp_path / "bundle"
        bundle = export_robotics_bundle(root, output, recording_root=tmp_path / "recordings")
        view = build_vla_view(output, bundle["cases"][0]["id"])
        assert view["conditions"][0]["video"]["status"] == "recording_failed"
    finally:
        recorder.abort(reason="test_cleanup")


def test_bundle_lists_all_recordings_without_a_unique_persisted_join(tmp_path):
    from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
    from alphaapollo.workflows.visualize import export_robotics_bundle

    root, _ = _run(tmp_path)
    _, plan = read_robotics_episode_plan(root)
    identities = [
        json.loads((root / entry["evidence"]).read_bytes())["execution"]
        for entry in plan["entries"]
    ]
    recording_root = tmp_path / "recordings"
    recorder = EpisodeRecorder(recording_root)
    unmatched = []
    for execution in (
        identities[0],
        {"episode_execution_id": "earlier-retry"},
        identities[1],
        identities[1],
    ):
        directory = recorder.start({"execution": execution})
        recorder.finish(reason="backend_closed")
        if execution != identities[0]:
            unmatched.append((directory / "episode.json").relative_to(recording_root).as_posix())
    invalid = recording_root / "invalid" / "episode.json"
    invalid.parent.mkdir()
    invalid.write_text("{")
    unmatched.append("invalid/episode.json")
    bundle = export_robotics_bundle(root, tmp_path / "bundle", recording_root=recording_root)
    assert bundle["unassociated_recordings"] == sorted(unmatched)


def _robot_record(
    *,
    suite: str,
    task_index: int,
    rollout_index: int,
    correct: bool | None,
    validity: str = "VALID",
    driver_identity: str = "method-v1",
    formal_scope: bool = True,
    suite_task_count: int = 1,
    rollouts_per_task: int = 2,
    formal_suites: tuple[str, ...] = ("suite_a", "suite_b"),
    requested_scope: str | None = None,
    run_manifest_digest: str = "f" * 64,
) -> RoboticsRecord:
    if requested_scope is None:
        requested_scope = "formal" if formal_suites else "diagnostic"
    return replace(
        RoboticsRecord(
            **_rec(
                f"{suite}:{task_index}:{rollout_index}", "robotics_evaluation", 7, correct
            ).to_json(),
            resumed=False,
        ),
        evaluation=EvaluationEvidence(
            profile_id="profile-v1",
            profile_digest="d" * 64,
            suite=suite,
            task_uid=f"{suite}:{task_index}:task",
            task_index=task_index,
            rollout_index=rollout_index,
            initial_state_index=rollout_index,
            driver_identity=driver_identity,
            requested_scope=requested_scope,
            run_manifest_digest=run_manifest_digest,
            validity=validity,
            invalid_reason=None if validity == "VALID" else "protocol",
            formal_scope=formal_scope,
            suite_task_count=suite_task_count,
            rollouts_per_task=rollouts_per_task,
            formal_suites=formal_suites,
            evidence_digest="e" * 64,
        ),
    )


def _robot_report(records, *, schedule=None, k=2):
    return build_report(
        records, model="m", config_digest="c", seed_base=0, k=k, robotics_schedule=schedule
    )


@pytest.mark.parametrize("mismatch", ["workflow", "driver_identity", "run_manifest_digest"])
def test_robotics_report_rejects_mixed_record_and_method_identity(mismatch):
    robot = _robot_record(suite="suite_a", task_index=0, rollout_index=0, correct=True)
    if mismatch == "workflow":
        other = _rec("plain", "no_tool", 0, True)
        message = "mix Workflow"
    else:
        other = _robot_record(
            suite="suite_a",
            task_index=0,
            rollout_index=1,
            correct=True,
            **{mismatch: "a" * 64},
        )
        message = "method identities"
    with pytest.raises(ValueError, match=message):
        _robot_report([robot, other])


def test_no_validated_robotics_records_is_not_a_successful_run() -> None:
    assert every_run_failed({"type": "robotics_evaluation", "status": "no_validated_records"})
