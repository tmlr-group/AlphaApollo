"""Constructed CPU evidence tests; none stand in for real model acceptance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from alphaapollo.workflows._robotics import parallel
from examples.robotics import acceptance
from tests.workflows.test_robotics_parallel import recipe as _recipe

recipe = _recipe


@pytest.fixture
def experiment(recipe: Path, tmp_path: Path) -> Path:
    root = tmp_path / "experiment"
    parallel.run(
        configs=[recipe, recipe],
        output=root,
        measurement={
            "reservation_id": "cpu-contract",
            "repetition": 1,
            "order": 1,
            "warmup": "none",
            "external_load": None,
        },
    )
    return root


def test_reader_uses_actual_manifest_evidence_and_measured_clock(experiment) -> None:
    run = acceptance.load(experiment)
    assert run.complete
    assert not run.real
    counts = run.summary()
    assert counts["success"] == 2
    assert counts["validity"]["VALID"] == 2
    assert counts["missing"] == counts["unusable"] == 0
    assert run.measurement["wall_seconds"] > 0
    assert run.measurement["resources"]["vram_peak_bytes"] is None
    assert run.measurement["latency_seconds"]["inference"] is None


def test_missing_episode_remains_missing_not_failure(experiment) -> None:
    (experiment / "index.json").unlink()
    next((experiment / "worker-0" / "episodes").glob("*/episode.json")).unlink()
    run = acceptance.load(experiment)
    counts = run.summary()
    assert not run.complete
    assert counts["missing"] == 1
    assert counts["unusable"] == 0
    assert counts["valid_failure"] == 0


def test_duplicate_evidence_is_never_selected_by_success(experiment) -> None:
    (experiment / "index.json").unlink()
    original = next((experiment / "worker-0" / "episodes").glob("*/episode.json"))
    duplicate = original.parent.parent / "duplicate"
    duplicate.mkdir()
    payload = json.loads(original.read_text())
    payload["result"]["correct"] = False  # A damaged competing completion record.
    (duplicate / "episode.json").write_text(json.dumps(payload))
    run = acceptance.load(experiment)
    assert not run.complete
    assert run.summary()["validated"] == 1
    assert run.summary()["unusable"] == 1


def test_manifest_mutation_is_rejected(experiment) -> None:
    path = experiment / "worker-0" / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["method"]["type"] = "another-method"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="RunManifest"):
        acceptance.load(experiment)


def test_unmeasured_time_never_becomes_zero_or_infinite_throughput(experiment) -> None:
    (experiment / "measurement.json").unlink()
    report = acceptance.performance({"cpu": acceptance.load(experiment)})
    assert report["measurements"][0]["wall_seconds"] is None
    assert report["measurements"][0]["completed_valid_episodes_per_hour"] is None
    assert not report["accepted"]


def test_fake_success_and_full_index_cannot_promote_real_gate(experiment, tmp_path) -> None:
    output = tmp_path / "report.json"
    result = acceptance.main(
        [
            "compare",
            "--run",
            f"first={experiment}",
            "--run",
            f"second={experiment}",
            "--output",
            str(output),
        ]
    )
    assert result == 1
    report = json.loads(output.read_text())
    assert report["gate_status"] == "INCOMPLETE"
    assert report["formal_certification"] is False
    assert any("synthetic" in reason for reason in report["reasons"])
    assert all(not row["missing"] for row in report["episodes"])


def test_empty_robomme_report_lists_all_required_routes(tmp_path) -> None:
    output = tmp_path / "robomme.json"
    assert acceptance.main(["robomme", "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["expected_condition_episodes"] == 2400
    assert any("direct, alphaapollo and pi" in reason for reason in report["reasons"])
    assert report["gate_status"] == "INCOMPLETE"


def test_robomme_requires_explicit_official_identity_and_all_800(experiment) -> None:
    run = acceptance.load(experiment)
    report = acceptance.robomme({"direct": run, "alphaapollo": run, "pi": run})
    assert not report["accepted"]
    assert all(len(row["missing"]) == 800 for row in report["coverage"].values())
    assert any("missing official test identity" in reason for reason in report["reasons"])


def test_producer_checks_bind_real_source_bytes_and_exact_runs(experiment, tmp_path) -> None:
    run = acceptance.load(experiment)
    artifact = {
        "check_id": "resource_window",
        "status": "passed",
        "kind": "real",
        "exit_code": 0,
        "command": "constructed test command",
        "source_identity": "constructed-parser-fixture",
        "run_manifest_digests": [run.manifest.digest],
        "artifact_digests": [run.digest],
        "facts": {"fixture": "producer parser contract only"},
    }
    source = tmp_path / "check.json"
    source.write_text(json.dumps(artifact))
    references = tmp_path / "checks.json"
    references.write_text(
        json.dumps(
            {
                "resource_window": {
                    "path": source.name,
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                }
            }
        )
    )
    checks = acceptance._checks(references, "performance", {"run": run})
    assert "resource_window" in checks["verified"]
    assert any("isolation" in issue for issue in checks["issues"])
    artifact["kind"] = "mock"
    source.write_text(json.dumps(artifact))
    checks = acceptance._checks(references, "performance", {"run": run})
    assert "resource_window" not in checks["verified"]
    assert any("digest mismatch" in issue for issue in checks["issues"])


def test_partial_report_preserves_unreadable_run_reason(tmp_path) -> None:
    output = tmp_path / "partial.json"
    assert (
        acceptance.main(
            [
                "performance",
                "--run",
                f"failed={tmp_path / 'absent'}",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    report = json.loads(output.read_text())
    assert any("cannot load evidence" in reason for reason in report["reasons"])
    assert report["measurements"] == []


def test_cpu_matrix_preserves_conditions_and_canaries_for_one_two_four_eight_workers(
    recipe, tmp_path
) -> None:
    raw = json.loads(recipe.read_text())
    public = Path(raw["dataset"]["path"])
    private = Path(raw["dataset"]["task_payload_path"])
    public_rows, private_rows = [], []
    template = json.loads(private.read_text().splitlines()[0])
    for index in range(8):
        instruction = f"episode-canary-{index}-unique"
        public_rows.append({"id": f"row-{index}", "problem": instruction})
        item = json.loads(json.dumps(template))
        item["id"] = f"row-{index}"
        item["env_payload"]["instruction"] = instruction
        item["env_payload"]["backend_metadata"].update(task_index=index, task_name=f"task_{index}")
        private_rows.append(item)
    public.write_text("\n".join(json.dumps(row) for row in public_rows))
    private.write_text("\n".join(json.dumps(row) for row in private_rows))
    raw["evaluation_profile"]["suites"][0]["task_count"] = 8
    recipe.write_text(json.dumps(raw))
    runs = {}
    order = 0
    for workers in (1, 2, 4, 8):
        for repetition in (1, 2):
            order += 1
            root = tmp_path / f"workers-{workers}-repeat-{repetition}"
            parallel.run(
                configs=[recipe] * workers,
                output=root,
                measurement={
                    "reservation_id": "cpu-contract-only",
                    "repetition": repetition,
                    "order": order,
                    "warmup": "none",
                    "external_load": False,
                },
            )
            run = acceptance.load(root)
            assert run.complete
            assert run.summary()["validated"] == 8
            assert len(json.loads((root / "processes.json").read_text())["pids"]) == workers
            for spec in run.plan.episodes:
                payload = run.payloads[spec.episode_id]
                requests = [attempt["request"] for attempt in payload["driver_attempts"]]
                assert requests
                assert all(request["instruction"] == spec.task.instruction for request in requests)
                serialized = json.dumps(requests)
                assert all(
                    f"episode-canary-{other}-unique" not in serialized
                    for other in range(8)
                    if other != spec.task_index
                )
            runs[f"w{workers}-r{repetition}"] = run
    report = acceptance.performance(runs)
    assert len(report["measurements"]) == 8
    assert all(row["completed_valid_episodes_per_hour"] > 0 for row in report["measurements"])
    assert not any("distinct repetitions" in reason for reason in report["reasons"])
    assert not any("conditions or method/model differ" in reason for reason in report["reasons"])
    assert not report["accepted"]  # CPU plumbing is not a real model performance experiment.
    (tmp_path / "cpu-performance.json").write_text(json.dumps(report, indent=2))


def test_published_content_digest_failure_removes_untrusted_result(experiment) -> None:
    path = next((experiment / "worker-0" / "episodes").glob("*/episode.json"))
    payload = json.loads(path.read_text())
    payload["extra"] = "tampered bytes"
    path.write_text(json.dumps(payload))
    run = acceptance.load(experiment)
    assert not run.complete
    assert run.summary()["unusable"] == 1
    assert run.summary()["validated"] == 1


def test_changing_measurement_invalidates_prior_producer_attestation(experiment, tmp_path) -> None:
    before = acceptance.load(experiment)
    path = experiment / "measurement.json"
    measurement = json.loads(path.read_text())
    measurement["wall_seconds"] *= 2
    path.write_text(json.dumps(measurement))
    after = acceptance.load(experiment)
    assert before.manifest.digest == after.manifest.digest
    assert before.digest != after.digest


def test_route_labels_do_not_turn_fake_or_direct_runs_into_three_agents(experiment) -> None:
    run = acceptance.load(experiment)
    report = acceptance.planners(
        {"direct": run, "alphaapollo": run, "pi": run}, grants=["vla_act", "finish"]
    )
    assert not report["accepted"]
    assert any("canonical driver/runtime" in reason for reason in report["reasons"])
    assert report["requested_tool_calls"] is None
    assert report["entered_tool_calls"] is None


def test_robomme_coverage_reuses_official_metadata_and_seed_validation(experiment) -> None:
    from dataclasses import replace

    from alphaapollo.common.execution.robotics.backends.robomme import REVISION, SUITES
    from alphaapollo.reasoning.robotics.sharding import EpisodePlan

    run = acceptance.load(experiment)
    spec = run.plan.episodes[0]
    task = replace(
        spec.task,
        benchmark="robomme",
        environment_version=f"robomme-{REVISION}",
        backend_metadata={
            "task_name": SUITES["counting"][0],
            "split": "test",
            "episode_idx": 0,
            "episode_seed": spec.reset_seed + 1,
            "difficulty": "easy",
            "source_revision": REVISION,
            "suite": "counting",
            "task_index": 0,
            "task_order_index": 0,
        },
    )
    run.plan = EpisodePlan((replace(spec, task=task, settling_steps=0),))
    report = acceptance.robomme({"direct": run})
    assert any("reset_seed differs" in reason for reason in report["reasons"])
    task = replace(
        task, backend_metadata={**task.backend_metadata, "episode_seed": spec.reset_seed}
    )
    run.plan = EpisodePlan((replace(spec, task=task, settling_steps=0),))
    report = acceptance.robomme({"direct": run})
    assert len(report["coverage"]["direct"]["missing"]) == 799
    task = replace(task, backend_metadata={**task.backend_metadata, "source_revision": "wrong"})
    run.plan = EpisodePlan((replace(spec, task=task, settling_steps=0),))
    report = acceptance.robomme({"direct": run})
    assert len(report["coverage"]["direct"]["missing"]) == 800
    assert any("pinned official" in reason for reason in report["reasons"])
