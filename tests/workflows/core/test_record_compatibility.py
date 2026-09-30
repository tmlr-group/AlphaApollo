"""Resume main's real v4 Workflow capture without weakening Episode evidence."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from alphaapollo.workflows import records
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows.config import config_digest, parse_run_config
from alphaapollo.workflows.data import Cell
from alphaapollo.workflows.records import ScoredTask
from alphaapollo.workflows.run import run_batch

FIXTURE = Path(__file__).parents[1] / "fixtures/main_v4"


def _capture(tmp_path):
    cell = tmp_path / "run/no_tool/p0000/sample-000"
    shutil.copytree(FIXTURE / "cell", cell)
    path = cell / "result.json"
    row = json.loads(path.read_text())
    row["trajectory_location"] = str(cell / "traj.jsonl")
    path.write_text(json.dumps(row))
    config = parse_run_config(json.loads((FIXTURE / "config.json").read_text()), base_dir=tmp_path)
    task = ScoredTask(
        id="p",
        problem="Public problem p: compute one plus one.",
        gold_answer="917",
        metadata={"year": "2024"},
    )
    assert config_digest(config) == row["config_digest"]
    return config, task, path, row


def test_main_v4_capture_resumes_without_constructing_a_model(tmp_path, monkeypatch):
    config, task, path, captured = _capture(tmp_path)

    def unexpected_model(*args, **kwargs):
        pytest.fail("compatible main output must not rerun the model")

    monkeypatch.setattr(runtime_resources, "_build_runtime", unexpected_model)
    resumed = run_batch(config, workdir=tmp_path / "run", problems=[task])[0]

    assert resumed.resumed is True
    assert resumed.final_answer == "2"
    assert resumed.correct is False
    assert resumed.prompt_tokens == captured["prompt_tokens"] == 16
    assert resumed.completion_tokens == captured["completion_tokens"] == 5
    assert resumed.output_truncated is captured["output_truncated"] is False
    assert not hasattr(resumed, "evaluation")
    # Reading an old result does not invent a new robotics evidence contract.
    assert json.loads(path.read_text())["result_schema_version"] == 4


@pytest.mark.parametrize("version", [4, 5, 6, 7])
def test_ordinary_record_reader_accepts_unchanged_measurements(tmp_path, version):
    _, task, path, row = _capture(tmp_path)
    row["result_schema_version"] = version
    path.write_text(json.dumps(row))
    result = records.load_run_record(
        path,
        problem_id=task.id,
        identity_digest=row["config_digest"],
        fingerprint=row["problem_fingerprint"],
    )
    assert result is not None
    assert result.resumed and not hasattr(result, "evaluation")
    assert result.prompt_tokens == row["prompt_tokens"]


@pytest.mark.parametrize(
    "change",
    ["missing_measurement", "config", "problem", "partial", "old_schema", "robotics"],
)
def test_main_capture_still_requires_identity_and_measured_fields(tmp_path, change):
    _, task, path, row = _capture(tmp_path)
    if change == "missing_measurement":
        del row["output_truncated"]
    elif change == "config":
        row["config_digest"] = "different-config"
    elif change == "problem":
        row["problem_fingerprint"] = "different-problem"
    elif change == "partial":
        row["metrics_evidence_status"] = "partial"
    elif change == "old_schema":
        row["result_schema_version"] = 3
    else:
        row["condition"] = "robotics_evaluation"
    path.write_text(json.dumps(row))
    captured = json.loads((FIXTURE / "cell/result.json").read_text())
    cell = Cell(problem=task, problem_index=0, condition="no_tool", seed=0)
    assert (
        records._load_record(
            path,
            cell,
            captured["config_digest"],
            captured["problem_fingerprint"],
            path.parent / "traj.jsonl",
        )
        is None
    )


@pytest.mark.parametrize("version", [4, 5, 6])
def test_old_robotics_rows_remain_rejected_by_cache_and_report(tmp_path, version):
    from tests.workflows.test_robotics_records import _load_episode_cache, _saved_episode

    root, manifest, entry = _saved_episode(tmp_path)
    path = root / entry["result"]
    row = json.loads(path.read_bytes())
    row["result_schema_version"] = version
    path.write_text(json.dumps(row))
    assert _load_episode_cache(root, manifest, entry) is None
    from alphaapollo.workflows._robotics import records as robot_records

    result = robot_records.read_episode(
        root,
        entry,
        manifest_digest=entry["episode"]["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
    )
    assert result.record is None
    assert result.rejection.code == "record_identity_mismatch"
