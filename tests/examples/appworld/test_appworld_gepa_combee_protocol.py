"""Contract tests for the frozen Issue #423 AppWorld protocol."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from alphaapollo.applications.optimization.config import load_config
from examples.appworld import run_protocol
from examples.appworld.analyze_results import paired_bootstrap_interval
from examples.appworld.gepa_combee_protocol import generate, read_arms, sha256_file
from examples.appworld.run_protocol import _runtime_config, aggregate_successes, run_seed


def _data(root: Path) -> Path:
    root.mkdir()
    splits = {"train": 90, "dev": 2, "test_normal": 4}
    manifest: dict[str, object] = {
        "schema_version": 1,
        "appworld_version": "0.1.3.post1",
        "seed": 0,
        "splits": {},
    }
    for split, count in splits.items():
        path = root / f"{split}.jsonl"
        rows = [
            {
                "task_id": f"{index:03d}_{1 + (index % 2)}",
                "problem": f"{split} task {index}",
                "question": f"{split} task {index}",
                "split": split,
            }
            for index in range(count)
        ]
        path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        manifest["splits"][split] = {  # type: ignore[index]
            "count": count,
            "file": path.name,
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "ordered_task_ids": [row["task_id"] for row in rows],
        }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_generate_freezes_eight_matched_arms_and_budgets(tmp_path: Path) -> None:
    data = _data(tmp_path / "data")
    appworld_root = tmp_path / "appworld"
    appworld_root.mkdir()
    manifest = generate(
        tmp_path / "protocol",
        data_dir=data,
        appworld_root=appworld_root,
        python_executable=Path(sys.executable),
    )
    arms = read_arms(manifest)

    assert [(arm.seed, arm.method) for arm in arms] == [
        (0, "gepa"),
        (0, "combee"),
        (1, "combee"),
        (1, "gepa"),
        (2, "gepa"),
        (2, "combee"),
        (3, "combee"),
        (3, "gepa"),
    ]
    for arm in arms:
        recipe = yaml.safe_load(arm.config.read_text(encoding="utf-8"))
        search = recipe["alphahebe"]["prompt_search"]
        optimizer = search["optimizer_config"]
        assert search["steps"] == 20
        assert search["batch_size"] == 40
        assert optimizer["reflection_minibatch_size"] == 40
        assert optimizer["resume"] is False
        assert recipe["run"]["execution"]["concurrency"] == 1
        assert (
            recipe["run"]["runtimes"]["solver"]["options"]["backend"]["options"]["max_concurrency"]
            == 1
        )
        assert search["budget"]["reflection_calls"] == (140 if arm.method == "combee" else 20)
        assert search["reflection_endpoint"]["backend"]["options"]["max_concurrency"] == (
            6 if arm.method == "combee" else 1
        )
        assert load_config(arm.config).search.run_config.environment.type == "appworld"

    protocol = json.loads((manifest.parent / "protocol.json").read_text())
    for relative, expected in protocol["config_checksums"].items():
        assert sha256_file(manifest.parent / relative) == expected


def test_generate_rejects_duplicate_public_problems(tmp_path: Path) -> None:
    data = _data(tmp_path / "data")
    train = data / "train.jsonl"
    rows = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
    rows[1]["question"] = rows[0]["question"]
    train.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    manifest["splits"]["train"]["file_sha256"] = hashlib.sha256(train.read_bytes()).hexdigest()
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    appworld_root = tmp_path / "appworld"
    appworld_root.mkdir()

    with pytest.raises(ValueError, match="duplicate public problems"):
        generate(
            tmp_path / "protocol",
            data_dir=data,
            appworld_root=appworld_root,
            python_executable=Path(sys.executable),
        )


def test_single_seed_runner_preserves_frozen_order_in_dry_run(tmp_path: Path, capsys) -> None:
    data = _data(tmp_path / "data")
    appworld_root = tmp_path / "appworld"
    appworld_root.mkdir()
    manifest = generate(
        tmp_path / "protocol",
        data_dir=data,
        appworld_root=appworld_root,
        python_executable=Path(sys.executable),
    )

    assert run_seed(manifest, seed=1, dry_run=True) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" method=", 1)[1].split()[0] for line in lines] == ["combee", "gepa"]


def test_runtime_config_materializes_boolean_resume(tmp_path: Path) -> None:
    data = _data(tmp_path / "data")
    appworld_root = tmp_path / "appworld"
    appworld_root.mkdir()
    manifest = generate(
        tmp_path / "protocol",
        data_dir=data,
        appworld_root=appworld_root,
        python_executable=Path(sys.executable),
    )
    arm = read_arms(manifest)[0]

    runtime_config = _runtime_config(arm, tmp_path / "attempt", resume=True)

    recipe = yaml.safe_load(runtime_config.read_text(encoding="utf-8"))
    assert recipe["alphahebe"]["prompt_search"]["optimizer_config"]["resume"] is True
    frozen = yaml.safe_load(arm.config.read_text(encoding="utf-8"))
    assert frozen["alphahebe"]["prompt_search"]["optimizer_config"]["resume"] is False


def test_official_strict_tgc_and_sgc_aggregation() -> None:
    metrics = aggregate_successes(
        [
            {"task_id": "a_1", "success": True},
            {"task_id": "a_2", "success": False},
            {"task_id": "b_1", "success": True},
            {"task_id": "b_2", "success": True},
        ]
    )

    assert metrics == {
        "task_goal_completion": 75.0,
        "scenario_goal_completion": 50.0,
        "mean_score": 62.5,
        "num_tasks": 4,
        "num_scenarios": 2,
    }


def test_paired_bootstrap_is_seeded_and_stable() -> None:
    first = paired_bootstrap_interval([1.0, 2.0, -1.0, 4.0])
    second = paired_bootstrap_interval([1.0, 2.0, -1.0, 4.0])

    assert first == second
    assert first[0] <= first[1]


def test_final_evaluation_resumes_after_each_completed_task(tmp_path: Path, monkeypatch) -> None:
    data = _data(tmp_path / "data")
    appworld_root = tmp_path / "appworld"
    appworld_root.mkdir()
    manifest = generate(
        tmp_path / "protocol",
        data_dir=data,
        appworld_root=appworld_root,
        python_executable=Path(sys.executable),
    )
    arm = read_arms(manifest)[0]
    optimization_result = tmp_path / "optimization-result.json"
    optimization_result.write_text('{"selected": "incumbent"}', encoding="utf-8")
    calls: list[str] = []

    def interrupted(_config, *, inputs):  # noqa: ANN001, ANN202
        input_id = inputs[0].input_id
        calls.append(input_id)
        if len(calls) == 2:
            raise RuntimeError("usage limit reached")
        return [SimpleNamespace(input_id=input_id, status="completed")]

    monkeypatch.setattr("alphaapollo.workflows.run.run_workflow", interrupted)
    monkeypatch.setattr(
        run_protocol,
        "_terminal_result",
        lambda _result: (True, 1, False, False),
    )
    monkeypatch.setattr(run_protocol, "_usage", lambda _results: {"calls": 1})

    with pytest.raises(RuntimeError, match="usage limit"):
        run_protocol._run_test_normal(arm, optimization_result)

    assert calls == ["000_1", "001_2"]
    calls.clear()

    def resumed(_config, *, inputs):  # noqa: ANN001, ANN202
        input_id = inputs[0].input_id
        calls.append(input_id)
        return [SimpleNamespace(input_id=input_id, status="completed")]

    monkeypatch.setattr("alphaapollo.workflows.run.run_workflow", resumed)
    result_path = run_protocol._run_test_normal(arm, optimization_result)

    assert calls == ["001_2", "002_1", "003_2"]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["metrics"]["num_tasks"] == 4
    assert result["usage"]["calls"] == 4
