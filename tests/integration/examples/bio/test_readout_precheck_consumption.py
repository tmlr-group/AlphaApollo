"""Real Diana producer to Apollo consumer, with explicitly constructed evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from alphadiana.data_preprocess.bio import state_readout_precheck as provider

ROOT = Path(__file__).resolve().parents[4] / "examples/bio/agent_state_comparison"


@pytest.fixture
def composition(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    # The example is an executable composition with sibling script imports.
    import experiment_assets
    import experiment_config
    import grade_experiment
    import run_experiment

    return SimpleNamespace(
        assets=experiment_assets,
        config=experiment_config,
        runner=run_experiment,
        grader=grade_experiment,
    )


@pytest.fixture
def saved(tmp_path):
    sha = "sha256:" + "a" * 64
    ids = ["A", "B", "C"]
    binding = {
        "task_id": "constructed",
        "task_package_digest": sha,
        "split_digest": sha,
        "model_spec_digest": sha,
        "checkpoint_sha256": sha,
        "feature_ids": ["x"],
        "cell_context": "constructed",
        "control_label": "control",
        "control_sha256": sha,
        "predicted_cells_per_candidate": 64,
        "control_cells": 64,
    }
    mapper = {
        "schema_version": 1,
        "unit_id": "constructed",
        "task_package_digest": sha,
        "split_digest": sha,
        "model_spec_digest": sha,
        "feature_ids": ["x"],
        "train_candidate_ids": ["fit"],
        "refit": False,
        "mappings": {"response": {"coefficients": [1.0], "intercept": 0.0}},
    }
    (tmp_path / "mapper.json").write_text(json.dumps(mapper))
    binding["readout_sha256"] = provider.file_digest(tmp_path / "mapper.json")
    np.savez(
        tmp_path / "predictions.npz",
        candidate_ids=ids,
        feature_ids=["x"],
        checkpoint_sha256=sha,
        cell_context="constructed",
        control_label="control",
        control_sha256=sha,
        cells=np.repeat(np.arange(3.0)[:, None, None], 64, axis=1),
        controls=np.zeros((64, 1)),
    )
    np.savez(
        tmp_path / "targets.npz",
        candidate_ids=ids,
        target_ids=["response"],
        task_package_digest=sha,
        split_digest=sha,
        values=np.arange(3.0)[:, None],
    )
    lock = {
        "schema_version": 1,
        "fit_ids": ["fit"],
        "tune_ids": ["tune"],
        "validation_ids": ids,
        "partition_seed": 42,
        "selection_locked_before_validation": True,
        "mapper_sha256": binding["readout_sha256"],
        "predictions_sha256": provider.file_digest(tmp_path / "predictions.npz"),
    }
    (tmp_path / "selection.json").write_text(json.dumps(lock))
    raw = {
        "binding": binding,
        "train_ids": ["fit", "tune", *ids],
        "fit_ids": ["fit"],
        "tune_ids": ["tune"],
        "validation_ids": ids,
        "target_ids": ["response"],
        "target_meaning": "constructed signed response",
        "target_units": "arbitrary",
        "score_direction": "larger_is_more_positive",
        "selection_locked_before_validation": True,
        "partition_seed": 42,
        **{
            name: {"path": filename, "sha256": provider.file_digest(tmp_path / filename)}
            for name, filename in (
                ("mapper", "mapper.json"),
                ("predictions", "predictions.npz"),
                ("targets", "targets.npz"),
                ("selection_lock", "selection.json"),
            )
        },
    }
    spec = provider.StateReadoutPrecheckSpec.model_validate_json(json.dumps(raw))
    (tmp_path / "spec.json").write_text(spec.model_dump_json())
    decision = provider.evaluate_precheck(spec, base=tmp_path)
    assert decision.disposition == "Ready"
    provider.save_precheck_run(decision, tmp_path / "producer-run")
    return SimpleNamespace(
        spec=spec, decision=decision, root=tmp_path, path=tmp_path / "producer-run/decision.json"
    )


def consumer_args(saved, decision_sha256=None):
    return dict(
        spec_binding={
            "path": "spec.json",
            "sha256": provider.file_digest(saved.root / "spec.json")[7:],
        },
        decision_binding={
            "path": "producer-run/decision.json",
            "sha256": decision_sha256 or provider.file_digest(saved.path)[7:],
        },
        base=saved.root,
        expected=saved.spec.binding.model_dump(),
        train_ids=saved.spec.train_ids,
        fit_ids=saved.spec.fit_ids,
        target_ids=saved.spec.target_ids,
    )


def test_real_producer_consumed_and_locked_snapshot_reused(composition, saved, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("consumer or grading evaluated the precheck")

    monkeypatch.setattr(provider, "_measure", forbidden)
    payload, record = composition.assets.load_readout_precheck(**consumer_args(saved))
    snapshot = saved.root / "consumer" / record["path"]
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(payload)
    saved.path.unlink()
    other, reused = composition.assets.load_readout_precheck(
        **consumer_args(saved, record["sha256"]),
        locked_path=snapshot,
    )
    assert other == payload
    assert reused == record


@pytest.mark.parametrize("disposition", ["Not ready", "Inconclusive"])
def test_nonready_decision_is_rejected(composition, saved, disposition):
    raw = saved.decision.model_dump(mode="json")
    raw.update(disposition=disposition, reasons=["constructed failed evidence"])
    saved.path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=disposition):
        composition.assets.load_readout_precheck(**consumer_args(saved))


@pytest.mark.parametrize(
    "field,value",
    [
        ("predicted_cells_per_candidate", 8),
        ("control_cells", 8),
        ("readout_sha256", "sha256:" + "b" * 64),
        ("control_sha256", "sha256:" + "b" * 64),
        ("feature_ids", ("other",)),
    ],
)
def test_wrong_method_identity_cannot_reuse_ready(composition, saved, field, value):
    args = consumer_args(saved)
    args["expected"][field] = value
    with pytest.raises(ValueError, match="binding mismatch"):
        composition.assets.load_readout_precheck(**args)


def test_wrong_official_membership_and_missing_artifacts_rejected(composition, saved):
    args = consumer_args(saved)
    args["train_ids"] = ["fit", "tune"]
    with pytest.raises(ValueError, match="official TRAIN"):
        composition.assets.load_readout_precheck(**args)
    (saved.root / "targets.npz").unlink()
    with pytest.raises(FileNotFoundError):
        composition.assets.load_readout_precheck(**consumer_args(saved))


def test_missing_or_incompatible_provider_is_explicit(composition, saved, monkeypatch):
    monkeypatch.setitem(sys.modules, provider.__name__, ModuleType(provider.__name__))
    with pytest.raises(ValueError, match="compatible Diana provider"):
        composition.assets.load_readout_precheck(**consumer_args(saved))


def test_historical_recipe_requires_explicit_migration(composition):
    raw = composition.config.load_recipe(ROOT / "k562.yaml").model_dump()
    raw["schema_version"] = 2
    with pytest.raises(ValueError, match="recipe version 3"):
        composition.config.Recipe.model_validate(raw)


@pytest.mark.parametrize("preflight", [False, True])
def test_admission_refuses_before_any_worker_or_agent(composition, saved, monkeypatch, preflight):
    args = consumer_args(saved)
    args["expected"]["predicted_cells_per_candidate"] = 8
    monkeypatch.setattr(
        composition.runner,
        "load_assets",
        lambda *a: composition.assets.load_readout_precheck(**args),
    )
    out = saved.root / "rejected"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--config",
            str(ROOT / "k562.yaml"),
            "--runtime",
            "constructed",
            "--out",
            str(out),
        ]
        + (["--preflight"] if preflight else []),
    )
    with (
        patch("alphaapollo.domains.bio.tools.state_runtime.ResidentStateRuntime") as worker,
        patch.object(composition.runner, "run_episode") as agent,
    ):
        with pytest.raises(ValueError, match="binding mismatch"):
            composition.runner.main()
        worker.assert_not_called()
        agent.assert_not_called()
    assert json.loads((out / "admission.json").read_text())["status"] == "rejected"


def test_admission_is_durable_before_worker_start(composition, saved, monkeypatch):
    payload, record = composition.assets.load_readout_precheck(**consumer_args(saved))
    unit = {
        "unit_id": "constructed",
        "gpu": "0",
        "precheck_decision_bytes": payload,
        "readout_precheck": record,
        "model": SimpleNamespace(
            binding=SimpleNamespace(
                image_reference="constructed",
                checkpoint_sha256="a" * 64,
                model_spec_digest="a" * 64,
            )
        ),
    }
    receipt = {"units": [{"unit_id": "constructed", "readout_precheck": record}]}
    monkeypatch.setattr(
        composition.runner,
        "load_assets",
        lambda *a: ({"state_execution": {"mode": "resident"}}, [unit], None, receipt),
    )
    out = saved.root / "admitted"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--config",
            str(ROOT / "k562.yaml"),
            "--runtime",
            "constructed",
            "--out",
            str(out),
            "--preflight",
        ],
    )

    def startup(**kwargs):
        assert (out / record["path"]).read_bytes() == payload
        assert json.loads((out / "preflight.json").read_text())["status"] == "admitted"
        raise RuntimeError("constructed worker refused")

    with patch(
        "alphaapollo.domains.bio.tools.state_runtime.ResidentStateRuntime", side_effect=startup
    ):
        with pytest.raises(RuntimeError, match="constructed worker refused"):
            composition.runner.main()
    assert (out / "execution-failure.json").exists()


@pytest.mark.parametrize("tampered", [False, True])
def test_grading_checks_locked_decision_without_evaluation(
    composition, saved, monkeypatch, tampered
):
    payload, record = composition.assets.load_readout_precheck(**consumer_args(saved))
    root = saved.root / "locked-run"
    snapshot = root / record["path"]
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(payload)
    if tampered:
        snapshot.write_bytes(payload + b" ")
    recipe = composition.config.load_recipe(ROOT / "k562.yaml")
    receipt = {
        "units": [{"unit_id": "constructed", "readout_precheck": record}],
        "agent_interface_sha256": composition.config.digest(
            {m: composition.grader.agent_interface(recipe, m) for m in recipe.methods}
        ),
    }
    composition.config.save(root / "preflight.json", receipt)
    composition.config.save(
        root / "predictions.lock.json",
        {
            "schema_version": 2,
            "status": "complete",
            "episodes": [None] * recipe.episodes,
            "preflight_sha256": composition.config.sha(root / "preflight.json"),
            "readout_prechecks": {"constructed": record},
        },
    )
    called = []

    def reload(*args, locked_prechecks):
        called.append(True)
        composition.assets.load_readout_precheck(
            **consumer_args(saved), locked_path=locked_prechecks["constructed"]
        )
        raise ValueError("stop before protected scoring")

    monkeypatch.setattr(composition.grader, "load_assets", reload)
    monkeypatch.setattr(
        provider, "_measure", lambda *a: pytest.fail("grading reran held-out metric")
    )
    out = saved.root / "grade"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grade",
            "--config",
            str(ROOT / "k562.yaml"),
            "--runtime",
            "constructed",
            "--run",
            str(root),
            "--out",
            str(out),
        ],
    )
    with pytest.raises(
        ValueError,
        match="locked precheck snapshot changed" if tampered else "stop before protected scoring",
    ):
        composition.grader.main()
    assert bool(called) is not tampered
    failure = json.loads((out / "grading-failure.json").read_text())
    assert failure["status"] == "invalid_grading_input"
    assert failure["test_evaluation_started"] is False
