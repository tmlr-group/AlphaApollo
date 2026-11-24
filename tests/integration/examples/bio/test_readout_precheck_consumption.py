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


def save_lock(path, value):
    """Register both fixture files from known values before invoking the grader."""
    value.setdefault("content_version", 1)
    value.setdefault("capture_revision", "c" * 32)
    preflight = path.parent / "preflight.json"
    if preflight.exists():
        value.setdefault("preflight_content", json.loads(preflight.read_text()))
    for entry in value.get("episodes", []):
        if isinstance(entry, dict) and "directory" in entry:
            folder = path.parent / "episodes" / entry["directory"]
            entry.setdefault("receipt_content", json.loads((folder / "receipt.json").read_text()))
            entry.setdefault("scores_content", json.loads((folder / "scores.json").read_text()))
    payload = json.dumps(value, allow_nan=False, indent=2)
    path.write_text(payload)
    path.with_name("predictions.reference.json").write_text(payload)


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
    identity = "sha256:" + "a" * 64
    ids = ["A", "B", "C"]
    binding = {
        "task_id": "constructed",
        "task_package_digest": identity,
        "split_digest": identity,
        "model_spec_digest": identity,
        "checkpoint_sha256": identity,
        "readout_sha256": identity,
        "feature_ids": ["x"],
        "cell_context": "constructed",
        "control_label": "control",
        "control_sha256": identity,
        "predicted_cells_per_candidate": 64,
        "control_cells": 64,
    }
    mapper = {
        "schema_version": 1,
        "unit_id": "constructed",
        "task_package_digest": identity,
        "split_digest": identity,
        "model_spec_digest": identity,
        "feature_ids": ["x"],
        "train_candidate_ids": ["fit"],
        "refit": False,
        "mappings": {"response": {"coefficients": [1.0], "intercept": 0.0}},
    }
    lock = {
        "schema_version": 2,
        "fit_ids": ["fit"],
        "tune_ids": ["tune"],
        "validation_ids": ids,
        "partition_seed": 42,
        "selection_locked_before_validation": True,
        "mapper": mapper,
        "predictions_reference": "approved/predictions.npz",
    }
    (tmp_path / "approved").mkdir()
    for directory in (tmp_path, tmp_path / "approved"):
        (directory / "mapper.json").write_text(json.dumps(mapper))
        (directory / "selection.json").write_text(json.dumps(lock))
        np.savez(
            directory / "predictions.npz",
            candidate_ids=ids,
            feature_ids=["x"],
            checkpoint_sha256=identity,
            cell_context="constructed",
            control_label="control",
            control_sha256=identity,
            cells=np.repeat(np.arange(3.0)[:, None, None], 64, axis=1),
            controls=np.zeros((64, 1)),
        )
        np.savez(
            directory / "targets.npz",
            candidate_ids=ids,
            target_ids=["response"],
            task_package_digest=identity,
            split_digest=identity,
            values=np.arange(3.0)[:, None],
        )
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
            name: {
                "path": filename,
                "reference_path": "approved/" + filename,
                "format": "npz" if filename.endswith(".npz") else "json",
            }
            for name, filename in (
                ("mapper", "mapper.json"),
                ("predictions", "predictions.npz"),
                ("targets", "targets.npz"),
                ("selection_lock", "selection.json"),
            )
        },
    }
    spec = provider.StateReadoutPrecheckSpec.model_validate_json(json.dumps(raw))
    (tmp_path / "spec.json").write_text(json.dumps(raw))
    (tmp_path / "approved/spec.json").write_text(json.dumps(raw))
    decision = provider.evaluate_precheck(spec, base=tmp_path)
    assert decision.disposition == "Ready", decision.reasons
    decision = provider.save_precheck_run(decision, tmp_path / "producer-run")
    return SimpleNamespace(
        spec=spec, decision=decision, root=tmp_path, path=tmp_path / "producer-run/decision.json"
    )


def consumer_args(saved):
    return dict(
        spec_binding={"path": "spec.json", "reference_path": "approved/spec.json"},
        decision_binding={
            "path": "producer-run/decision.json",
            "reference_path": "producer-run/decision.reference.json",
        },
        base=saved.root,
        expected=saved.spec.binding.model_dump(),
        mapper_values=json.loads((saved.root / saved.spec.mapper.path).read_bytes()),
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
        **consumer_args(saved),
        locked_path=snapshot,
        locked_decision=record["decision"],
    )
    assert other == payload
    assert reused == record


@pytest.mark.parametrize("binding", ["spec_binding", "decision_binding"])
def test_outer_bindings_require_json_before_any_read(composition, saved, monkeypatch, binding):
    args = consumer_args(saved)
    args[binding]["format"] = "npz"
    monkeypatch.setattr(
        provider.EvidenceFile, "read", lambda *a, **k: pytest.fail("read before format check")
    )
    with pytest.raises(ValueError, match="require JSON"):
        composition.assets.load_readout_precheck(**args)


def test_locked_metrics_still_require_independent_producer_approval(composition, saved):
    payload, record = composition.assets.load_readout_precheck(**consumer_args(saved))
    changed = json.loads(payload)
    changed["macro_metric"] = 0.5
    path = saved.root / "forged.json"
    path.write_text(json.dumps(changed))
    saved.path.unlink()
    with pytest.raises(ValueError, match="JSON content differs"):
        composition.assets.load_readout_precheck(
            **consumer_args(saved), locked_path=path, locked_decision=changed
        )


def test_raw_spec_defaults_and_runtime_mapper_are_bound_to_the_saved_result(composition, saved):
    assert "parity_atol" not in json.loads((saved.root / "spec.json").read_bytes())
    args = consumer_args(saved)
    composition.assets.load_readout_precheck(**args)
    args["mapper_values"]["mappings"]["response"]["coefficients"][0] += 0.01
    with pytest.raises(ValueError, match="JSON content differs"):
        composition.assets.load_readout_precheck(**args)


@pytest.mark.parametrize("disposition", ["Not ready", "Inconclusive"])
def test_nonready_decision_is_rejected(composition, saved, disposition):
    raw = saved.decision.model_dump(mode="json")
    raw.update(disposition=disposition, reasons=["constructed failed evidence"])
    saved.path.write_text(json.dumps(raw))
    (saved.root / "nonready.reference.json").write_text(json.dumps(raw))
    args = consumer_args(saved)
    args["decision_binding"]["reference_path"] = "nonready.reference.json"
    with pytest.raises(ValueError, match=disposition):
        composition.assets.load_readout_precheck(**args)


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
        changed = json.loads(payload)
        changed["macro_metric"] = 0.5
        snapshot.write_text(json.dumps(changed))
    recipe = composition.config.load_recipe(ROOT / "k562.yaml")
    receipt = {
        "units": [{"unit_id": "constructed", "readout_precheck": record}],
        "agent_interface_sha256": composition.config.digest(
            {m: composition.grader.agent_interface(recipe, m) for m in recipe.methods}
        ),
    }
    composition.config.save(root / "preflight.json", receipt)
    save_lock(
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
            **consumer_args(saved),
            locked_path=locked_prechecks["constructed"]["path"],
            locked_decision=locked_prechecks["constructed"]["decision"],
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
        match="JSON content differs" if tampered else "stop before protected scoring",
    ):
        composition.grader.main()
    assert bool(called) is not tampered
    failure = json.loads((out / "grading-failure.json").read_text())
    assert failure["status"] == "invalid_grading_input"
    assert failure["test_evaluation_started"] is False


@pytest.mark.parametrize("damage", ["lock_boolean", "oversized_snapshot"])
def test_grading_rejects_changed_types_and_oversized_decisions_before_dispatch(
    composition, saved, monkeypatch, damage
):
    payload, record = composition.assets.load_readout_precheck(**consumer_args(saved))
    root = saved.root / "invalid-locked-run"
    snapshot = root / record["path"]
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(payload)
    recipe = composition.config.load_recipe(ROOT / "k562.yaml")
    preflight = {
        "units": [{"unit_id": "constructed", "readout_precheck": record}],
        "agent_interface_sha256": composition.config.digest(
            {m: composition.grader.agent_interface(recipe, m) for m in recipe.methods}
        ),
    }
    composition.config.save(root / "preflight.json", preflight)
    lock = {
        "schema_version": 2,
        "status": "complete",
        "episodes": [None] * recipe.episodes,
        "preflight_sha256": composition.config.sha(root / "preflight.json"),
        "readout_prechecks": {"constructed": record},
    }
    save_lock(root / "predictions.lock.json", lock)
    if damage == "lock_boolean":
        lock["readout_prechecks"]["constructed"]["decision"]["spec"][
            "selection_locked_before_validation"
        ] = 1
        # Even an externally registered malformed lock must not match a bool.
        save_lock(root / "predictions.lock.json", lock)
    else:
        with snapshot.open("r+b") as stream:
            stream.truncate(32 * 1024**2 + 1)
    monkeypatch.setattr(
        composition.grader,
        "load_assets",
        lambda *a, **k: pytest.fail("invalid capture reached dispatch"),
    )
    out = saved.root / "invalid-grade"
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
    with pytest.raises(ValueError):
        composition.grader.main()
    assert (
        json.loads((out / "grading-failure.json").read_bytes())["test_evaluation_started"] is False
    )


def test_mapper_replacement_after_provider_validation_cannot_change_runtime_binding(
    composition, saved, monkeypatch
):
    original = provider.load_precheck_decision
    args = consumer_args(saved)
    args["mapper_values"]["mappings"]["response"]["coefficients"][0] += 0.01

    def replace_after_validation(*values, **options):
        decision = original(*values, **options)
        path = saved.path.parent / decision.evidence_archive["mapper"]
        path.chmod(0o600)
        path.write_text(json.dumps(args["mapper_values"]))
        return decision

    monkeypatch.setattr(provider, "load_precheck_decision", replace_after_validation)
    with pytest.raises(ValueError, match="runtime mapper JSON content differs"):
        composition.assets.load_readout_precheck(**args)


def test_capture_publication_accepts_over_32_mib_and_refuses_over_budget(
    composition, tmp_path, monkeypatch
):
    from alphadiana.bio import content

    # This is a constructed JSON serialization, never an inference run.
    value = {"episodes": [{"payload": "x" * (1024**2)} for _ in range(33)]}
    composition.runner.publish_capture(tmp_path, value)
    ref = content.ContentReference(
        path="predictions.lock.json", reference_path="predictions.reference.json"
    )
    assert len(ref.read(tmp_path, max_bytes=content.APOLLO_CAPTURE_MAX_BYTES)) > 32 * 1024**2
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    monkeypatch.setattr(content, "APOLLO_CAPTURE_MAX_BYTES", 100)
    with pytest.raises(ValueError, match="byte budget"):
        composition.runner.publish_capture(blocked, value)
    assert not list(blocked.iterdir())


def test_static_capture_budget_counts_both_decision_locations(composition, monkeypatch):
    from alphadiana.bio import content

    decision = {"path": "decision.json", "decision": {"payload": "x" * 1000}}
    receipt = {"units": [{"unit_id": "constructed", "readout_precheck": decision}]}
    units = [{"unit_id": "constructed", "readout_precheck": decision}]
    one = composition.runner.capture_size(receipt, content.APOLLO_CAPTURE_MAX_BYTES)
    envelope = composition.runner.capture_envelope(
        receipt, units, [], revision="c" * 32, preflight_sha="a" * 64
    )
    with pytest.raises(ValueError, match="byte budget"):
        composition.runner.capture_size(envelope, one + 100)


def test_capture_recovers_if_lock_publication_fails(composition, tmp_path, monkeypatch):
    import os

    real_link = os.link

    def fail_lock(source, destination):
        if destination.name == "predictions.lock.json":
            raise OSError("lock publication failed")
        return real_link(source, destination)

    # Make the second publication fail after the approved reference is visible.
    with monkeypatch.context() as patch:
        patch.setattr(os, "link", fail_lock)
        with pytest.raises(OSError, match="lock publication failed"):
            composition.runner.publish_capture(tmp_path, {"episodes": []})
    assert list(tmp_path.iterdir()) == []
    composition.runner.publish_capture(tmp_path, {"episodes": []})
    assert json.loads((tmp_path / "predictions.lock.json").read_text()) == {"episodes": []}
