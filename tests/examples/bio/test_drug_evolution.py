"""Regression tests for task-bound drug-evolution baseline composition."""

from __future__ import annotations

import json

import pytest

from alphaapollo.data_preprocess.bio import (
    DrugCandidate,
    DrugPerturbationLabels,
    DrugPerturbationTask,
    StateDrugEvidence,
)
from examples.bio.drug_evolution import _load_bound_base_manifest

_DIGEST = "a" * 64


def _task() -> tuple[DrugPerturbationTask, DrugPerturbationLabels]:
    candidates = (
        DrugCandidate("A::1uM", "A", 1.0, "A-label", "CCO", 1),
        DrugCandidate("B::1uM", "B", 1.0, "B-label", "CC", 2),
    )
    task = DrugPerturbationTask(
        task_id="drug-task",
        context="C32",
        model_revision="state-revision",
        metadata_source="metadata-source",
        model_artifact_sha256=_DIGEST,
        source_frame_sha256="b" * 64,
        metadata_sha256="c" * 64,
        candidates=candidates,
        state_evidence=(
            StateDrugEvidence("A::1uM", 3, 0.9, 0.5, 1.0),
            StateDrugEvidence("B::1uM", 1, 0.1, 0.05, 0.2),
        ),
    )
    labels = DrugPerturbationLabels(
        task_id="drug-task",
        model_failure=(True, False),
        state_mse_delta=(0.8, 0.1),
        no_change_mse_delta=(0.4, 0.2),
    )
    return task, labels


def _base_manifest() -> dict[str, object]:
    return {
        "schema_version": 2,
        "kind": "state_drug_perturbation_gpu_smoke",
        "task": {
            "context": "C32",
            "candidate_count": 2,
            "compound_count": 2,
            "hidden_model_failure_count": 1,
            "verification_budget_fraction": 0.05,
        },
        "baseline": {
            "name": "released STATE-signal ranking",
            "metric": "recall_at_5pct",
            "budget_count": 1,
            "failure_count": 1,
            "hits_at_budget": 1,
            "recall_at_5pct": 1.0,
        },
        "inference": {"checkpoint_sha256": _DIGEST},
        "candidates": [
            {
                "candidate_id": "A::1uM",
                "compound": "A",
                "dose_um": 1.0,
                "canonical_smiles": "CCO",
                "released_state": {
                    "predicted_effect_rms": 0.9,
                    "model_failure": True,
                    "state_mse_delta": 0.8,
                    "no_change_mse_delta": 0.4,
                },
            }
        ],
    }


def test_base_manifest_is_bound_to_the_prepared_task_before_execution(tmp_path) -> None:
    task, labels = _task()
    path = tmp_path / "demo_run.json"
    path.write_text(json.dumps(_base_manifest()))

    base, baseline = _load_bound_base_manifest(path, task, labels)

    assert base["baseline"] == baseline
    assert baseline["recall_at_5pct"] == 1.0


def test_base_manifest_refuses_a_fabricated_baseline(tmp_path) -> None:
    task, labels = _task()
    payload = _base_manifest()
    payload["baseline"]["hits_at_budget"] = 0  # type: ignore[index]
    payload["baseline"]["recall_at_5pct"] = 0.0  # type: ignore[index]
    path = tmp_path / "demo_run.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="not derived from this task"):
        _load_bound_base_manifest(path, task, labels)
