"""Tests for packaged Bio experiment composition."""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.common.execution.bio.state_model import load_state_model_binding
from alphaapollo.data_preprocess.bio import (
    validate_gene_discovery_binding,
    validate_gene_discovery_dataset,
)
from examples.bio.config import (
    BioExperimentConfig,
    GeneDiscoveryRunConfig,
    load_bio_experiment_config,
)

REPO = Path(__file__).resolve().parents[3]
_DATASETS_BY_CONTEXT = {
    "k562": "replogle_k562_essential_full",
    "rpe1": "replogle_rpe1_essential_full",
    "hepg2": "nadig_hepg2_essential_full",
    "jurkat": "nadig_jurkat_essential_full",
}


def test_gene_and_drug_configs_share_grading_but_declare_distinct_tools() -> None:
    gene = load_bio_experiment_config("gene_discovery")
    drug = load_bio_experiment_config("drug_discovery")

    assert gene.rounds == drug.rounds == 15
    assert gene.model == drug.model == "gpt-5.6-sol"
    assert gene.reasoning_effort == drug.reasoning_effort == "high"
    assert gene.grading == drug.grading
    assert gene.tool_ids == ("state_predict",)
    assert drug.tool_ids == ("compound_profile", "compound_similarity")


def test_experiment_config_rejects_a_task_grader_budget_mismatch() -> None:
    raw = {
        "task": {
            "type": "gene_discovery",
            "rounds": 15,
            "proposal_budget_fraction": 0.10,
        },
        "model": {"name": "gpt-5.6-sol", "reasoning_effort": "high"},
        "tools": ["state_predict"],
        "grading": "bio_perturb_hd",
    }

    with pytest.raises(ValueError, match="budget fractions must match"):
        BioExperimentConfig.from_mapping(raw)


def _run_mapping(tmp_path: Path) -> dict[str, object]:
    return {
        "version": 2,
        "experiment": {
            "task": {
                "type": "gene_discovery",
                "rounds": 15,
                "proposal_budget_fraction": 0.05,
            },
            "model": {"name": "gpt-5.6-sol", "reasoning_effort": "high"},
            "tools": ["state_predict"],
            "grading": "bio_perturb_hd",
        },
        "inputs": {
            "state_model_dir": "model",
            "state_model_binding": "binding.yaml",
            "dataset_id": "replogle_k562_essential_full",
            "perturbhd_parquet": "perturbhd.parquet",
            "gpu": "6",
            "cells_per_perturbation": 8,
        },
        "inference_budget": {
            "total_candidate_cells": 4000,
            "max_state_calls": 16,
            "max_cells_per_candidate": 64,
            "seed_schedule": list(range(42, 58)),
        },
        "runtime": {"agent": "codex_via_pi", "session": {"timeout_s": 600}},
        "memory": {
            "mode": "off",
            "profile": "semantic",
            "cross_run": False,
            "backend": None,
            "backend_config": None,
        },
        "output": {"directory": "run"},
    }


def test_gene_run_config_resolves_paths_and_has_stable_digest(tmp_path: Path) -> None:
    source = tmp_path / "configs" / "gene.yaml"
    config = GeneDiscoveryRunConfig.from_mapping(
        _run_mapping(tmp_path), source=source, validate_inputs=False
    )

    assert config.inputs.state_model_dir == source.parent / "model"
    assert config.inputs.dataset_id == "replogle_k562_essential_full"
    assert config.inputs.run_dir == source.parent / "run"
    assert config.inputs.gpu == "6"
    assert config.inference_budget.max_state_calls == 16
    assert (
        config.digest
        == GeneDiscoveryRunConfig.from_mapping(
            config.to_mapping(), source=source, validate_inputs=False
        ).digest
    )


def test_gene_run_config_rejects_unknown_and_legacy_precomputed_fields(
    tmp_path: Path,
) -> None:
    raw = _run_mapping(tmp_path)
    raw["extra"] = True
    with pytest.raises(ValueError, match="contain exactly"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=tmp_path / "gene.yaml")

    raw = _run_mapping(tmp_path)
    inputs = raw["inputs"]
    assert isinstance(inputs, dict)
    inputs["precomputed_state_output"] = "state.h5ad"
    with pytest.raises(ValueError, match="contain exactly"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )


def test_gene_run_config_rejects_unknown_perturbhd_dataset(tmp_path: Path) -> None:
    raw = _run_mapping(tmp_path)
    inputs = raw["inputs"]
    assert isinstance(inputs, dict)
    inputs["dataset_id"] = "unknown"

    with pytest.raises(ValueError, match="inputs.dataset_id"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )


def test_gene_run_config_rejects_inference_budget_that_cannot_cover_rounds(
    tmp_path: Path,
) -> None:
    raw = _run_mapping(tmp_path)
    budget = raw["inference_budget"]
    assert isinstance(budget, dict)
    budget["max_state_calls"] = 2
    budget["seed_schedule"] = [42, 43]

    with pytest.raises(ValueError, match="one scout call"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )


def test_all_packaged_state_bindings_match_their_perturbhd_dataset() -> None:
    bindings = REPO / "alphaapollo/configs/bio/state/models"

    for path in sorted(bindings.glob("state-*.yaml")):
        binding = load_state_model_binding(path)
        validate_gene_discovery_binding(
            binding,
            _DATASETS_BY_CONTEXT[binding.model_spec.cell_context],
        )


def test_state_binding_rejects_a_different_perturbhd_context() -> None:
    binding = load_state_model_binding(
        REPO / "alphaapollo/configs/bio/state/models/state-fewshot-hepg2.yaml"
    )

    with pytest.raises(ValueError, match="model context does not match"):
        validate_gene_discovery_binding(binding, "replogle_k562_essential_full")


def test_perturbhd_dataset_id_rejects_a_different_analysis_file(tmp_path: Path) -> None:
    parquet = tmp_path / "replogle_rpe1_essential_full-h.all-all.pq"

    with pytest.raises(ValueError, match="parquet does not match dataset_id"):
        validate_gene_discovery_dataset("replogle_k562_essential_full", parquet)
