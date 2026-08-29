"""Tests for packaged Bio experiment composition."""

from __future__ import annotations

import pytest

from examples.bio.config import BioExperimentConfig, load_bio_experiment_config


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
