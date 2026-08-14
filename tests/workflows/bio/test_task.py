from __future__ import annotations

import ast

import pytest

from alphaapollo.workflows.bio.task import PRESETS, make_task, perturbations, to_pert_value
from scripts.bio_weights import checkpoint_perturbations
from tests.workflows.bio.conftest import CYTOKINE_PERTS, DRUG_PERTS, GENE_PERTS


def _proposal(literal: str) -> dict:
    """Split a Tahoe literal back into the fields an LLM proposal would carry."""
    ((drug, conc, unit),) = ast.literal_eval(literal)
    return {"drug": drug, "conc": conc, "unit": unit}


@pytest.mark.parametrize(
    "proposal, expected",
    [
        (
            {"drug": "8-Hydroxyquinoline", "conc": 0.05, "unit": "uM"},
            "[('8-Hydroxyquinoline', 0.05, 'uM')]",
        ),
        ({"drug": "Paclitaxel", "conc": 1.0, "unit": "uM"}, "[('Paclitaxel', 1.0, 'uM')]"),
    ],
)
def test_molecular_pert_value_is_exact_tahoe_literal(molecular_adata, tmp_path, proposal, expected):
    task = make_task("molecular", molecular_adata, tmp_path)
    assert to_pert_value(task, proposal) == expected


@pytest.mark.parametrize("literal", [p for p in DRUG_PERTS if p != PRESETS["molecular"]["control"]])
def test_molecular_pert_value_round_trips_into_candidates(molecular_adata, tmp_path, literal):
    task = make_task("molecular", molecular_adata, tmp_path)
    assert to_pert_value(task, _proposal(literal)) in task.candidates


def test_gene_pert_value_is_the_symbol(gene_adata, tmp_path):
    task = make_task("gene", gene_adata, tmp_path)
    assert to_pert_value(task, {"gene": "TP53"}) == "TP53"


def test_cytokine_pert_value_is_the_name(cytokine_adata, tmp_path):
    """Molecular is the only task that composes a literal; the rest pass the label through."""
    task = make_task("cytokine", cytokine_adata, tmp_path)
    assert to_pert_value(task, {"cytokine": "IFN-alpha1"}) == "IFN-alpha1"


def test_make_task_cytokine_uses_preset_and_drops_control(cytokine_adata, tmp_path):
    task = make_task("cytokine", cytokine_adata, tmp_path)
    assert (task.name, task.pert_col, task.control) == ("cytokine", "cytokine", "PBS")
    assert task.candidates == tuple(p for p in CYTOKINE_PERTS if p != "PBS")


def test_make_task_gene_uses_preset_and_drops_control(gene_adata, tmp_path):
    task = make_task("gene", gene_adata, tmp_path)
    assert (task.name, task.pert_col, task.control) == ("gene", "gene", "non-targeting")
    assert task.adata == gene_adata
    assert task.candidates == ("TP53", "MYC", "EGFR")


def test_make_task_molecular_uses_preset_and_drops_control(molecular_adata, tmp_path):
    task = make_task("molecular", molecular_adata, tmp_path)
    assert (task.name, task.pert_col, task.control) == (
        "molecular",
        "drugname_drugconc",
        "[('DMSO_TF', 0.0, 'uM')]",
    )
    assert task.candidates == tuple(p for p in DRUG_PERTS if "DMSO_TF" not in p)


def test_perturbations_dedupes_many_cells_per_perturbation(gene_adata):
    values = perturbations(gene_adata, "gene", "non-targeting")
    assert values == tuple(p for p in GENE_PERTS if p != "non-targeting")
    assert len(values) == len(set(values))
    assert "non-targeting" not in values


def test_candidates_are_intersected_with_the_checkpoint_map(gene_adata, checkpoint_dir):
    """A perturbation the checkpoint never saw makes STATE fail or return nonsense."""
    task = make_task(
        "gene", gene_adata, checkpoint_dir, trained=checkpoint_perturbations(checkpoint_dir)
    )

    assert set(task.candidates) == {"TP53", "MYC"}
    assert "EGFR" not in task.candidates


def test_candidates_fall_back_to_the_dataset_without_a_map(gene_adata, tmp_path):
    task = make_task("gene", gene_adata, tmp_path)

    assert set(task.candidates) == set(GENE_PERTS) - {"non-targeting"}
