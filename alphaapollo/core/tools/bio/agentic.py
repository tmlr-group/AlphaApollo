"""Agentic specialist adapters for fixture-first expanded biology evidence tools."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alphaapollo.core.tools.agentic.models import AgenticToolStep, SpecialistResult
from alphaapollo.core.tools.agentic.specialists import SpecialistCallable, default_specialist_registry

from .services import (
    lookup_drug_evidence,
    lookup_expression_dataset,
    lookup_protein,
    lookup_target_disease_evidence,
    search_literature,
)

__all__ = [
    "default_expanded_specialist_registry",
    "expanded_biology_specialist_registry",
    "run_bio_drug_specialist",
    "run_bio_expression_specialist",
    "run_bio_literature_specialist",
    "run_bio_protein_specialist",
    "run_bio_target_specialist",
]


def _first_value(step: AgenticToolStep, context: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in step.inputs:
            return step.inputs[key]
        if key in context:
            return context[key]
    return None


def _query(step: AgenticToolStep, context: Mapping[str, Any]) -> str:
    value = _first_value(step, context, "query", "question")
    if value is None:
        return ""
    return str(value)


def _first_gene(step: AgenticToolStep, context: Mapping[str, Any]) -> str | None:
    genes = _first_value(step, context, "genes")
    if isinstance(genes, str) and genes.strip():
        return genes.strip()
    if isinstance(genes, (tuple, list)) and genes:
        for gene in genes:
            text = str(gene).strip()
            if text:
                return text
    return None


def _fixture(step: AgenticToolStep, context: Mapping[str, Any], key: str, default: str) -> str:
    value = _first_value(step, context, key)
    if value is None:
        return default
    return str(value)


def _target(step: AgenticToolStep, context: Mapping[str, Any]) -> str:
    value = _first_value(step, context, "target")
    if value is not None and str(value).strip():
        return str(value).strip()
    gene = _first_gene(step, context)
    if gene:
        return gene
    return _query(step, context)


def _disease(step: AgenticToolStep, context: Mapping[str, Any]) -> str | None:
    value = _first_value(step, context, "disease")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _specialist_result(name: str, step: AgenticToolStep, result: Any) -> SpecialistResult:
    return SpecialistResult(
        specialist=name,
        step_id=step.step_id,
        status=result.status,
        summary=f"{name} returned {len(result.records)} records for {step.step_id}.",
        artifacts={"evidence_result": result.to_dict()},
        provenance=(f"run_{name}_specialist:v1",),
        warnings=tuple(result.warnings) + tuple(result.errors),
    )


def run_bio_literature_specialist(
    step: AgenticToolStep, context: Mapping[str, Any]
) -> SpecialistResult:
    """Run fixture-first literature evidence search for an agentic step."""

    result = search_literature(
        _query(step, context),
        fixture=_fixture(step, context, "literature_fixture", "pubmed_egfr_resistance.json"),
    )
    return _specialist_result("bio_literature", step, result)


def run_bio_expression_specialist(
    step: AgenticToolStep, context: Mapping[str, Any]
) -> SpecialistResult:
    """Run fixture-first expression dataset metadata lookup for an agentic step."""

    result = lookup_expression_dataset(
        _query(step, context),
        fixture=_fixture(step, context, "expression_fixture", "geo_gse_fixture.json"),
    )
    return _specialist_result("bio_expression", step, result)


def run_bio_protein_specialist(step: AgenticToolStep, context: Mapping[str, Any]) -> SpecialistResult:
    """Run fixture-first protein annotation lookup for an agentic step."""

    result = lookup_protein(
        _target(step, context),
        fixture=_fixture(step, context, "protein_fixture", "uniprot_tp53.json"),
    )
    return _specialist_result("bio_protein", step, result)


def run_bio_target_specialist(step: AgenticToolStep, context: Mapping[str, Any]) -> SpecialistResult:
    """Run fixture-first target/disease evidence lookup for an agentic step."""

    result = lookup_target_disease_evidence(
        _target(step, context),
        disease=_disease(step, context),
        fixture=_fixture(step, context, "target_fixture", "opentargets_egfr_lung_cancer.json"),
    )
    return _specialist_result("bio_target", step, result)


def run_bio_drug_specialist(step: AgenticToolStep, context: Mapping[str, Any]) -> SpecialistResult:
    """Run fixture-first ChEMBL drug and activity evidence lookup for an agentic step."""

    result = lookup_drug_evidence(
        _query(step, context),
        target=_target(step, context),
        fixture=_fixture(step, context, "drug_fixture", "chembl_gefitinib.json"),
    )
    return _specialist_result("bio_drug", step, result)


def expanded_biology_specialist_registry() -> dict[str, SpecialistCallable]:
    """Return only Phase 5 expanded biology specialists in deterministic order."""

    return {
        "bio_literature": run_bio_literature_specialist,
        "bio_expression": run_bio_expression_specialist,
        "bio_protein": run_bio_protein_specialist,
        "bio_target": run_bio_target_specialist,
        "bio_drug": run_bio_drug_specialist,
    }


def default_expanded_specialist_registry() -> dict[str, SpecialistCallable]:
    """Return Phase 4 default specialists followed by Phase 5 biology specialists."""

    return {
        **default_specialist_registry(),
        **expanded_biology_specialist_registry(),
    }
