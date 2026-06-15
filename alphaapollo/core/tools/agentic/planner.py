"""Deterministic natural-language decomposition for Phase 4 agentic workflows."""
from __future__ import annotations

import re
from typing import Any, Mapping

from .models import AgenticQueryPlan, AgenticToolStep

__all__ = ["decompose_biology_question"]

_GENE_TOKEN_RE = re.compile(r"\b[A-Z0-9]{2,10}\b")
_NON_GENE_TOKENS = {"GEO", "GSE", "GDS", "GSM", "PMC", "PMID"}

_KEGG_TERMS = ("kegg", "pathway", "gene", "module", "drug", "target")
_GRAPH_TERMS = (
    "graph",
    "topology",
    "hub",
    "centrality",
    "connect",
    "connection",
    "module",
    "region",
    "between",
    "path",
)
_OMICS_TERMS = (
    "omics",
    "single-cell",
    "single cell",
    "expression",
    "differential",
    "deg",
    "marker",
    "markers",
    "rna",
    "spatial",
    "multi-omics",
)
_LITERATURE_TERMS = ("literature", "paper", "papers", "pubmed", "citation", "evidence", "study")
_BIO_LITERATURE_TERMS = (
    "pubmed",
    "pmc",
    "publication",
    "publications",
    "paper",
    "papers",
    "citation",
    "citations",
    "literature",
)
_BIO_EXPRESSION_TERMS = (
    "geo",
    "gse",
    "gds",
    "gsm",
    "dataset",
    "datasets",
    "expression study",
    "study metadata",
)
_BIO_PROTEIN_TERMS = ("uniprot", "protein", "annotation", "isoform")
_BIO_TARGET_TERMS = (
    "open targets",
    "opentargets",
    "disease association",
    "target disease",
    "association score",
)
_BIO_DRUG_TERMS = (
    "chembl",
    "compound",
    "molecule",
    "activity",
    "inhibitor",
    "drug",
    "mechanism",
)


def _contains_any(question_lower: str, terms: tuple[str, ...]) -> bool:
    return any(term in question_lower for term in terms)


def _extract_gene_tokens(question: str) -> list[str]:
    genes: list[str] = []
    seen: set[str] = set()
    for match in _GENE_TOKEN_RE.findall(question):
        if match in _NON_GENE_TOKENS:
            continue
        if match not in seen:
            seen.add(match)
            genes.append(match)
    return genes


def _first_gene(genes: list[str]) -> str | None:
    return genes[0] if genes else None


def _assign_step_ids(step_specs: list[dict[str, Any]]) -> tuple[AgenticToolStep, ...]:
    assigned_ids = [f"step-{index:03d}" for index in range(1, len(step_specs) + 1)]
    steps: list[AgenticToolStep] = []
    for index, spec in enumerate(step_specs):
        depends_on = spec.get("depends_on", ())
        if depends_on == ("__kegg__",):
            depends_on = (assigned_ids[0],)
        steps.append(
            AgenticToolStep(
                step_id=assigned_ids[index],
                specialist=spec["specialist"],
                action=spec["action"],
                inputs=spec["inputs"],
                depends_on=depends_on,
                purpose=spec.get("purpose", ""),
                provenance=spec.get("provenance", ("decompose_biology_question:v1",)),
                warnings=spec.get("warnings", ()),
            )
        )
    return tuple(steps)


def decompose_biology_question(question: str, context: Mapping[str, Any] | None = None) -> AgenticQueryPlan:
    """Decompose a biology question into deterministic typed specialist steps."""

    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("question must be non-empty")

    question_lower = normalized_question.lower()
    genes = _extract_gene_tokens(normalized_question)
    context_payload = dict(context or {})
    base_inputs: dict[str, Any] = {"question": normalized_question, "genes": genes}
    if context_payload:
        base_inputs["context"] = context_payload
    bio_base_inputs = dict(base_inputs)
    bio_base_inputs["query"] = normalized_question
    target = _first_gene(genes)

    step_specs: list[dict[str, Any]] = []

    has_kegg = _contains_any(question_lower, _KEGG_TERMS) or bool(genes)
    if has_kegg:
        step_specs.append(
            {
                "specialist": "kegg",
                "action": "lookup_pathway_context",
                "inputs": dict(base_inputs),
                "purpose": "Retrieve pathway and gene context for the question.",
            }
        )

    if _contains_any(question_lower, _GRAPH_TERMS):
        graph_spec: dict[str, Any] = {
            "specialist": "graph",
            "action": "trace_pathway_topology",
            "inputs": dict(base_inputs),
            "purpose": "Trace topology, hub, module, or connection evidence.",
        }
        if has_kegg:
            graph_spec["depends_on"] = ("__kegg__",)
        step_specs.append(graph_spec)

    if _contains_any(question_lower, _OMICS_TERMS):
        step_specs.append(
            {
                "specialist": "omics",
                "action": "analyze_omics_evidence",
                "inputs": dict(base_inputs),
                "purpose": "Analyze expression, marker, spatial, or multi-omics support.",
            }
        )

    if _contains_any(question_lower, _LITERATURE_TERMS):
        literature_inputs = dict(base_inputs)
        literature_inputs["offline"] = True
        step_specs.append(
            {
                "specialist": "literature",
                "action": "offline_literature_search",
                "inputs": literature_inputs,
                "purpose": "Collect offline literature or citation evidence without network access.",
            }
        )

    if _contains_any(question_lower, _BIO_LITERATURE_TERMS):
        step_specs.append(
            {
                "specialist": "bio_literature",
                "action": "search_literature",
                "inputs": dict(bio_base_inputs),
                "purpose": "Search fixture-backed PubMed/PMC literature evidence.",
                "provenance": ("decompose_biology_question:bio:v1",),
            }
        )

    if _contains_any(question_lower, _BIO_EXPRESSION_TERMS):
        step_specs.append(
            {
                "specialist": "bio_expression",
                "action": "lookup_expression_dataset",
                "inputs": dict(bio_base_inputs),
                "purpose": "Lookup fixture-backed GEO expression dataset metadata.",
                "provenance": ("decompose_biology_question:bio:v1",),
            }
        )

    if _contains_any(question_lower, _BIO_PROTEIN_TERMS):
        protein_inputs = dict(bio_base_inputs)
        if target is not None:
            protein_inputs["target"] = target
        step_specs.append(
            {
                "specialist": "bio_protein",
                "action": "lookup_protein",
                "inputs": protein_inputs,
                "purpose": "Lookup fixture-backed UniProt protein annotation evidence.",
                "provenance": ("decompose_biology_question:bio:v1",),
            }
        )

    if _contains_any(question_lower, _BIO_TARGET_TERMS):
        target_inputs = dict(bio_base_inputs)
        if target is not None:
            target_inputs["target"] = target
        if "lung cancer" in question_lower:
            target_inputs["disease"] = "lung cancer"
        step_specs.append(
            {
                "specialist": "bio_target",
                "action": "lookup_target_disease_evidence",
                "inputs": target_inputs,
                "purpose": "Lookup fixture-backed Open Targets disease association evidence.",
                "provenance": ("decompose_biology_question:bio:v1",),
            }
        )

    if _contains_any(question_lower, _BIO_DRUG_TERMS):
        drug_inputs = dict(bio_base_inputs)
        if target is not None:
            drug_inputs["target"] = target
        step_specs.append(
            {
                "specialist": "bio_drug",
                "action": "lookup_drug_evidence",
                "inputs": drug_inputs,
                "purpose": "Lookup fixture-backed ChEMBL drug, mechanism, and activity evidence.",
                "provenance": ("decompose_biology_question:bio:v1",),
            }
        )

    plan_warnings: tuple[str, ...] = ()
    if not step_specs:
        plan_warnings = ("no_specific_specialist_keywords_detected",)
        step_specs.append(
            {
                "specialist": "kegg",
                "action": "lookup_pathway_context",
                "inputs": dict(base_inputs),
                "purpose": "Explore pathway context for an underspecified biology question.",
                "warnings": plan_warnings,
            }
        )

    return AgenticQueryPlan(
        question=normalized_question,
        steps=_assign_step_ids(step_specs),
        assumptions=("offline deterministic planner", "keyword-based decomposition"),
        provenance=("decompose_biology_question:v1",),
        warnings=plan_warnings,
    )
