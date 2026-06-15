"""Deterministic offline specialist lanes for Phase 4 agentic plans."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from .models import AgenticToolStep, SpecialistResult

SpecialistCallable = Callable[[AgenticToolStep, Mapping[str, Any]], SpecialistResult]

__all__ = [
    "SpecialistCallable",
    "default_specialist_registry",
    "default_specialist_registry_with_bio",
    "run_graph_specialist",
    "run_kegg_specialist",
    "run_literature_specialist",
    "run_omics_specialist",
]

_STOPWORDS = {
    "and",
    "are",
    "but",
    "can",
    "for",
    "from",
    "how",
    "into",
    "does",
    "with",
    "that",
    "the",
    "then",
    "this",
    "what",
    "when",
    "where",
    "which",
    "while",
}
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def default_specialist_registry() -> dict[str, SpecialistCallable]:
    """Return the default offline specialist registry in deterministic key order."""

    return {
        "kegg": run_kegg_specialist,
        "graph": run_graph_specialist,
        "omics": run_omics_specialist,
        "literature": run_literature_specialist,
    }


def default_specialist_registry_with_bio() -> dict[str, SpecialistCallable]:
    """Return Phase 4 default specialists composed with Phase 5 biology specialists."""

    from alphaapollo.core.tools.bio.agentic import default_expanded_specialist_registry

    return default_expanded_specialist_registry()


def _first_local_value(step: AgenticToolStep, context: Mapping[str, Any], key: str) -> Any:
    if key in step.inputs:
        return step.inputs[key]
    return context.get(key)


def _artifact_payload(step: AgenticToolStep, context: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: _first_local_value(step, context, key) for key in keys}


def _has_evidence(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, Mapping | tuple | list | set | frozenset):
        return bool(value)
    return True


def _evidence_count(artifacts: Mapping[str, Any]) -> int:
    return sum(1 for value in artifacts.values() if _has_evidence(value))


def run_kegg_specialist(step: AgenticToolStep, context: Mapping[str, Any]) -> SpecialistResult:
    """Summarize local KEGG evidence supplied by the plan step or dispatch context."""

    artifacts = _artifact_payload(step, context, ("genes", "pathways", "records", "resolved_symbols"))
    count = _evidence_count(artifacts)
    warnings = () if count else ("kegg_no_local_evidence",)
    return SpecialistResult(
        specialist="kegg",
        step_id=step.step_id,
        status="ok" if count else "skipped",
        summary=f"KEGG specialist found {count} local evidence fields for {step.step_id}.",
        artifacts=artifacts,
        provenance=("run_kegg_specialist:v1",),
        warnings=warnings,
    )


def run_graph_specialist(step: AgenticToolStep, context: Mapping[str, Any]) -> SpecialistResult:
    """Summarize local KGML graph/topology evidence."""

    artifacts = _artifact_payload(
        step,
        context,
        ("topology_trace", "kgml_regions", "hub_scores", "graph_summary"),
    )
    count = _evidence_count(artifacts)
    warnings = () if count else ("graph_no_local_evidence",)
    return SpecialistResult(
        specialist="graph",
        step_id=step.step_id,
        status="ok" if count else "skipped",
        summary=f"Graph specialist found {count} local evidence fields for {step.step_id}.",
        artifacts=artifacts,
        provenance=("run_graph_specialist:v1",),
        warnings=warnings,
    )


def run_omics_specialist(step: AgenticToolStep, context: Mapping[str, Any]) -> SpecialistResult:
    """Summarize local single-cell or multi-omics evidence."""

    artifacts = _artifact_payload(
        step,
        context,
        ("workflow", "deg", "enrichment", "pathway_activity", "multimodal"),
    )
    count = _evidence_count(artifacts)
    warnings = () if count else ("omics_no_local_evidence",)
    return SpecialistResult(
        specialist="omics",
        step_id=step.step_id,
        status="ok" if count else "skipped",
        summary=f"Omics specialist found {count} local evidence fields for {step.step_id}.",
        artifacts=artifacts,
        provenance=("run_omics_specialist:v1",),
        warnings=warnings,
    )


def _literature_tokens(step: AgenticToolStep) -> set[str]:
    gene_tokens = {
        str(gene).lower()
        for gene in step.inputs.get("genes", ())
        if str(gene).strip()
    }
    query = str(step.inputs.get("question", "")).lower()
    query_tokens = {
        token
        for token in _TOKEN_RE.findall(query)
        if len(token) > 2 and token not in _STOPWORDS
    }
    return gene_tokens | query_tokens


def _corpus_text(item: Mapping[str, Any]) -> str:
    return " ".join(str(item.get(field, "")) for field in ("title", "summary", "text")).lower()


def _item_id(item: Mapping[str, Any], index: int) -> str:
    return str(item.get("id") or item.get("doi") or item.get("title") or f"corpus-{index}")


def run_literature_specialist(step: AgenticToolStep, context: Mapping[str, Any]) -> SpecialistResult:
    """Search a supplied local literature corpus without web, PubMed, or RAG dependencies."""

    local_corpus = _first_local_value(step, context, "local_corpus")
    if not local_corpus:
        return SpecialistResult(
            specialist="literature",
            step_id=step.step_id,
            status="skipped",
            summary=f"Literature specialist skipped {step.step_id}: no local corpus supplied.",
            artifacts={"matches": []},
            provenance=("run_literature_specialist:v1",),
            warnings=("offline_literature_no_corpus",),
        )

    tokens = _literature_tokens(step)
    matches: list[Mapping[str, Any]] = []
    for index, item in enumerate(local_corpus, start=1):
        if not isinstance(item, Mapping):
            continue
        item_text = _corpus_text(item)
        if any(token in item_text for token in tokens):
            matches.append(item)

    if not matches:
        return SpecialistResult(
            specialist="literature",
            step_id=step.step_id,
            status="skipped",
            summary=f"Literature specialist matched 0 local corpus items for {step.step_id}: .",
            artifacts={"matches": []},
            provenance=("run_literature_specialist:v1",),
            warnings=("offline_literature_no_matches",),
        )

    ids = ", ".join(_item_id(item, index) for index, item in enumerate(matches, start=1))
    return SpecialistResult(
        specialist="literature",
        step_id=step.step_id,
        status="ok",
        summary=f"Literature specialist matched {len(matches)} local corpus items for {step.step_id}: {ids}.",
        artifacts={"matches": tuple(matches)},
        provenance=("run_literature_specialist:v1",),
    )
