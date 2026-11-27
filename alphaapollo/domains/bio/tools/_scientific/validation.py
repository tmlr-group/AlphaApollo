"""Pure validation, path-leakage guards, and constructor binding checks."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from alphacore.artifacts.schemas import ArtifactRef

from alphaapollo.domains.bio.tools._scientific.catalog import BIO_TOOL_IDS, CORE_BIO_TOOL_IDS
from alphaapollo.domains.bio.tools.analysis_sandbox import (
    ANALYSIS_TOOL_IDS,
    BioAnalysisSandboxSuite,
)
from alphaapollo.domains.bio.tools.chemistry_sandbox import (
    CHEMISTRY_TOOL_IDS,
    BioChemistrySandboxSuite,
)
from alphaapollo.domains.bio.tools.database_retrieval import DatabaseRetriever
from alphaapollo.domains.bio.tools.knowledge_graph import KnowledgeGraphQuery
from alphaapollo.domains.bio.tools.research_protocol import (
    RESEARCH_TOOL_IDS,
    ResearchJournal,
    RoundBinding,
)
from alphaapollo.domains.bio.tools.retrieval_sandbox import (
    RETRIEVAL_TOOL_ID,
    BioRetrievalSandbox,
)
from alphaapollo.domains.bio.tools.sandbox import BioToolSandbox

_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def _finite_number(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _ensure_no_host_paths(value: Any, *, path: str = "$") -> None:
    """Fail closed if a backend or artifact tries to publish a host path."""

    if isinstance(value, str):
        if value.startswith(("/", "~/")) or _WINDOWS_ABSOLUTE_PATH.match(value):
            raise ValueError(f"{path} contains a host path")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _ensure_no_host_paths(item, path=f"{path}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            _ensure_no_host_paths(item, path=f"{path}[{index}]")


def _manifest_candidates(data: Mapping[str, Any]) -> tuple[str, ...]:
    """The ordered candidates a STATE manifest claims its matrix covers."""

    raw = data.get("candidate_ids")
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, (str, bytes))
        or not raw
        or any(not isinstance(item, str) or not item.strip() for item in raw)
    ):
        raise ValueError("STATE response manifest has no valid candidate_ids")
    candidates = tuple(raw)
    if len(set(candidates)) != len(candidates):
        raise ValueError("STATE response manifest candidate_ids must be unique")
    if data.get("candidate_count") != len(candidates):
        raise ValueError("STATE response manifest candidate_count is inconsistent")
    return candidates


def _artifact_ref_payload(ref: ArtifactRef) -> dict[str, Any]:
    """Expose identity and lineage, but never a filesystem/content location."""

    provenance = None
    if ref.provenance is not None:
        provenance = {
            "id": ref.provenance.id,
            "version": ref.provenance.version,
            "hash": ref.provenance.hash,
        }
    return {
        "id": ref.id,
        "hash": ref.hash,
        "type": ref.type,
        "created_by": ref.created_by,
        "provenance": provenance,
    }


def require_candidate_coverage(result: Mapping[str, Any], *, candidates: Sequence[str]) -> None:
    reported = tuple(row["candidate_id"] for row in result["candidate_dispositions"])
    if reported != tuple(candidates):
        raise ValueError("analysis dispositions must preserve complete manifest order")


def require_retrieval_coverage(
    result: Mapping[str, Any],
    *,
    candidate_ids: Sequence[str],
    evidence_kinds: Sequence[str],
) -> None:
    reported = {
        (row["candidate_id"], row["evidence_kind"]) for row in result["candidate_dispositions"]
    }
    if reported != {
        (candidate_id, kind) for candidate_id in candidate_ids for kind in evidence_kinds
    }:
        raise ValueError("retrieval must disposition every requested candidate and kind")
    if any(row["candidate_id"] not in set(candidate_ids) for row in result["rows"]):
        raise ValueError("retrieval returned a candidate the model did not request")


def validate_allowed_bindings(
    *,
    allowed_tool_ids: Iterable[str] | None,
    state_basal_artifact: ArtifactRef | None,
    analysis_sandbox_suite: BioAnalysisSandboxSuite | None,
    chemistry_sandbox_suite: BioChemistrySandboxSuite | None,
    response_matrix_sandbox: BioToolSandbox | None,
    database_retriever: DatabaseRetriever | None,
    knowledge_graph: KnowledgeGraphQuery | None,
    retrieval_sandbox: BioRetrievalSandbox | None,
    research_journal: ResearchJournal | None,
    research_binding: RoundBinding | None,
) -> frozenset[str]:
    """Ensure every allowed task-bound tool matches its composition-bound capability."""

    allowed = frozenset(CORE_BIO_TOOL_IDS if allowed_tool_ids is None else allowed_tool_ids)
    unknown = allowed.difference(BIO_TOOL_IDS)
    if unknown:
        raise ValueError(f"unknown Apollo-Bio tool ids: {sorted(unknown)!r}")
    research_tools = allowed.intersection(RESEARCH_TOOL_IDS)
    if research_tools or research_journal is not None or research_binding is not None:
        if (
            research_tools != frozenset(RESEARCH_TOOL_IDS)
            or research_journal is None
            or research_binding is None
            or "state_predict" not in allowed
        ):
            raise ValueError("research tools require a journal, round binding and state_predict")
    if ("bio_database_retrieve" in allowed) != (database_retriever is not None):
        raise ValueError("bio_database_retrieve requires exactly one task-bound database retriever")
    if ("bio_kg_query" in allowed) != (knowledge_graph is not None):
        raise ValueError("bio_kg_query requires exactly one task-bound KG backend")
    enabled_analysis = allowed.intersection(ANALYSIS_TOOL_IDS)
    if enabled_analysis and analysis_sandbox_suite is None:
        raise ValueError(f"{sorted(enabled_analysis)!r} require an analysis sandbox suite")
    if analysis_sandbox_suite is not None and not enabled_analysis:
        raise ValueError("an analysis sandbox suite was supplied but no analysis tool is allowed")
    enabled_chemistry = allowed.intersection(CHEMISTRY_TOOL_IDS)
    if enabled_chemistry and chemistry_sandbox_suite is None:
        raise ValueError(f"{sorted(enabled_chemistry)!r} require a chemistry sandbox suite")
    if chemistry_sandbox_suite is not None and not enabled_chemistry:
        raise ValueError("a chemistry sandbox suite was supplied but no chemistry tool is allowed")
    if "response_matrix_inspect" in allowed and response_matrix_sandbox is None:
        raise ValueError("response_matrix_inspect requires a canonical BioToolSandbox")
    if response_matrix_sandbox is not None:
        if response_matrix_sandbox.tool_id != "response_matrix_inspect":
            raise ValueError("response_matrix_sandbox has the wrong tool binding")
        if "response_matrix_inspect" not in allowed:
            raise ValueError("response_matrix_sandbox was supplied but the tool is not allowed")
    if RETRIEVAL_TOOL_ID in allowed and retrieval_sandbox is None:
        raise ValueError(f"{RETRIEVAL_TOOL_ID} requires a task-bound retrieval sandbox")
    if retrieval_sandbox is not None and RETRIEVAL_TOOL_ID not in allowed:
        raise ValueError("a retrieval sandbox was supplied but the tool is not allowed")
    if "state_predict" in allowed and state_basal_artifact is None:
        raise ValueError("state_predict requires a composition-bound basal artifact")
    if state_basal_artifact is not None and "state_predict" not in allowed:
        raise ValueError("state_basal_artifact was supplied but state_predict is not allowed")
    return allowed


def validate_candidate_sets(
    *,
    frozen_candidate_ids: Iterable[str],
    ranking_candidate_ids: Iterable[str] | None,
    knowledge_graph: KnowledgeGraphQuery | None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Validate frozen task candidates, ranking scope, and KG coverage."""

    candidates = tuple(frozen_candidate_ids)
    if (
        not candidates
        or len(candidates) != len(set(candidates))
        or any(not isinstance(item, str) or not item.strip() for item in candidates)
    ):
        raise ValueError("frozen_candidate_ids must be unique non-empty strings")
    ranking_candidates = (
        candidates if ranking_candidate_ids is None else tuple(ranking_candidate_ids)
    )
    if (
        not ranking_candidates
        or len(ranking_candidates) != len(set(ranking_candidates))
        or not set(ranking_candidates).issubset(candidates)
    ):
        raise ValueError("ranking_candidate_ids must be a non-empty unique frozen subset")
    if knowledge_graph is not None and knowledge_graph.candidate_ids != frozenset(candidates):
        raise ValueError("KG bindings must cover exactly the frozen task candidates")
    return frozenset(candidates), frozenset(ranking_candidates)
