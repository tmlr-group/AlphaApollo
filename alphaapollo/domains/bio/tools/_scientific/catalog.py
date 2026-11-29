"""Model-visible Apollo-Bio tool specs, schema projection, and catalog builder."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from alphaapollo.domains.bio.chemistry import CompoundProfileInput, CompoundSimilarityInput
from alphaapollo.domains.bio.tools._scientific.contracts import (
    BIO_TOOL_SOURCE,
    ArtifactGetInput,
    BenchmarkValidateInput,
    EffectToHitRankInput,
    ResponseAnalyzeInput,
    ResponseMatrixInspectInput,
    StatePredictInput,
)
from alphaapollo.domains.bio.tools.analysis import (
    AnndataQcInput,
    DifferentialExpressionInput,
    FeatureLookupInput,
    PathwayEnrichInput,
)
from alphaapollo.domains.bio.tools.database_retrieval import DatabaseRetrieveInput
from alphaapollo.domains.bio.tools.knowledge_graph import KnowledgeGraphQueryInput
from alphaapollo.domains.bio.tools.research_protocol import (
    RESEARCH_TOOL_IDS,
    ExperimentInterpretation,
    ExperimentPlan,
)
from alphaapollo.domains.bio.tools.retrieval import BioRetrieveInput
from alphaapollo.domains.bio.tools.retrieval_sandbox import RETRIEVAL_TOOL_ID
from alphaapollo.tool_execution.tools import ToolCatalog, ToolSpec

_CATALOG_UNENFORCED_SCHEMA_KEYS = frozenset({"default", "minLength", "maxLength", "title", "$defs"})


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    """Project Pydantic's schema onto the subset ToolCatalog enforces.

    Pydantic remains the executor's strict argument authority. ToolCatalog
    intentionally rejects descriptive or unenforced JSON Schema keywords so a
    model-visible declaration cannot promise validation the catalog skips.
    """

    schema = model.model_json_schema()
    definitions = schema.get("$defs", {})

    def project(value: Any) -> Any:
        if isinstance(value, dict):
            if "$ref" in value:
                return project(definitions[value["$ref"].removeprefix("#/$defs/")])
            if value.get("anyOf") == [{"type": "number"}, {"type": "integer"}]:
                return {"type": "number"}
            return {
                key: project(item)
                for key, item in value.items()
                if key not in _CATALOG_UNENFORCED_SCHEMA_KEYS
            }
        if isinstance(value, list):
            return [project(item) for item in value]
        return value

    return project(schema)


_TOOL_DEFINITIONS = (
    (
        "bio_kg_query",
        "Explore cited KG neighborhoods for task candidates using operator-bound entity IDs. "
        "Returns source relations and directions, snapshot provenance, coverage and mapping "
        "status. Traversal is undirected exploration, not a causal path or perturbation score. "
        "Experimental effect/test edges are excluded. Unmapped/no_match describes coverage, "
        "not zero biological effect. Maximum two hops and 100 edges across all candidates.",
        KnowledgeGraphQueryInput,
    ),
    (
        "record_experiment_plan",
        "Lock the hypothesis, ordered STATE allocation, prediction and falsification condition "
        "before state_predict. One immutable plan per research round.",
        ExperimentPlan,
    ),
    (
        "record_experiment_interpretation",
        "Record an interpretation with 1-20 distinct claims using the exact returned STATE "
        "effects and response_manifest_artifact_id. Incorrect claims may be corrected.",
        ExperimentInterpretation,
    ),
    (
        "bio_database_retrieve",
        "Use to investigate candidate gene function, interactions or pathway evidence relevant to"
        " the task. "
        "Returns per-candidate, per-source records, citations and explicit retrieval status. "
        "Records include article abstracts, protein functions, pathway mechanisms and "
        "expression definitions with source links. Related protein context is resolved "
        "automatically. "
        "Omit sources or pass [] to query all active databases; repeated queries reuse cached "
        "responses. "
        "A no_match or unavailable result describes retrieval coverage, not a measured zero "
        "perturbation effect.",
        DatabaseRetrieveInput,
    ),
    (
        "state_predict",
        "Use to obtain new predicted cellular responses for selected perturbations when "
        "additional evidence can improve a decision. "
        "The runner binds the basal cell state, context, checkpoint and sampling budget. "
        "Returns effect summaries and result.response_manifest_artifact_id for matrix, QC, "
        "feature and differential-expression tools. "
        "Read effect_semantics and score_direction when present to interpret the scores; returned"
        " summaries are model predictions.",
        StatePredictInput,
    ),
    (
        "response_analyze",
        "Use when a STATE manifest's effects or cumulative evidence can inform a decision. "
        "Returns effects, their declared semantics and artifact.id for effect_to_hit_rank. "
        "This reads existing predictions without buying new STATE cells or benchmark labels.",
        ResponseAnalyzeInput,
    ),
    (
        "response_matrix_inspect",
        "Use when matrix dimensions, axes or storage affect which analysis is appropriate. "
        "Accepts a granted response manifest and returns shape/axes/dtype/storage metadata for "
        "its predicted-cell matrix. "
        "It does not return expression values. Use feature_lookup for named feature presence or "
        "the analysis tools for biological measurements.",
        ResponseMatrixInspectInput,
    ),
    (
        "effect_to_hit_rank",
        "Use to compute a complete ranking from an existing response_analyze artifact. "
        "Auto uses cumulative mean evidence when available; latest uses the latest effects. "
        "Returns scores, ranking and score_scope. Signed target effects sort descending; "
        "other metrics use absolute magnitude. Interpret the declared metric: global expression "
        "impact ranks are distinct from target-specific Hallmark ranks.",
        EffectToHitRankInput,
    ),
    (
        "artifact_get",
        "Use when the contents or provenance of a granted JSON artifact can resolve a question. "
        "Returns artifact metadata and content, using an ID supplied by the task or an earlier "
        "tool result. "
        "H5AD matrices require matrix/analysis tools; this tool reads JSON artifacts only.",
        ArtifactGetInput,
    ),
    (
        "feature_lookup",
        "Use when interpreting evidence requires knowing whether named genes/features occur on "
        "the matrix axis. "
        "Accepts a granted response manifest and exact task-visible feature IDs. "
        "Returns feature presence and annotations, not expression values; missing features "
        "describe model coverage rather than a zero biological effect.",
        FeatureLookupInput,
    ),
    (
        "anndata_qc",
        "Use when cell quality or sample support could affect confidence in expression evidence. "
        "Accepts a granted response manifest and returns per-candidate cell-quality summaries and"
        " explicit candidate dispositions. "
        "QC supplies reliability evidence; it does not compute the target phenotype score.",
        AnndataQcInput,
    ),
    (
        "differential_expression",
        "Use to investigate which genes change under each perturbation relative to the bound "
        "controls. "
        "Accepts a granted response manifest; preprocessing, controls and statistical method are "
        "bound by the runner. "
        "Returns per-candidate differential-expression statistics and artifact.id for "
        "pathway_enrich. "
        "top_n bounds the retained DE rows per candidate; pathway_enrich uses those retained rows. "
        "Expression differences are mechanistic evidence, distinct from a frozen phenotype "
        "readout.",
        DifferentialExpressionInput,
    ),
    (
        "pathway_enrich",
        "Use to connect differential-expression evidence to the task's biological pathways. "
        "Requires artifact.id returned by differential_expression, not a response manifest or "
        "matrix ID. "
        "Returns per-candidate enrichment statistics using the runner-bound gene sets and "
        "retained DE rows. "
        "top_n bounds returned pathway rows per candidate; a small upstream DE top_n limits "
        "enrichment support. "
        "Enrichment evidence is distinct from the frozen phenotype readout used for ranking.",
        PathwayEnrichInput,
    ),
    (
        "compound_profile",
        "Compute bounded RDKit descriptors for task-visible compound-dose candidates.",
        CompoundProfileInput,
    ),
    (
        "compound_similarity",
        "Compare task-visible compounds with a fixed Morgan-fingerprint Tanimoto metric.",
        CompoundSimilarityInput,
    ),
    (
        RETRIEVAL_TOOL_ID,
        "Retrieve cited public evidence for task-visible candidates from a bound snapshot.",
        BioRetrieveInput,
    ),
    (
        "benchmark_validate",
        "Validate a ranking in a sandbox and return aggregate metrics only.",
        BenchmarkValidateInput,
    ),
)

_INPUT_MODELS: dict[str, type[BaseModel]] = {
    tool_id: model for tool_id, _, model in _TOOL_DEFINITIONS
}
BIO_TOOL_SPECS = tuple(
    ToolSpec(
        tool_id=tool_id,
        description=description,
        parameters=_schema(model),
        source=BIO_TOOL_SOURCE,
    )
    for tool_id, description, model in _TOOL_DEFINITIONS
)
BIO_TOOL_IDS = tuple(spec.tool_id for spec in BIO_TOOL_SPECS)
# Each of these needs a composition-bound profile, reference, or gene set before it can run.
_TASK_BOUND_TOOL_IDS = frozenset(
    {
        *RESEARCH_TOOL_IDS,
        "bio_database_retrieve",
        "feature_lookup",
        "bio_kg_query",
        "anndata_qc",
        "differential_expression",
        "pathway_enrich",
        "response_matrix_inspect",
        "compound_profile",
        "compound_similarity",
        RETRIEVAL_TOOL_ID,
    }
)
CORE_BIO_TOOL_IDS = tuple(
    tool_id for tool_id in BIO_TOOL_IDS if tool_id not in _TASK_BOUND_TOOL_IDS
)


def bio_tool_catalog() -> ToolCatalog:
    """Return the model-visible Apollo-Bio catalog (never a test evaluator)."""

    return ToolCatalog(BIO_TOOL_SPECS)
