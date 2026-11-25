"""Constrained scientific tools for Apollo-Bio evolution.

This module deliberately contains composition and policy, not a benchmark
implementation.  STATE and validation are injected capabilities; in particular
there is no test evaluator in the model-visible catalog.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

from alphacore.artifacts.schemas import ArtifactRef, ProvenanceRef, require_json_value
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from alphaapollo.domains.bio.chemistry import CompoundProfileInput, CompoundSimilarityInput
from alphaapollo.domains.bio.tools.analysis import (
    AnndataQcInput,
    DifferentialExpressionInput,
    FeatureLookupInput,
    PathwayEnrichInput,
)
from alphaapollo.domains.bio.tools.analysis_sandbox import (
    ANALYSIS_TOOL_IDS,
    BioAnalysisSandboxSuite,
)
from alphaapollo.domains.bio.tools.chemistry_sandbox import (
    CHEMISTRY_TOOL_IDS,
    BioChemistrySandboxSuite,
)
from alphaapollo.domains.bio.tools.database_retrieval import (
    DatabaseRetrieveInput,
    DatabaseRetriever,
)
from alphaapollo.domains.bio.tools.evidence import BioSandboxReceipt
from alphaapollo.domains.bio.tools.knowledge_graph import (
    KnowledgeGraphQuery,
    KnowledgeGraphQueryInput,
)
from alphaapollo.domains.bio.tools.research_protocol import (
    RESEARCH_TOOL_IDS,
    ExperimentInterpretation,
    ExperimentPlan,
    ResearchJournal,
    RoundBinding,
)
from alphaapollo.domains.bio.tools.retrieval import BioRetrieveInput
from alphaapollo.domains.bio.tools.retrieval_http import RetrievalUnavailable
from alphaapollo.domains.bio.tools.retrieval_sandbox import (
    RETRIEVAL_TOOL_ID,
    BioRetrievalSandbox,
)
from alphaapollo.domains.bio.tools.sandbox import BioToolSandbox
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.tool_execution.tools import ToolCatalog, ToolSpec

BIO_TOOL_SOURCE = "apollo-bio"

_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True)
_JSON_ARTIFACT_TYPE = "application/vnd.alphaapollo.bio+json"
PREDICTED_CELLS_ARTIFACT_TYPE = "application/x-anndata+h5ad"
STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE = "application/vnd.alphaapollo.bio.state-response+json"
_VALIDATION_FIELDS = (
    "recall_at_budget",
    "recall_at_fdr",
    "evaluation_receipt_digest",
)
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_CATALOG_UNENFORCED_SCHEMA_KEYS = frozenset({"default", "minLength", "maxLength", "title", "$defs"})


class StatePredictInput(BaseModel):
    """The basal state is composition-bound; the model selects candidates only."""

    model_config = _STRICT

    candidate_ids: list[str] = Field(
        min_length=1,
        description=(
            "Distinct perturbation IDs from the task's candidate list. The runner binds the cell "
            "context, basal controls, checkpoint and sampling budget."
        ),
    )


class ResponseAnalyzeInput(BaseModel):
    model_config = _STRICT

    response_artifact_id: str = Field(
        min_length=1,
        description=(
            "STATE response_manifest_artifact_id returned by state_predict; "
            "not a matrix or sandbox receipt ID."
        ),
    )


class ResponseMatrixInspectInput(BaseModel):
    model_config = _STRICT

    response_manifest_artifact_id: str = Field(
        min_length=1,
        description=(
            "Granted response manifest ID from the task or state_predict "
            "result.response_manifest_artifact_id; not predicted_cells_artifact_id or a "
            "filesystem path."
        ),
    )


class EffectToHitRankInput(BaseModel):
    model_config = _STRICT

    analysis_artifact_id: str = Field(
        min_length=1,
        description=(
            "artifact.id returned by response_analyze (kind=response_analysis). "
            "STATE manifests and sandbox evidence/receipt IDs are invalid."
        ),
    )
    score_scope: Literal["auto", "cumulative", "latest"] = Field(
        default="auto",
        description=(
            "auto uses cumulative effect_mean when available, otherwise latest effects; "
            "cumulative requires accumulated evidence; latest uses only one STATE call."
        ),
    )


class ArtifactGetInput(BaseModel):
    model_config = _STRICT

    artifact_id: str = Field(
        min_length=1,
        description=(
            "Granted JSON artifact ID from the task or a tool response's artifact.id. H5AD matrix"
            " IDs require the matrix/analysis tools instead."
        ),
    )


class BenchmarkValidateInput(BaseModel):
    model_config = _STRICT

    ranking_artifact_id: str = Field(min_length=1)


@runtime_checkable
class StatePredictor(Protocol):
    """Frozen STATE adapter supplied by the workflow composition root."""

    def __call__(
        self,
        *,
        basal_artifact: ArtifactRef,
        candidate_ids: tuple[str, ...],
        request: ToolRequest,
        context: ExecutionContext,
    ) -> StatePrediction: ...


@dataclass(frozen=True)
class StatePrediction:
    """Bounded STATE summary plus its content-addressed full cell response."""

    data: Mapping[str, Any]
    predicted_cells: ArtifactRef
    sandbox_receipt: Mapping[str, Any] | None = None
    sandbox_evidence_artifact: ArtifactRef | None = None


@runtime_checkable
class BenchmarkValidator(Protocol):
    """Validation-only evaluator, normally backed by an isolated sandbox."""

    def __call__(self, *, ranking: tuple[str, ...]) -> Mapping[str, Any]: ...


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


class BioScientificToolExecutor:
    """Allowlisted, artifact-backed implementation of the Bio tool surface."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        state_predictor: StatePredictor | Callable[..., StatePrediction],
        benchmark_validator: BenchmarkValidator | Callable[..., Mapping[str, Any]],
        state_revision: str,
        benchmark_revision: str,
        frozen_candidate_ids: Iterable[str],
        ranking_candidate_ids: Iterable[str] | None = None,
        state_basal_artifact: ArtifactRef | None = None,
        granted_artifacts: Iterable[ArtifactRef] = (),
        allowed_tool_ids: Iterable[str] | None = None,
        analysis_sandbox_suite: BioAnalysisSandboxSuite | None = None,
        chemistry_sandbox_suite: BioChemistrySandboxSuite | None = None,
        response_matrix_sandbox: BioToolSandbox | None = None,
        database_retriever: DatabaseRetriever | None = None,
        knowledge_graph: KnowledgeGraphQuery | None = None,
        retrieval_sandbox: BioRetrievalSandbox | None = None,
        research_journal: ResearchJournal | None = None,
        research_binding: RoundBinding | None = None,
    ) -> None:
        if not callable(state_predictor) or not callable(benchmark_validator):
            raise TypeError("state_predictor and benchmark_validator must be callable")
        if not state_revision.strip() or not benchmark_revision.strip():
            raise ValueError("tool revisions must be non-empty")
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
                raise ValueError(
                    "research tools require a journal, round binding and state_predict"
                )
        if ("bio_database_retrieve" in allowed) != (database_retriever is not None):
            raise ValueError(
                "bio_database_retrieve requires exactly one task-bound database retriever"
            )
        if ("bio_kg_query" in allowed) != (knowledge_graph is not None):
            raise ValueError("bio_kg_query requires exactly one task-bound KG backend")
        enabled_analysis = allowed.intersection(ANALYSIS_TOOL_IDS)
        if enabled_analysis and analysis_sandbox_suite is None:
            raise ValueError(f"{sorted(enabled_analysis)!r} require an analysis sandbox suite")
        if analysis_sandbox_suite is not None and not enabled_analysis:
            raise ValueError(
                "an analysis sandbox suite was supplied but no analysis tool is allowed"
            )
        enabled_chemistry = allowed.intersection(CHEMISTRY_TOOL_IDS)
        if enabled_chemistry and chemistry_sandbox_suite is None:
            raise ValueError(f"{sorted(enabled_chemistry)!r} require a chemistry sandbox suite")
        if chemistry_sandbox_suite is not None and not enabled_chemistry:
            raise ValueError(
                "a chemistry sandbox suite was supplied but no chemistry tool is allowed"
            )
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

        self._store = artifact_store
        self._research_journal = research_journal
        self._research_binding = research_binding
        self._database_retriever = database_retriever
        self._knowledge_graph = knowledge_graph
        self._state_predictor = state_predictor
        self._state_basal_artifact = state_basal_artifact
        self._benchmark_validator = benchmark_validator
        self._state_revision = state_revision
        self._benchmark_revision = benchmark_revision
        self._analysis_sandboxes = analysis_sandbox_suite
        self._chemistry_sandboxes = chemistry_sandbox_suite
        self._response_matrix_sandbox = response_matrix_sandbox
        self._retrieval_sandbox = retrieval_sandbox
        self._allowed = allowed
        self._frozen_candidates = frozenset(candidates)
        self._ranking_candidates = frozenset(ranking_candidates)
        self._refs: dict[str, ArtifactRef] = {}
        for ref in granted_artifacts:
            self.grant_artifact(ref)
        if state_basal_artifact is not None:
            self.grant_artifact(state_basal_artifact)

    @property
    def allowed_tool_ids(self) -> frozenset[str]:
        return self._allowed

    def close(self) -> None:
        """Release the KG snapshot owned by this executor/bridge."""
        if self._knowledge_graph is not None:
            self._knowledge_graph.close()

    @property
    def catalog(self) -> ToolCatalog:
        specs = []
        for spec in BIO_TOOL_SPECS:
            if spec.tool_id not in self._allowed:
                continue
            if (
                spec.tool_id == "bio_kg_query"
                and self._knowledge_graph.input_model is not KnowledgeGraphQueryInput
            ):
                spec = replace(
                    spec,
                    parameters=_schema(self._knowledge_graph.input_model),
                    description=spec.description
                    + " Supply question to retrieve cited paths relevant to it.",
                )
            specs.append(spec)
        return ToolCatalog(specs)

    def grant_artifact(self, ref: ArtifactRef) -> None:
        """Grant one content-addressed artifact to this executor instance."""

        if not isinstance(ref, ArtifactRef):
            raise TypeError("granted artifact must be an ArtifactRef")
        existing = self._refs.get(ref.id)
        if existing is not None and existing != ref:
            raise ValueError(f"conflicting artifact grant for {ref.id}")
        self._refs[ref.id] = ref

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if request.tool_id not in self._allowed:
            return self._error(request, "tool_not_allowed", exit_code=2)
        if self._research_journal is not None:
            try:
                self._research_journal.count_attempt(self._research_binding)
            except ValueError:
                return self._error(request, "research_round_or_budget_invalid", exit_code=2)
        model = (
            _INPUT_MODELS.get(request.tool_id)
            if request.tool_id != "bio_kg_query"
            else self._knowledge_graph.input_model
        )
        if model is None:
            return self._error(request, "unknown_tool", exit_code=2)
        try:
            arguments = model.model_validate(request.arguments)
        except ValidationError:
            return self._error(request, "invalid_arguments", exit_code=2)

        try:
            if request.tool_id == "bio_kg_query":
                if not set(arguments.candidate_ids).issubset(self._frozen_candidates):
                    raise ValueError("KG candidates must belong to the frozen task")
                data = self._knowledge_graph.query(arguments)
                return self._store_result(
                    request,
                    context,
                    kind="knowledge_graph",
                    revision="bio-kg-query-v2",
                    input_ids=(),
                    data=data,
                )
            if request.tool_id in RESEARCH_TOOL_IDS:
                _ensure_no_host_paths(arguments.model_dump(mode="json"))
                if request.tool_id == "record_experiment_plan":
                    data = self._research_journal.plan(
                        self._research_binding,
                        arguments,
                        candidates=self._frozen_candidates,
                    )
                else:
                    data = self._research_journal.interpret(self._research_binding, arguments)
                return self._store_result(
                    request,
                    context,
                    kind="research_record",
                    revision="hypothesis_loop_v1",
                    input_ids=(),
                    data=data,
                )
            if request.tool_id == "bio_database_retrieve":
                parsed = DatabaseRetrieveInput.model_validate(arguments)
                if not set(parsed.candidate_ids).issubset(self._frozen_candidates):
                    raise ValueError("retrieval candidates must belong to the frozen task")
                data = self._database_retriever.retrieve(parsed)
                return self._store_result(
                    request,
                    context,
                    kind="database_retrieval",
                    revision="public-databases-v1",
                    input_ids=(),
                    data=data,
                )
            if request.tool_id == "state_predict":
                return self._state_predict(request, context, arguments)
            if request.tool_id == "response_analyze":
                return self._response_analyze(request, context, arguments)
            if request.tool_id == "effect_to_hit_rank":
                return self._effect_to_hit_rank(request, context, arguments)
            if request.tool_id == "artifact_get":
                return self._artifact_get(request, arguments)
            if request.tool_id == "feature_lookup":
                return self._feature_lookup(request, context, arguments)
            if request.tool_id == "anndata_qc":
                return self._anndata_qc(request, context, arguments)
            if request.tool_id == "differential_expression":
                return self._differential_expression_run(request, context, arguments)
            if request.tool_id == "pathway_enrich":
                return self._pathway_enrich(request, context, arguments)
            if request.tool_id == "compound_profile":
                return self._compound_profile(request, context, arguments)
            if request.tool_id == "compound_similarity":
                return self._compound_similarity(request, context, arguments)
            if request.tool_id == RETRIEVAL_TOOL_ID:
                return self._bio_retrieve(request, context, arguments)
            if request.tool_id == "response_matrix_inspect":
                return self._response_matrix_inspect(request, context, arguments)
            return self._benchmark_validate(request, context, arguments)
        except RetrievalUnavailable as error:
            return self._error(
                request,
                "backend_failure",
                exit_code=1,
                details={"reason": str(error), **(error.details or {})},
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return self._error(request, "invalid_tool_input", exit_code=2)
        except Exception:  # injected scientific backends fail as typed responses
            return self._error(request, "backend_failure", exit_code=1)

    def _lookup(self, artifact_id: str) -> tuple[ArtifactRef, Any]:
        ref = self._refs.get(artifact_id)
        if ref is None:
            raise ValueError("artifact is not granted")
        payload = json.loads(self._store.get(ref))
        require_json_value(payload)
        _ensure_no_host_paths(payload)
        return ref, payload

    def resolve_response_matrix(self, response_manifest_artifact_id: str) -> ArtifactRef:
        """Resolve and verify the raw predicted-cell matrix granted by a STATE manifest.

        Model-visible analysis tools accept the manifest ID and use this method; neither
        the model nor a tool request needs a host filesystem path.
        """

        _, payload = self._lookup(response_manifest_artifact_id)
        if not isinstance(payload, Mapping) or payload.get("kind") != "state_response":
            raise ValueError("artifact is not a STATE response manifest")
        data = payload.get("data")
        matrix_id = data.get("predicted_cells_artifact_id") if isinstance(data, Mapping) else None
        matrix_ref = self._granted_matrix(matrix_id)
        self._store.verify(matrix_ref)
        return matrix_ref

    def _granted_matrix(self, matrix_id: Any) -> ArtifactRef:
        if not isinstance(matrix_id, str) or not matrix_id:
            raise ValueError("STATE response manifest has no predicted-cell matrix")
        matrix_ref = self._refs.get(matrix_id)
        if matrix_ref is None:
            raise ValueError("predicted-cell matrix is not granted")
        if matrix_ref.type != PREDICTED_CELLS_ARTIFACT_TYPE:
            raise ValueError("predicted-cell matrix has the wrong media type")
        return matrix_ref

    def _analysis_matrix(self, manifest_artifact_id: str) -> tuple[ArtifactRef, tuple[str, ...]]:
        """Resolve a verified matrix and ordered manifest coverage without decoding H5AD."""

        ref, payload = self._lookup(manifest_artifact_id)
        if ref.type != STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE:
            raise ValueError("artifact has the wrong STATE response manifest media type")
        if not isinstance(payload, Mapping) or payload.get("kind") != "state_response":
            raise ValueError("artifact is not a STATE response manifest")
        data = payload.get("data")
        if not isinstance(data, Mapping):
            raise ValueError("STATE response manifest data must be an object")
        candidates = _manifest_candidates(data)
        if not set(candidates).issubset(self._frozen_candidates):
            raise ValueError("STATE response manifest names candidates outside the frozen set")

        matrix_ref = self._granted_matrix(data.get("predicted_cells_artifact_id"))
        self._store.verify(matrix_ref)
        return matrix_ref, candidates

    @staticmethod
    def _require_candidate_coverage(
        result: Mapping[str, Any], *, candidates: Sequence[str]
    ) -> None:
        reported = tuple(row["candidate_id"] for row in result["candidate_dispositions"])
        if reported != tuple(candidates):
            raise ValueError("analysis dispositions must preserve complete manifest order")

    def _analysis_result(
        self,
        *,
        request: ToolRequest,
        context: ExecutionContext,
        primary_artifact: ArtifactRef,
        candidates: tuple[str, ...],
        model_arguments: Mapping[str, Any],
        kind: str,
        revision_field: str,
    ) -> ToolResponse:
        suite = self._analysis_sandboxes
        if suite is None:  # guarded at construction
            raise RuntimeError("analysis sandbox suite is unavailable")
        response = suite.execute(
            tool_id=request.tool_id,
            request=request,
            context=context,
            primary_artifact=primary_artifact,
            candidate_ids=candidates,
            model_arguments=model_arguments,
        )
        if response.exit_code != 0:
            return response
        body = json.loads(response.stdout)
        result = body.get("result")
        if not isinstance(result, Mapping):
            raise ValueError("analysis sandbox response has no typed result")
        _ensure_no_host_paths(result, path=f"$.{request.tool_id}")
        if request.tool_id != "feature_lookup":
            self._require_candidate_coverage(result, candidates=candidates)
        revision = result.get(revision_field)
        if not isinstance(revision, str) or not revision:
            raise ValueError("analysis sandbox result has no method revision")
        receipt = BioSandboxReceipt.model_validate(body.get("sandbox_receipt"))
        evidence_id = body.get("evidence_artifact_id")
        evidence_ref = next((ref for ref in response.artifacts if ref.id == evidence_id), None)
        if evidence_ref is None:
            raise ValueError("analysis sandbox response omitted its evidence artifact")
        return self._store_result(
            request,
            context,
            kind=kind,
            revision=revision,
            input_ids=(primary_artifact.id,),
            data=result,
            additional_artifacts=(evidence_ref,),
            sandbox_receipt=receipt,
        )

    def _feature_lookup(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = FeatureLookupInput.model_validate(arguments)
        matrix_ref, candidates = self._analysis_matrix(parsed.response_manifest_artifact_id)
        return self._analysis_result(
            request=request,
            context=context,
            primary_artifact=matrix_ref,
            candidates=candidates,
            model_arguments={"feature_ids": parsed.feature_ids},
            kind="feature_lookup_evidence",
            revision_field="catalog_revision",
        )

    def _anndata_qc(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = AnndataQcInput.model_validate(arguments)
        matrix_ref, candidates = self._analysis_matrix(parsed.response_manifest_artifact_id)
        return self._analysis_result(
            request=request,
            context=context,
            primary_artifact=matrix_ref,
            candidates=candidates,
            model_arguments={},
            kind="anndata_qc_evidence",
            revision_field="profile_revision",
        )

    def _differential_expression_run(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = DifferentialExpressionInput.model_validate(arguments)
        matrix_ref, candidates = self._analysis_matrix(parsed.response_manifest_artifact_id)
        return self._analysis_result(
            request=request,
            context=context,
            primary_artifact=matrix_ref,
            candidates=candidates,
            model_arguments={"top_n": parsed.top_n},
            kind="differential_expression_evidence",
            revision_field="method_revision",
        )

    def _state_predict(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        journal = self._research_journal
        if journal is None:
            return self._state_prediction(request, context, arguments)
        journal.claim(self._research_binding, request.call_id, arguments.candidate_ids)
        try:
            response = self._state_prediction(request, context, arguments)
            body = json.loads(response.stdout)
            result = body["result"]
            journal.observe(
                self._research_binding,
                request.call_id,
                artifact_id=result["response_manifest_artifact_id"],
                effects=result["effects"],
                evidence_refs=tuple(ref.id for ref in response.artifacts),
                artifacts=response.artifacts,
            )
            return response
        except Exception:
            journal.incomplete(self._research_binding, "execution_failed")
            raise

    def _state_prediction(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = StatePredictInput.model_validate(arguments)
        if len(parsed.candidate_ids) != len(set(parsed.candidate_ids)):
            raise ValueError("candidate ids must be unique")
        if not set(parsed.candidate_ids).issubset(self._frozen_candidates):
            raise ValueError("candidate id is outside the frozen vocabulary")
        if self._state_basal_artifact is None:  # guarded at construction
            raise RuntimeError("state basal artifact is unavailable")
        basal_ref = self._state_basal_artifact
        self._store.verify(basal_ref)
        prediction = self._state_predictor(
            basal_artifact=basal_ref,
            candidate_ids=tuple(parsed.candidate_ids),
            request=request,
            context=context,
        )
        if not isinstance(prediction, StatePrediction):
            raise TypeError("state predictor must return StatePrediction")
        matrix_ref = prediction.predicted_cells
        if matrix_ref.type != PREDICTED_CELLS_ARTIFACT_TYPE:
            raise ValueError("predicted-cell matrix has the wrong media type")
        self._store.verify(matrix_ref)
        result = dict(prediction.data)
        reserved = {
            "candidate_ids",
            "candidate_count",
            "predicted_cells_artifact_id",
            "predicted_cells_media_type",
            "response_manifest_artifact_id",
            "sandbox_receipt",
        }
        if reserved.intersection(result):
            raise ValueError("state predictor data contains executor-owned fields")
        result.update(
            candidate_ids=list(parsed.candidate_ids),
            candidate_count=len(parsed.candidate_ids),
            predicted_cells_artifact_id=matrix_ref.id,
            predicted_cells_media_type=PREDICTED_CELLS_ARTIFACT_TYPE,
        )
        receipt = None
        if prediction.sandbox_receipt is not None:
            receipt = BioSandboxReceipt.model_validate(prediction.sandbox_receipt)
            result["sandbox_receipt"] = receipt.model_dump(mode="json")
        require_json_value(result, path="$.state_result")
        _ensure_no_host_paths(result, path="$.state_result")
        return self._store_result(
            request,
            context,
            kind="state_response",
            revision=self._state_revision,
            input_ids=(basal_ref.id, matrix_ref.id),
            data=result,
            artifact_type=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            result_artifact_id_field="response_manifest_artifact_id",
            additional_artifacts=tuple(
                ref for ref in (matrix_ref, prediction.sandbox_evidence_artifact) if ref is not None
            ),
            sandbox_receipt=receipt,
        )

    def _chemistry_result(
        self,
        *,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolResponse:
        suite = self._chemistry_sandboxes
        if suite is None:  # guarded at construction
            raise RuntimeError("chemistry sandbox suite is unavailable")
        response = suite.execute(tool_id=request.tool_id, request=request, context=context)
        if response.exit_code != 0:
            return response
        body = json.loads(response.stdout)
        result = body.get("result")
        if not isinstance(result, Mapping):
            raise ValueError("chemistry sandbox response has no typed result")
        _ensure_no_host_paths(result, path=f"$.{request.tool_id}")
        revision = result.get("catalog_revision")
        if not isinstance(revision, str) or not revision:
            raise ValueError("chemistry sandbox result has no catalog revision")
        receipt = BioSandboxReceipt.model_validate(body.get("sandbox_receipt"))
        evidence_id = body.get("evidence_artifact_id")
        evidence_ref = next((ref for ref in response.artifacts if ref.id == evidence_id), None)
        if evidence_ref is None:
            raise ValueError("chemistry sandbox response omitted its evidence artifact")
        return self._store_result(
            request,
            context,
            kind=f"{request.tool_id}_evidence",
            revision=revision,
            input_ids=(suite.catalog_artifact.id,),
            data=result,
            additional_artifacts=(evidence_ref,),
            sandbox_receipt=receipt,
        )

    def _compound_profile(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = CompoundProfileInput.model_validate(arguments)
        if len(parsed.candidate_ids) != len(set(parsed.candidate_ids)):
            raise ValueError("candidate IDs must be unique")
        if not set(parsed.candidate_ids).issubset(self._frozen_candidates):
            raise ValueError("candidate ID is outside the frozen vocabulary")
        return self._chemistry_result(request=request, context=context)

    def _compound_similarity(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = CompoundSimilarityInput.model_validate(arguments)
        references = parsed.reference_candidate_ids
        if len(references) != len(set(references)):
            raise ValueError("reference candidate IDs must be unique")
        requested = {parsed.query_candidate_id, *references}
        if not requested.issubset(self._frozen_candidates):
            raise ValueError("candidate ID is outside the frozen vocabulary")
        return self._chemistry_result(request=request, context=context)

    def _response_matrix_inspect(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        """Read matrix dimensions inside the sandbox; never values, identifiers, or paths."""
        parsed = ResponseMatrixInspectInput.model_validate(arguments)
        matrix_ref = self.resolve_response_matrix(parsed.response_manifest_artifact_id)

        # candidate_count comes from the verified manifest, not from the matrix.
        _, payload = self._lookup(parsed.response_manifest_artifact_id)
        data = payload.get("data") if isinstance(payload, Mapping) else {}
        candidate_count = data.get("candidate_count")
        if not isinstance(candidate_count, int) or candidate_count <= 0:
            raise ValueError("STATE response manifest has no positive candidate_count")

        sandbox = self._response_matrix_sandbox
        if sandbox is None:
            raise RuntimeError("response_matrix_inspect sandbox is unavailable")
        sandbox_request = ToolRequest(
            call_id=request.call_id,
            tool_id="response_matrix_inspect",
            arguments={"candidate_count": candidate_count},
        )
        response = sandbox.execute(
            request=sandbox_request,
            context=context,
            input_artifacts={"matrix": matrix_ref},
        )
        if response.exit_code != 0:
            return response
        body = json.loads(response.stdout)
        result = body.get("result")
        if not isinstance(result, Mapping):
            raise ValueError("sandbox response has no typed result")
        stdout = dict(result)
        stdout.update(
            sandbox_receipt=body.get("sandbox_receipt"),
            evidence_artifact_id=body.get("evidence_artifact_id"),
            artifacts=body.get("artifacts", []),
        )
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(stdout, sort_keys=True, separators=(",", ":")),
            artifacts=response.artifacts,
        )

    def _response_analyze(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = ResponseAnalyzeInput.model_validate(arguments)
        response_ref, payload = self._lookup(parsed.response_artifact_id)
        if (
            response_ref.type != STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE
            or not isinstance(payload, Mapping)
            or payload.get("kind") != "state_response"
        ):
            return self._error(request, "expected_state_response_manifest", exit_code=2)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, Mapping):
            raise ValueError("response artifact data must be an object")
        effects = data.get("effects")
        if not isinstance(effects, Mapping) or not effects:
            raise ValueError("STATE response must contain candidate effects")
        normalized = {
            str(candidate): _finite_number(value, field=f"effects.{candidate}")
            for candidate, value in effects.items()
        }
        analysis = {
            "effects": normalized,
            "candidate_count": len(normalized),
            "max_abs_effect": max(abs(value) for value in normalized.values()),
        }
        for key in (
            "effect_semantics",
            "score_direction",
            "target_mapping_digest",
            "cumulative_evidence",
        ):
            if key in data:
                analysis[key] = data[key]
        return self._store_result(
            request,
            context,
            kind="response_analysis",
            revision="apollo-bio-response-analyze-v1",
            input_ids=(response_ref.id,),
            data=analysis,
        )

    def _effect_to_hit_rank(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = EffectToHitRankInput.model_validate(arguments)
        analysis_ref, payload = self._lookup(parsed.analysis_artifact_id)
        if (
            analysis_ref.type != _JSON_ARTIFACT_TYPE
            or not isinstance(payload, Mapping)
            or payload.get("kind") != "response_analysis"
        ):
            return self._error(request, "expected_response_analysis_artifact", exit_code=2)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, Mapping):
            raise ValueError("analysis artifact data must be an object")
        cumulative = data.get("cumulative_evidence")
        scope = parsed.score_scope
        if scope == "auto":
            scope = "cumulative" if cumulative is not None else "latest"
        if scope == "cumulative":
            if not isinstance(cumulative, Mapping) or not cumulative:
                raise ValueError("cumulative ranking requires accumulated evidence")
            if any(
                not isinstance(row, Mapping) or "effect_mean" not in row
                for row in cumulative.values()
            ):
                raise ValueError("cumulative evidence requires candidate effect_mean values")
            effects = {gene: row["effect_mean"] for gene, row in cumulative.items()}
        else:
            effects = data.get("effects")
        if not isinstance(effects, Mapping) or not effects:
            raise ValueError("analysis artifact has no effects")
        signed = data.get("score_direction") == "higher_is_better"
        scored = [
            (
                str(candidate),
                _finite_number(value, field=f"effects.{candidate}")
                if signed
                else abs(_finite_number(value, field=f"effects.{candidate}")),
            )
            for candidate, value in effects.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        ranking = [candidate for candidate, _ in scored]
        if set(ranking) != self._ranking_candidates:
            raise ValueError("ranking must cover the complete frozen candidate set")
        return self._store_result(
            request,
            context,
            kind="hit_ranking",
            revision="apollo-bio-effect-rank-v2",
            input_ids=(analysis_ref.id,),
            data={
                "ranking": ranking,
                "scores": {key: value for key, value in scored},
                "score_scope": scope,
                "score_direction": "higher_is_better" if signed else "absolute_magnitude",
                "target_mapping_digest": data.get("target_mapping_digest"),
            },
        )

    def _artifact_get(self, request: ToolRequest, arguments: BaseModel) -> ToolResponse:
        parsed = ArtifactGetInput.model_validate(arguments)
        ref, payload = self._lookup(parsed.artifact_id)
        stdout = json.dumps(
            {"artifact": _artifact_ref_payload(ref), "content": payload},
            sort_keys=True,
            separators=(",", ":"),
        )
        return ToolResponse(call_id=request.call_id, tool_id=request.tool_id, stdout=stdout)

    def _pathway_enrich(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = PathwayEnrichInput.model_validate(arguments)
        differential_ref, payload = self._lookup(parsed.differential_expression_artifact_id)
        data = payload.get("data") if isinstance(payload, Mapping) else None
        dispositions = data.get("candidate_dispositions") if isinstance(data, Mapping) else None
        if not isinstance(dispositions, Sequence) or isinstance(dispositions, (str, bytes)):
            raise ValueError("differential-expression artifact has no candidate dispositions")
        candidates = tuple(
            row.get("candidate_id") if isinstance(row, Mapping) else None for row in dispositions
        )
        if (
            not candidates
            or any(not isinstance(candidate_id, str) for candidate_id in candidates)
            or len(set(candidates)) != len(candidates)
            or not set(candidates).issubset(self._frozen_candidates)
        ):
            raise ValueError("differential-expression coverage is invalid")
        return self._analysis_result(
            request=request,
            context=context,
            primary_artifact=differential_ref,
            candidates=candidates,
            model_arguments={"top_n": parsed.top_n},
            kind="pathway_evidence",
            revision_field="gene_set_revision",
        )

    def _bio_retrieve(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = BioRetrieveInput.model_validate(arguments)
        if not set(parsed.candidate_ids).issubset(self._frozen_candidates):
            raise ValueError("candidate id is outside the frozen vocabulary")
        sandbox = self._retrieval_sandbox
        if sandbox is None:  # guarded at construction
            raise RuntimeError("retrieval sandbox is unavailable")

        response = sandbox.execute(
            request=request,
            context=context,
            model_arguments={
                "candidate_ids": list(parsed.candidate_ids),
                "evidence_kinds": list(parsed.evidence_kinds),
                "max_records_per_candidate": parsed.max_records_per_candidate,
            },
        )
        if response.exit_code != 0:
            return response
        body = json.loads(response.stdout)
        result = body.get("result")
        if not isinstance(result, Mapping):
            raise ValueError("retrieval sandbox response has no typed result")
        expected_binding = {
            "provider": sandbox.provider,
            "snapshot_revision": sandbox.snapshot_revision,
            "snapshot_digest": sandbox.snapshot_artifact.hash,
            "query_digest": sandbox.query_digest,
            "max_records_per_candidate": parsed.max_records_per_candidate,
        }
        if any(result.get(key) != value for key, value in expected_binding.items()):
            return self._error(request, "backend_failure", exit_code=1)
        _ensure_no_host_paths(result, path=f"$.{RETRIEVAL_TOOL_ID}")
        try:
            self._require_retrieval_coverage(
                result,
                candidate_ids=tuple(parsed.candidate_ids),
                evidence_kinds=tuple(parsed.evidence_kinds),
            )
        except ValueError:
            return self._error(request, "backend_failure", exit_code=1)
        receipt = BioSandboxReceipt.model_validate(body.get("sandbox_receipt"))
        evidence_id = body.get("evidence_artifact_id")
        evidence_ref = next((ref for ref in response.artifacts if ref.id == evidence_id), None)
        if evidence_ref is None:
            raise ValueError("retrieval sandbox response omitted its evidence artifact")
        return self._store_result(
            request,
            context,
            kind="retrieval_evidence",
            revision=result["ranking_revision"],
            input_ids=(sandbox.snapshot_artifact.id,),
            data=result,
            additional_artifacts=(evidence_ref,),
            sandbox_receipt=receipt,
        )

    @staticmethod
    def _require_retrieval_coverage(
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

    def _benchmark_validate(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = BenchmarkValidateInput.model_validate(arguments)
        ranking_ref, payload = self._lookup(parsed.ranking_artifact_id)
        data = payload.get("data") if isinstance(payload, Mapping) else None
        ranking = data.get("ranking") if isinstance(data, Mapping) else None
        if (
            not isinstance(ranking, Sequence)
            or isinstance(ranking, (str, bytes))
            or not ranking
            or any(not isinstance(item, str) or not item for item in ranking)
        ):
            raise ValueError("ranking artifact has no valid ranking")
        raw = self._benchmark_validator(ranking=tuple(ranking))
        if not isinstance(raw, Mapping) or raw.get("sandboxed") is not True:
            raise ValueError("validator must attest sandboxed execution")
        aggregate = {field: raw[field] for field in _VALIDATION_FIELDS}
        aggregate["recall_at_budget"] = _finite_number(
            aggregate["recall_at_budget"], field="recall_at_budget"
        )
        aggregate["recall_at_fdr"] = _finite_number(
            aggregate["recall_at_fdr"], field="recall_at_fdr"
        )
        if (
            not isinstance(aggregate["evaluation_receipt_digest"], str)
            or not aggregate["evaluation_receipt_digest"]
        ):
            raise ValueError("evaluation receipt digest must be non-empty")
        aggregate["sandboxed"] = True
        return self._store_result(
            request,
            context,
            kind="validation_aggregate",
            revision=self._benchmark_revision,
            input_ids=(ranking_ref.id,),
            data=aggregate,
        )

    def _store_result(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        *,
        kind: str,
        revision: str,
        input_ids: tuple[str, ...],
        data: Mapping[str, Any],
        artifact_type: str = _JSON_ARTIFACT_TYPE,
        result_artifact_id_field: str | None = None,
        additional_artifacts: tuple[ArtifactRef, ...] = (),
        sandbox_receipt: BioSandboxReceipt | None = None,
    ) -> ToolResponse:
        payload = {
            "schema_version": 1,
            "kind": kind,
            "revision": revision,
            "provenance": {
                "source": BIO_TOOL_SOURCE,
                "tool_id": request.tool_id,
                "call_id": request.call_id,
                "session_id": context.session_id,
                "branch_id": context.branch_id,
                "input_artifact_ids": list(input_ids),
            },
            "data": dict(data),
        }
        if sandbox_receipt is not None:
            payload["sandbox_receipt"] = sandbox_receipt.model_dump(mode="json")
        require_json_value(payload)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        provenance = ProvenanceRef(
            id=f"{request.tool_id}:{revision}", version=revision, hash=None, location=None
        )
        artifact = self._store.put(
            encoded,
            type_=artifact_type,
            created_by=f"{BIO_TOOL_SOURCE}:{request.tool_id}",
            provenance=provenance,
        )
        ref = self._store.ref(artifact)
        self.grant_artifact(ref)
        for additional_ref in additional_artifacts:
            self.grant_artifact(additional_ref)
        result = dict(data)
        if sandbox_receipt is not None:
            result["sandbox_receipt"] = sandbox_receipt.model_dump(mode="json")
        if result_artifact_id_field is not None:
            result[result_artifact_id_field] = ref.id
        stdout = json.dumps(
            {"artifact": _artifact_ref_payload(ref), "result": result},
            sort_keys=True,
            separators=(",", ":"),
        )
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
            artifacts=(ref, *additional_artifacts),
        )

    @staticmethod
    def _error(
        request: ToolRequest, code: str, *, exit_code: int, details: dict | None = None
    ) -> ToolResponse:
        error = {"code": code}
        if details:
            error["details"] = details
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stderr=json.dumps({"error": error}, separators=(",", ":")),
            exit_code=exit_code,
        )


__all__ = [
    "BIO_TOOL_IDS",
    "CORE_BIO_TOOL_IDS",
    "BIO_TOOL_SOURCE",
    "BIO_TOOL_SPECS",
    "AnndataQcInput",
    "ArtifactGetInput",
    "BenchmarkValidateInput",
    "BenchmarkValidator",
    "BioScientificToolExecutor",
    "CompoundProfileInput",
    "CompoundSimilarityInput",
    "DifferentialExpressionInput",
    "EffectToHitRankInput",
    "FeatureLookupInput",
    "PathwayEnrichInput",
    "PREDICTED_CELLS_ARTIFACT_TYPE",
    "ResponseAnalyzeInput",
    "ResponseMatrixInspectInput",
    "StatePredictInput",
    "StatePrediction",
    "StatePredictor",
    "STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE",
    "bio_tool_catalog",
]
