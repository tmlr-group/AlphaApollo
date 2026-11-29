"""Allowlisted, artifact-backed executor for Apollo-Bio scientific tools."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

from alphacore.artifacts.schemas import ArtifactRef, ProvenanceRef, require_json_value
from pydantic import BaseModel, ValidationError

from alphaapollo.domains.bio.tools._scientific.catalog import (
    _INPUT_MODELS,
    BIO_TOOL_SPECS,
    _schema,
)
from alphaapollo.domains.bio.tools._scientific.contracts import (
    _JSON_ARTIFACT_TYPE,
    BIO_TOOL_SOURCE,
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    ArtifactGetInput,
    BenchmarkValidator,
    StateBudgetExhausted,
    StatePrediction,
    StatePredictor,
)
from alphaapollo.domains.bio.tools._scientific.database_projection import (
    project_artifact_get_stdout,
    project_database_retrieve_stdout,
)
from alphaapollo.domains.bio.tools._scientific.sandbox_handlers import (
    execute_analysis_result,
    execute_bio_retrieve,
    execute_compound_profile,
    execute_compound_similarity,
    execute_pathway_enrich,
    execute_response_matrix_inspect,
)
from alphaapollo.domains.bio.tools._scientific.state_handlers import (
    execute_benchmark_validate,
    execute_effect_to_hit_rank,
    execute_response_analyze,
    execute_state_predict,
)
from alphaapollo.domains.bio.tools._scientific.validation import (
    _artifact_ref_payload,
    _ensure_no_host_paths,
    _manifest_candidates,
    validate_allowed_bindings,
    validate_candidate_sets,
)
from alphaapollo.domains.bio.tools.analysis import (
    AnndataQcInput,
    DifferentialExpressionInput,
    FeatureLookupInput,
)
from alphaapollo.domains.bio.tools.analysis_sandbox import BioAnalysisSandboxSuite
from alphaapollo.domains.bio.tools.chemistry_sandbox import BioChemistrySandboxSuite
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
    ResearchJournal,
    RoundBinding,
)
from alphaapollo.domains.bio.tools.retrieval_http import RetrievalUnavailable
from alphaapollo.domains.bio.tools.retrieval_sandbox import (
    RETRIEVAL_TOOL_ID,
    BioRetrievalSandbox,
)
from alphaapollo.domains.bio.tools.sandbox import BioToolSandbox
from alphaapollo.domains.bio.tools.sandbox_diagnostics import BioSandboxFailure
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.tool_execution.tools import ToolCatalog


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
        allowed = validate_allowed_bindings(
            allowed_tool_ids=allowed_tool_ids,
            state_basal_artifact=state_basal_artifact,
            analysis_sandbox_suite=analysis_sandbox_suite,
            chemistry_sandbox_suite=chemistry_sandbox_suite,
            response_matrix_sandbox=response_matrix_sandbox,
            database_retriever=database_retriever,
            knowledge_graph=knowledge_graph,
            retrieval_sandbox=retrieval_sandbox,
            research_journal=research_journal,
            research_binding=research_binding,
        )
        frozen_candidates, ranking_candidates = validate_candidate_sets(
            frozen_candidate_ids=frozen_candidate_ids,
            ranking_candidate_ids=ranking_candidate_ids,
            knowledge_graph=knowledge_graph,
        )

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
        self._frozen_candidates = frozen_candidates
        self._ranking_candidates = ranking_candidates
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
            return self._dispatch_tool(request, context, arguments)
        except RetrievalUnavailable as error:
            return self._error(
                request,
                "backend_failure",
                exit_code=1,
                details={"reason": str(error), **(error.details or {})},
            )
        except StateBudgetExhausted as error:
            return self._error(
                request,
                "state_budget_exhausted",
                exit_code=2,
                details={"reason": str(error)},
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return self._error(request, "invalid_tool_input", exit_code=2)
        except BioSandboxFailure as error:  # diagnostic already bounded and redacted
            return self._error(request, "backend_failure", exit_code=1, details=error.details)
        except Exception:  # injected scientific backends fail as typed responses
            return self._error(request, "backend_failure", exit_code=1)

    def _dispatch_tool(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        if request.tool_id == "bio_kg_query":
            if not set(arguments.candidate_ids).issubset(self._frozen_candidates):
                raise ValueError("KG candidates must belong to the frozen task")
            return self._store_result(
                request,
                context,
                kind="knowledge_graph",
                revision="bio-kg-query-v2",
                input_ids=(),
                data=self._knowledge_graph.query(arguments),
            )
        if request.tool_id in RESEARCH_TOOL_IDS:
            _ensure_no_host_paths(arguments.model_dump(mode="json"))
            data = (
                self._research_journal.plan(
                    self._research_binding, arguments, candidates=self._frozen_candidates
                )
                if request.tool_id == "record_experiment_plan"
                else self._research_journal.interpret(self._research_binding, arguments)
            )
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
            return self._store_result(
                request,
                context,
                kind="database_retrieval",
                revision="public-databases-v1",
                input_ids=(),
                data=self._database_retriever.retrieve(parsed),
            )
        if request.tool_id == "artifact_get":
            return self._artifact_get(request, arguments)
        if request.tool_id == "feature_lookup":
            return self._feature_lookup(request, context, arguments)
        if request.tool_id == "anndata_qc":
            return self._anndata_qc(request, context, arguments)
        if request.tool_id == "differential_expression":
            return self._differential_expression_run(request, context, arguments)
        handlers = {
            "state_predict": execute_state_predict,
            "response_analyze": execute_response_analyze,
            "effect_to_hit_rank": execute_effect_to_hit_rank,
            "pathway_enrich": execute_pathway_enrich,
            "compound_profile": execute_compound_profile,
            "compound_similarity": execute_compound_similarity,
            RETRIEVAL_TOOL_ID: execute_bio_retrieve,
            "response_matrix_inspect": execute_response_matrix_inspect,
        }
        handler = handlers.get(request.tool_id)
        if handler is not None:
            return handler(self, request, context, arguments)
        return execute_benchmark_validate(self, request, context, arguments)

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

    def _feature_lookup(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = FeatureLookupInput.model_validate(arguments)
        matrix_ref, candidates = self._analysis_matrix(parsed.response_manifest_artifact_id)
        return execute_analysis_result(
            self,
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
        return execute_analysis_result(
            self,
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
        return execute_analysis_result(
            self,
            request=request,
            context=context,
            primary_artifact=matrix_ref,
            candidates=candidates,
            model_arguments={"top_n": parsed.top_n},
            kind="differential_expression_evidence",
            revision_field="method_revision",
        )

    def _artifact_get(self, request: ToolRequest, arguments: BaseModel) -> ToolResponse:
        parsed = ArtifactGetInput.model_validate(arguments)
        ref, payload = self._lookup(parsed.artifact_id)
        stdout = project_artifact_get_stdout(_artifact_ref_payload(ref), payload)
        return ToolResponse(call_id=request.call_id, tool_id=request.tool_id, stdout=stdout)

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
        if kind == "database_retrieval":
            stdout = project_database_retrieve_stdout(_artifact_ref_payload(ref), result)
        else:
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
