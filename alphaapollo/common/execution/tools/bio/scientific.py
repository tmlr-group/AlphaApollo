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
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from alphaapollo.common.artifacts.schemas import ArtifactRef, ProvenanceRef, require_json_value
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.tools import ToolCatalog, ToolSpec
from alphaapollo.common.execution.tools.bio.analysis import (
    AnndataQcInput,
    DifferentialExpressionAnalyzer,
    DifferentialExpressionInput,
    FeatureCatalog,
    FeatureLookupInput,
    PathwayEnricher,
    PathwayEnrichInput,
    QualityControl,
    ResponseMatrix,
    ToolUnavailableError,
)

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
_CATALOG_UNENFORCED_SCHEMA_KEYS = frozenset({"default", "minLength", "title"})


class StatePredictInput(BaseModel):
    """The predictor never receives a host path or hidden response artifact."""

    model_config = _STRICT

    basal_artifact_id: str = Field(min_length=1)
    candidate_ids: list[str] = Field(min_length=1)


class ResponseAnalyzeInput(BaseModel):
    model_config = _STRICT

    response_artifact_id: str = Field(min_length=1)


class ResponseMatrixInspectInput(BaseModel):
    model_config = _STRICT

    response_manifest_artifact_id: str = Field(min_length=1)


class EffectToHitRankInput(BaseModel):
    model_config = _STRICT

    analysis_artifact_id: str = Field(min_length=1)


class ArtifactGetInput(BaseModel):
    model_config = _STRICT

    artifact_id: str = Field(min_length=1)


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
        basal_payload: Any,
        candidate_ids: tuple[str, ...],
    ) -> StatePrediction: ...


@dataclass(frozen=True)
class StatePrediction:
    """Bounded STATE summary plus its content-addressed full cell response."""

    data: Mapping[str, Any]
    predicted_cells: ArtifactRef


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

    def project(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: project(item)
                for key, item in value.items()
                if key not in _CATALOG_UNENFORCED_SCHEMA_KEYS
            }
        if isinstance(value, list):
            return [project(item) for item in value]
        return value

    return project(model.model_json_schema())


_TOOL_DEFINITIONS = (
    (
        "state_predict",
        "Predict cellular responses and return manifest/matrix artifact IDs for follow-up tools.",
        StatePredictInput,
    ),
    (
        "response_analyze",
        "Summarize a STATE response artifact without reading benchmark labels.",
        ResponseAnalyzeInput,
    ),
    (
        "response_matrix_inspect",
        "Read shape/axes/dtype/storage of a STATE predicted-cell matrix (no values or paths).",
        ResponseMatrixInspectInput,
    ),
    (
        "effect_to_hit_rank",
        "Convert response-effect evidence into a complete candidate ranking.",
        EffectToHitRankInput,
    ),
    (
        "artifact_get",
        "Read one JSON artifact granted to the current Apollo-Bio run.",
        ArtifactGetInput,
    ),
    (
        "feature_lookup",
        "Check whether task-visible features exist in a response matrix before using them.",
        FeatureLookupInput,
    ),
    (
        "anndata_qc",
        "Summarize per-candidate cell quality from a visible STATE response manifest.",
        AnndataQcInput,
    ),
    (
        "differential_expression",
        "Rank genes per candidate against the task-bound basal reference.",
        DifferentialExpressionInput,
    ),
    (
        "pathway_enrich",
        "Enrich task-bound pathways from a visible differential-expression artifact.",
        PathwayEnrichInput,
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
    {"feature_lookup", "anndata_qc", "differential_expression", "pathway_enrich"}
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


@runtime_checkable
class ResponseMatrixSource(Protocol):
    """Turn granted predicted-cell bytes into the normalized matrix analysis consumes.

    `BIO-PR-11` owns this boundary. Until its sandboxed response-matrix operation lands,
    composition injects an adapter here; afterwards the same seam routes through
    `BioToolSandbox.execute` without changing any analysis algorithm.
    """

    def __call__(self, payload: bytes) -> ResponseMatrix: ...


@dataclass(frozen=True, slots=True)
class AnnDataResponseMatrix:
    """Read one task's STATE H5AD using the obs columns that task actually bound.

    Real STATE output names its perturbation and cell-type columns per dataset and keeps
    the control population in the same file, so none of that can be hard-coded. This
    adapter is the temporary host-side stand-in for the sandboxed normalization in
    `BIO-PR-11`; it holds no policy beyond the column binding it is given.
    """

    candidate_column: str = "candidate_id"
    cell_context_column: str = "cell_context_id"
    control_label: str | None = None

    def __post_init__(self) -> None:
        if not self.candidate_column.strip() or not self.cell_context_column.strip():
            raise ValueError("response-matrix obs column names must be non-empty")
        if self.control_label is not None and not self.control_label.strip():
            raise ValueError("control_label must be non-empty when bound")

    def __call__(self, payload: bytes) -> ResponseMatrix:
        import io

        try:
            import anndata
        except ImportError as exc:  # absent or half-installed `bio` extra
            raise ToolUnavailableError("reading H5AD needs the optional bio extra") from exc

        adata = anndata.read_h5ad(io.BytesIO(payload))
        candidates = self._column(adata, self.candidate_column)
        contexts = self._column(adata, self.cell_context_column)
        matrix = adata.X
        dense = matrix.toarray() if hasattr(matrix, "toarray") else matrix
        rows = tuple(tuple(float(value) for value in row) for row in dense)

        if self.control_label is not None:
            # The control population travels with the response; it is a reference, not a
            # candidate, so it must not reach a per-candidate analysis result.
            kept = [index for index, name in enumerate(candidates) if name != self.control_label]
            if not kept:
                raise ValueError("response matrix contains only control cells")
            candidates = tuple(candidates[index] for index in kept)
            contexts = tuple(contexts[index] for index in kept)
            rows = tuple(rows[index] for index in kept)

        return ResponseMatrix(
            gene_ids=tuple(str(name) for name in adata.var_names),
            candidate_ids=candidates,
            cell_context_ids=contexts,
            values=rows,
        )

    @staticmethod
    def _column(adata: Any, column: str) -> tuple[str, ...]:
        if column not in adata.obs:
            raise ValueError(f"response matrix is missing obs column {column!r}")
        return tuple(str(value) for value in adata.obs[column])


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
        granted_artifacts: Iterable[ArtifactRef] = (),
        allowed_tool_ids: Iterable[str] | None = None,
        pathway_enricher: PathwayEnricher | None = None,
        differential_expression_analyzer: DifferentialExpressionAnalyzer | None = None,
        response_matrix_source: ResponseMatrixSource
        | Callable[[bytes], ResponseMatrix]
        | None = None,
    ) -> None:
        if not callable(state_predictor) or not callable(benchmark_validator):
            raise TypeError("state_predictor and benchmark_validator must be callable")
        if not state_revision.strip() or not benchmark_revision.strip():
            raise ValueError("tool revisions must be non-empty")
        allowed = frozenset(CORE_BIO_TOOL_IDS if allowed_tool_ids is None else allowed_tool_ids)
        unknown = allowed.difference(BIO_TOOL_IDS)
        if unknown:
            raise ValueError(f"unknown Apollo-Bio tool ids: {sorted(unknown)!r}")
        if "pathway_enrich" in allowed and pathway_enricher is None:
            raise ValueError("pathway_enrich requires a task-bound PathwayEnricher")
        if pathway_enricher is not None and "pathway_enrich" not in allowed:
            raise ValueError("pathway_enricher was supplied but pathway_enrich is not allowed")
        if "differential_expression" in allowed and differential_expression_analyzer is None:
            raise ValueError(
                "differential_expression requires a task-bound DifferentialExpressionAnalyzer"
            )
        if (
            differential_expression_analyzer is not None
            and "differential_expression" not in allowed
        ):
            raise ValueError(
                "a differential-expression analyzer was supplied but the tool is not allowed"
            )
        matrix_readers = allowed.intersection(
            {"feature_lookup", "anndata_qc", "differential_expression"}
        )
        if matrix_readers and response_matrix_source is None:
            raise ValueError(
                f"{sorted(matrix_readers)!r} require a task-bound response_matrix_source"
            )
        if response_matrix_source is not None and not matrix_readers:
            raise ValueError("a response-matrix source was supplied but no tool reads a matrix")
        candidates = tuple(frozen_candidate_ids)
        if (
            not candidates
            or len(candidates) != len(set(candidates))
            or any(not isinstance(item, str) or not item.strip() for item in candidates)
        ):
            raise ValueError("frozen_candidate_ids must be unique non-empty strings")

        self._store = artifact_store
        self._state_predictor = state_predictor
        self._benchmark_validator = benchmark_validator
        self._state_revision = state_revision
        self._benchmark_revision = benchmark_revision
        self._pathway_enricher = pathway_enricher
        self._differential_expression = differential_expression_analyzer
        self._response_matrix_source = response_matrix_source
        self._quality_control = QualityControl()
        self._feature_catalog = FeatureCatalog()
        self._allowed = allowed
        self._frozen_candidates = frozenset(candidates)
        self._refs: dict[str, ArtifactRef] = {}
        for ref in granted_artifacts:
            self.grant_artifact(ref)

    @property
    def allowed_tool_ids(self) -> frozenset[str]:
        return self._allowed

    @property
    def catalog(self) -> ToolCatalog:
        return ToolCatalog(spec for spec in BIO_TOOL_SPECS if spec.tool_id in self._allowed)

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
        model = _INPUT_MODELS.get(request.tool_id)
        if model is None:
            return self._error(request, "unknown_tool", exit_code=2)
        try:
            arguments = model.model_validate(request.arguments)
        except ValidationError:
            return self._error(request, "invalid_arguments", exit_code=2)

        try:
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
            if request.tool_id == "response_matrix_inspect":
                return self._response_matrix_inspect(request, arguments)
            return self._benchmark_validate(request, context, arguments)
        except ToolUnavailableError:
            return self._error(request, "tool_unavailable", exit_code=1)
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

    def _response_matrix(
        self, manifest_artifact_id: str
    ) -> tuple[ArtifactRef, ResponseMatrix, tuple[str, ...]]:
        """Stage the verified matrix an analysis tool may read.

        Stricter than the `resolve_response_matrix` entry `response_matrix_inspect` shares:
        an analysis result claims per-candidate coverage, so the manifest must state which
        candidates it covers before any of them is interpreted.

        `BIO-PR-11` blocker: normalization runs through the injected source and analysis
        runs in process. Once the canonical sandbox binding and its receipt land, this seam
        routes through it and the receipt joins the stored evidence.
        """

        if self._response_matrix_source is None:  # guarded at construction
            raise RuntimeError("response-matrix source is unavailable")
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
        # `ArtifactStore.get` rehashes on read, so this decode is already digest-checked.
        matrix = self._response_matrix_source(self._store.get(matrix_ref))
        if not isinstance(matrix, ResponseMatrix):
            raise TypeError("response-matrix source must return a ResponseMatrix")
        if set(matrix.candidate_ids) != set(candidates):
            raise ValueError("response matrix candidates differ from the STATE response manifest")
        return matrix_ref, matrix, candidates

    @staticmethod
    def _require_candidate_coverage(
        result: Mapping[str, Any], *, candidates: Sequence[str]
    ) -> None:
        reported = [row["candidate_id"] for row in result["candidate_dispositions"]]
        if len(reported) != len(set(reported)) or set(reported) != set(candidates):
            raise ValueError("analysis must disposition every manifest candidate exactly once")

    def _feature_lookup(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = FeatureLookupInput.model_validate(arguments)
        matrix_ref, matrix, _ = self._response_matrix(parsed.response_manifest_artifact_id)
        result = self._feature_catalog.lookup(matrix, parsed.feature_ids)
        _ensure_no_host_paths(result, path="$.feature_lookup")
        return self._store_result(
            request,
            context,
            kind="feature_lookup_evidence",
            revision=self._feature_catalog.revision,
            input_ids=(matrix_ref.id,),
            data=result,
        )

    def _anndata_qc(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = AnndataQcInput.model_validate(arguments)
        matrix_ref, matrix, candidates = self._response_matrix(parsed.response_manifest_artifact_id)
        result = self._quality_control.summarize(matrix)
        self._require_candidate_coverage(result, candidates=candidates)
        # Gene and context IDs come from the H5AD, which is no more trusted than a backend.
        _ensure_no_host_paths(result, path="$.anndata_qc")
        return self._store_result(
            request,
            context,
            kind="anndata_qc_evidence",
            revision=self._quality_control.revision,
            input_ids=(matrix_ref.id,),
            data=result,
        )

    def _differential_expression_run(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = DifferentialExpressionInput.model_validate(arguments)
        if self._differential_expression is None:  # guarded at construction
            raise RuntimeError("differential-expression analyzer is unavailable")
        matrix_ref, matrix, candidates = self._response_matrix(parsed.response_manifest_artifact_id)
        result = self._differential_expression.analyze(matrix, top_n=parsed.top_n)
        self._require_candidate_coverage(result, candidates=candidates)
        _ensure_no_host_paths(result, path="$.differential_expression")
        return self._store_result(
            request,
            context,
            kind="differential_expression_evidence",
            revision=self._differential_expression.revision,
            input_ids=(matrix_ref.id,),
            data=result,
        )

    def _state_predict(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = StatePredictInput.model_validate(arguments)
        if len(parsed.candidate_ids) != len(set(parsed.candidate_ids)):
            raise ValueError("candidate ids must be unique")
        if not set(parsed.candidate_ids).issubset(self._frozen_candidates):
            raise ValueError("candidate id is outside the frozen vocabulary")
        basal_ref, basal_payload = self._lookup(parsed.basal_artifact_id)
        prediction = self._state_predictor(
            basal_artifact=basal_ref,
            basal_payload=basal_payload,
            candidate_ids=tuple(parsed.candidate_ids),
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
        }
        if reserved.intersection(result):
            raise ValueError("state predictor data contains executor-owned fields")
        result.update(
            candidate_ids=list(parsed.candidate_ids),
            candidate_count=len(parsed.candidate_ids),
            predicted_cells_artifact_id=matrix_ref.id,
            predicted_cells_media_type=PREDICTED_CELLS_ARTIFACT_TYPE,
        )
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
            additional_artifacts=(matrix_ref,),
        )

    def _response_matrix_inspect(self, request: ToolRequest, arguments: BaseModel) -> ToolResponse:
        """Return matrix dimensions only; never values, identifiers, obs/var, or paths."""
        import io

        import anndata as ad

        parsed = ResponseMatrixInspectInput.model_validate(arguments)
        matrix_ref = self.resolve_response_matrix(parsed.response_manifest_artifact_id)

        # Read the matrix bytes and extract only structural metadata.
        raw = self._store.get(matrix_ref)
        adata = ad.read_h5ad(io.BytesIO(raw), backed=False)
        # h5ad is always 2-dimensional (obs x var); guard against an unexpected
        # shape rather than reading a non-existent .ndim attribute.
        if len(adata.shape) != 2:
            raise ValueError("predicted-cell matrix must be 2-dimensional")
        rows, cols = int(adata.shape[0]), int(adata.shape[1])
        if rows <= 0 or cols <= 0:
            raise ValueError("predicted-cell matrix has a non-positive dimension")

        import scipy.sparse as sp

        if sp.isspmatrix_csr(adata.X):
            storage = "csr"
        elif sp.isspmatrix_csc(adata.X):
            storage = "csc"
        else:
            storage = "dense"

        # candidate_count comes from the verified manifest, not from the matrix.
        _, payload = self._lookup(parsed.response_manifest_artifact_id)
        data = payload.get("data") if isinstance(payload, Mapping) else {}
        candidate_count = data.get("candidate_count")
        if not isinstance(candidate_count, int) or candidate_count <= 0:
            raise ValueError("STATE response manifest has no positive candidate_count")

        result = {
            "ndim": 2,
            "shape": [rows, cols],
            "axes": [
                {"name": "cell", "size": rows},
                {"name": "gene", "size": cols},
            ],
            "dtype": str(adata.X.dtype),
            "storage": storage,
            "candidate_count": int(candidate_count),
        }
        stdout = json.dumps(result, sort_keys=True, separators=(",", ":"))
        return ToolResponse(call_id=request.call_id, tool_id=request.tool_id, stdout=stdout)

    def _response_analyze(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = ResponseAnalyzeInput.model_validate(arguments)
        response_ref, payload = self._lookup(parsed.response_artifact_id)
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
        data = payload.get("data") if isinstance(payload, dict) else None
        effects = data.get("effects") if isinstance(data, Mapping) else None
        if not isinstance(effects, Mapping) or not effects:
            raise ValueError("analysis artifact has no effects")
        scored = [
            (str(candidate), abs(_finite_number(value, field=f"effects.{candidate}")))
            for candidate, value in effects.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        ranking = [candidate for candidate, _ in scored]
        if set(ranking) != self._frozen_candidates:
            raise ValueError("ranking must cover the complete frozen candidate set")
        return self._store_result(
            request,
            context,
            kind="hit_ranking",
            revision="apollo-bio-effect-rank-v1",
            input_ids=(analysis_ref.id,),
            data={"ranking": ranking, "scores": {key: value for key, value in scored}},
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
        if self._pathway_enricher is None:  # guarded at construction; keeps dispatch fail-loud
            raise RuntimeError("pathway enricher is unavailable")
        result = self._pathway_enricher.enrich(payload, top_n=parsed.top_n)
        candidate_ids = {
            row.get("candidate_id")
            for row in result.get("candidate_dispositions", ())
            if isinstance(row, Mapping)
        }
        if not candidate_ids or not candidate_ids.issubset(self._frozen_candidates):
            raise ValueError("pathway enrichment contains candidates outside the frozen vocabulary")
        _ensure_no_host_paths(result, path="$.pathway_enrich")
        return self._store_result(
            request,
            context,
            kind="pathway_evidence",
            revision=self._pathway_enricher.revision,
            input_ids=(differential_ref.id,),
            data=result,
        )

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
    def _error(request: ToolRequest, code: str, *, exit_code: int) -> ToolResponse:
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stderr=json.dumps({"error": {"code": code}}, separators=(",", ":")),
            exit_code=exit_code,
        )


__all__ = [
    "BIO_TOOL_IDS",
    "CORE_BIO_TOOL_IDS",
    "BIO_TOOL_SOURCE",
    "BIO_TOOL_SPECS",
    "AnnDataResponseMatrix",
    "ArtifactGetInput",
    "BenchmarkValidateInput",
    "BenchmarkValidator",
    "BioScientificToolExecutor",
    "EffectToHitRankInput",
    "PREDICTED_CELLS_ARTIFACT_TYPE",
    "ResponseAnalyzeInput",
    "ResponseMatrixInspectInput",
    "ResponseMatrixSource",
    "StatePredictInput",
    "StatePrediction",
    "StatePredictor",
    "STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE",
    "bio_tool_catalog",
]
