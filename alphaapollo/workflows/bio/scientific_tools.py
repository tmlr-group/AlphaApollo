"""Constrained scientific tools for the Apollo-Bio evolution loop.

This module deliberately contains composition and policy, not a benchmark
implementation.  STATE and validation are injected capabilities; in particular
there is no test evaluator in the model-visible catalog.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from alphaapollo.common.artifacts.schemas import ArtifactRef, ProvenanceRef, require_json_value
from alphaapollo.common.environment import DefaultEnvironment, ExecutorToolBridge
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.tools import ToolCatalog, ToolSpec

BIO_TOOL_SOURCE = "apollo-bio"
BIO_TOOL_IDS = (
    "state_predict",
    "response_analyze",
    "effect_to_hit_rank",
    "artifact_get",
    "benchmark_validate",
)

_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True)
_JSON_ARTIFACT_TYPE = "application/vnd.alphaapollo.bio+json"
_VALIDATION_FIELDS = (
    "recall_at_budget",
    "recall_at_fdr",
    "evaluation_receipt_digest",
)
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


class StatePredictInput(BaseModel):
    """The predictor never receives a host path or hidden response artifact."""

    model_config = _STRICT

    basal_artifact_id: str = Field(min_length=1)
    candidate_ids: list[str] = Field(min_length=1)


class ResponseAnalyzeInput(BaseModel):
    model_config = _STRICT

    response_artifact_id: str = Field(min_length=1)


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
    ) -> Mapping[str, Any]: ...


@runtime_checkable
class BenchmarkValidator(Protocol):
    """Validation-only evaluator, normally backed by an isolated sandbox."""

    def __call__(self, *, ranking: tuple[str, ...]) -> Mapping[str, Any]: ...


_INPUT_MODELS: dict[str, type[BaseModel]] = {
    "state_predict": StatePredictInput,
    "response_analyze": ResponseAnalyzeInput,
    "effect_to_hit_rank": EffectToHitRankInput,
    "artifact_get": ArtifactGetInput,
    "benchmark_validate": BenchmarkValidateInput,
}


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    # Titles are noise in model tool descriptions and make snapshots brittle.
    schema.pop("title", None)
    return schema


BIO_TOOL_SPECS = (
    ToolSpec(
        tool_id="state_predict",
        description="Predict public cellular responses for frozen candidate IDs using STATE.",
        parameters=_schema(StatePredictInput),
        source=BIO_TOOL_SOURCE,
    ),
    ToolSpec(
        tool_id="response_analyze",
        description="Summarize a STATE response artifact without reading benchmark labels.",
        parameters=_schema(ResponseAnalyzeInput),
        source=BIO_TOOL_SOURCE,
    ),
    ToolSpec(
        tool_id="effect_to_hit_rank",
        description="Convert response-effect evidence into a complete candidate ranking.",
        parameters=_schema(EffectToHitRankInput),
        source=BIO_TOOL_SOURCE,
    ),
    ToolSpec(
        tool_id="artifact_get",
        description="Read one JSON artifact granted to the current Apollo-Bio run.",
        parameters=_schema(ArtifactGetInput),
        source=BIO_TOOL_SOURCE,
    ),
    ToolSpec(
        tool_id="benchmark_validate",
        description="Validate a ranking in a sandbox and return aggregate metrics only.",
        parameters=_schema(BenchmarkValidateInput),
        source=BIO_TOOL_SOURCE,
    ),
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
        state_predictor: StatePredictor | Callable[..., Mapping[str, Any]],
        benchmark_validator: BenchmarkValidator | Callable[..., Mapping[str, Any]],
        state_revision: str,
        benchmark_revision: str,
        frozen_candidate_ids: Iterable[str],
        granted_artifacts: Iterable[ArtifactRef] = (),
        allowed_tool_ids: Iterable[str] = BIO_TOOL_IDS,
    ) -> None:
        if not callable(state_predictor) or not callable(benchmark_validator):
            raise TypeError("state_predictor and benchmark_validator must be callable")
        if not state_revision.strip() or not benchmark_revision.strip():
            raise ValueError("tool revisions must be non-empty")
        allowed = frozenset(allowed_tool_ids)
        unknown = allowed.difference(BIO_TOOL_IDS)
        if unknown:
            raise ValueError(f"unknown Apollo-Bio tool ids: {sorted(unknown)!r}")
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
            return self._benchmark_validate(request, context, arguments)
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

    def _state_predict(
        self, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
    ) -> ToolResponse:
        parsed = StatePredictInput.model_validate(arguments)
        if len(parsed.candidate_ids) != len(set(parsed.candidate_ids)):
            raise ValueError("candidate ids must be unique")
        if not set(parsed.candidate_ids).issubset(self._frozen_candidates):
            raise ValueError("candidate id is outside the frozen vocabulary")
        basal_ref, basal_payload = self._lookup(parsed.basal_artifact_id)
        result = dict(
            self._state_predictor(
                basal_artifact=basal_ref,
                basal_payload=basal_payload,
                candidate_ids=tuple(parsed.candidate_ids),
            )
        )
        require_json_value(result, path="$.state_result")
        _ensure_no_host_paths(result, path="$.state_result")
        return self._store_result(
            request,
            context,
            kind="state_response",
            revision=self._state_revision,
            input_ids=(basal_ref.id,),
            data=result,
        )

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
            type_=_JSON_ARTIFACT_TYPE,
            created_by=f"{BIO_TOOL_SOURCE}:{request.tool_id}",
            provenance=provenance,
        )
        ref = self._store.ref(artifact)
        self.grant_artifact(ref)
        stdout = json.dumps(
            {"artifact": _artifact_ref_payload(ref), "result": dict(data)},
            sort_keys=True,
            separators=(",", ":"),
        )
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
            artifacts=(ref,),
        )

    @staticmethod
    def _error(request: ToolRequest, code: str, *, exit_code: int) -> ToolResponse:
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stderr=json.dumps({"error": {"code": code}}, separators=(",", ":")),
            exit_code=exit_code,
        )


def build_bio_tool_bridge(
    executor: BioScientificToolExecutor,
    *,
    max_tool_calls: int = 12,
    allowed_tool_ids: Iterable[str] | None = None,
) -> ExecutorToolBridge:
    """Compose the executor with the same allowlist enforced by the bridge."""

    allowed = executor.allowed_tool_ids if allowed_tool_ids is None else frozenset(allowed_tool_ids)
    if not allowed.issubset(executor.allowed_tool_ids):
        raise ValueError("bridge tools must be granted by the Bio executor")
    return ExecutorToolBridge(
        executor,
        max_tool_calls=max_tool_calls,
        allowed_tool_ids=allowed,
    )


def build_bio_environment(
    executor: BioScientificToolExecutor,
    *,
    max_tool_calls: int = 12,
    max_steps: int | None = None,
    tool_timeout_s: float | None = None,
) -> DefaultEnvironment:
    """Minimal DefaultEnvironment composition for a STATE-based evolve turn."""

    return DefaultEnvironment(
        tool_bridge=build_bio_tool_bridge(executor, max_tool_calls=max_tool_calls),
        max_steps=max_steps,
        tool_timeout_s=tool_timeout_s,
    )


__all__ = [
    "BIO_TOOL_IDS",
    "BIO_TOOL_SOURCE",
    "BIO_TOOL_SPECS",
    "ArtifactGetInput",
    "BenchmarkValidateInput",
    "BenchmarkValidator",
    "BioScientificToolExecutor",
    "EffectToHitRankInput",
    "ResponseAnalyzeInput",
    "StatePredictInput",
    "StatePredictor",
    "bio_tool_catalog",
    "build_bio_environment",
    "build_bio_tool_bridge",
]
