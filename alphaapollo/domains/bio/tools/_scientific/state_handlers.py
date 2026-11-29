"""Core STATE prediction, response analysis, hit ranking, and validation handlers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from alphacore.artifacts.schemas import require_json_value
from pydantic import BaseModel

from alphaapollo.domains.bio.tools._scientific.contracts import (
    _JSON_ARTIFACT_TYPE,
    _VALIDATION_FIELDS,
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    BenchmarkValidateInput,
    EffectToHitRankInput,
    ResponseAnalyzeInput,
    StatePredictInput,
    StatePrediction,
)
from alphaapollo.domains.bio.tools._scientific.validation import (
    _ensure_no_host_paths,
    _finite_number,
)
from alphaapollo.domains.bio.tools.evidence import BioSandboxReceipt
from alphaapollo.tool_execution import ExecutionContext, ToolRequest, ToolResponse


def execute_state_predict(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    journal = executor._research_journal
    if journal is None:
        return execute_state_prediction(executor, request, context, arguments)
    journal.claim(executor._research_binding, request.call_id, arguments.candidate_ids)
    try:
        response = execute_state_prediction(executor, request, context, arguments)
        body = json.loads(response.stdout)
        result = body["result"]
        journal.observe(
            executor._research_binding,
            request.call_id,
            artifact_id=result["response_manifest_artifact_id"],
            effects=result["effects"],
            evidence_refs=tuple(ref.id for ref in response.artifacts),
            artifacts=response.artifacts,
        )
        return response
    except Exception:
        journal.incomplete(executor._research_binding, "execution_failed")
        raise


def execute_state_prediction(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = StatePredictInput.model_validate(arguments)
    if len(parsed.candidate_ids) != len(set(parsed.candidate_ids)):
        raise ValueError("candidate ids must be unique")
    if not set(parsed.candidate_ids).issubset(executor._frozen_candidates):
        raise ValueError("candidate id is outside the frozen vocabulary")
    if executor._state_basal_artifact is None:  # guarded at construction
        raise RuntimeError("state basal artifact is unavailable")
    basal_ref = executor._state_basal_artifact
    executor._store.verify(basal_ref)
    prediction = executor._state_predictor(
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
    executor._store.verify(matrix_ref)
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
    return executor._store_result(
        request,
        context,
        kind="state_response",
        revision=executor._state_revision,
        input_ids=(basal_ref.id, matrix_ref.id),
        data=result,
        artifact_type=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
        result_artifact_id_field="response_manifest_artifact_id",
        additional_artifacts=tuple(
            ref for ref in (matrix_ref, prediction.sandbox_evidence_artifact) if ref is not None
        ),
        sandbox_receipt=receipt,
    )


def execute_response_analyze(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = ResponseAnalyzeInput.model_validate(arguments)
    response_ref, payload = executor._lookup(parsed.response_artifact_id)
    if (
        response_ref.type != STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE
        or not isinstance(payload, Mapping)
        or payload.get("kind") != "state_response"
    ):
        return executor._error(request, "expected_state_response_manifest", exit_code=2)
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
    return executor._store_result(
        request,
        context,
        kind="response_analysis",
        revision="apollo-bio-response-analyze-v1",
        input_ids=(response_ref.id,),
        data=analysis,
    )


def execute_effect_to_hit_rank(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = EffectToHitRankInput.model_validate(arguments)
    analysis_ref, payload = executor._lookup(parsed.analysis_artifact_id)
    if (
        analysis_ref.type != _JSON_ARTIFACT_TYPE
        or not isinstance(payload, Mapping)
        or payload.get("kind") != "response_analysis"
    ):
        return executor._error(request, "expected_response_analysis_artifact", exit_code=2)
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
            not isinstance(row, Mapping) or "effect_mean" not in row for row in cumulative.values()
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
    if set(ranking) != executor._ranking_candidates:
        raise ValueError("ranking must cover the complete frozen candidate set")
    return executor._store_result(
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


def execute_benchmark_validate(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = BenchmarkValidateInput.model_validate(arguments)
    ranking_ref, payload = executor._lookup(parsed.ranking_artifact_id)
    data = payload.get("data") if isinstance(payload, Mapping) else None
    ranking = data.get("ranking") if isinstance(data, Mapping) else None
    if (
        not isinstance(ranking, Sequence)
        or isinstance(ranking, (str, bytes))
        or not ranking
        or any(not isinstance(item, str) or not item for item in ranking)
    ):
        raise ValueError("ranking artifact has no valid ranking")
    raw = executor._benchmark_validator(ranking=tuple(ranking))
    if not isinstance(raw, Mapping) or raw.get("sandboxed") is not True:
        raise ValueError("validator must attest sandboxed execution")
    aggregate = {field: raw[field] for field in _VALIDATION_FIELDS}
    aggregate["recall_at_budget"] = _finite_number(
        aggregate["recall_at_budget"], field="recall_at_budget"
    )
    aggregate["recall_at_fdr"] = _finite_number(aggregate["recall_at_fdr"], field="recall_at_fdr")
    if (
        not isinstance(aggregate["evaluation_receipt_digest"], str)
        or not aggregate["evaluation_receipt_digest"]
    ):
        raise ValueError("evaluation receipt digest must be non-empty")
    aggregate["sandboxed"] = True
    return executor._store_result(
        request,
        context,
        kind="validation_aggregate",
        revision=executor._benchmark_revision,
        input_ids=(ranking_ref.id,),
        data=aggregate,
    )
