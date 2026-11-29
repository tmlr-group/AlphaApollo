"""Sandbox-backed tool execution handlers for analysis, chemistry, matrix, and retrieval."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from alphacore.artifacts.schemas import ArtifactRef
from pydantic import BaseModel

from alphaapollo.domains.bio.chemistry import CompoundProfileInput, CompoundSimilarityInput
from alphaapollo.domains.bio.tools._scientific.validation import (
    _ensure_no_host_paths,
    require_candidate_coverage,
    require_retrieval_coverage,
)
from alphaapollo.domains.bio.tools.analysis import PathwayEnrichInput
from alphaapollo.domains.bio.tools.evidence import BioSandboxReceipt
from alphaapollo.domains.bio.tools.retrieval import BioRetrieveInput
from alphaapollo.domains.bio.tools.retrieval_sandbox import RETRIEVAL_TOOL_ID
from alphaapollo.tool_execution import ExecutionContext, ToolRequest, ToolResponse


def execute_analysis_result(
    executor: Any,
    *,
    request: ToolRequest,
    context: ExecutionContext,
    primary_artifact: ArtifactRef,
    candidates: tuple[str, ...],
    model_arguments: Mapping[str, Any],
    kind: str,
    revision_field: str,
) -> ToolResponse:
    suite = executor._analysis_sandboxes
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
        require_candidate_coverage(result, candidates=candidates)
    revision = result.get(revision_field)
    if not isinstance(revision, str) or not revision:
        raise ValueError("analysis sandbox result has no method revision")
    receipt = BioSandboxReceipt.model_validate(body.get("sandbox_receipt"))
    evidence_id = body.get("evidence_artifact_id")
    evidence_ref = next((ref for ref in response.artifacts if ref.id == evidence_id), None)
    if evidence_ref is None:
        raise ValueError("analysis sandbox response omitted its evidence artifact")
    return executor._store_result(
        request,
        context,
        kind=kind,
        revision=revision,
        input_ids=(primary_artifact.id,),
        data=result,
        additional_artifacts=(evidence_ref,),
        sandbox_receipt=receipt,
    )


def execute_pathway_enrich(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = PathwayEnrichInput.model_validate(arguments)
    differential_ref, payload = executor._lookup(parsed.differential_expression_artifact_id)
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
        or not set(candidates).issubset(executor._frozen_candidates)
    ):
        raise ValueError("differential-expression coverage is invalid")
    return execute_analysis_result(
        executor,
        request=request,
        context=context,
        primary_artifact=differential_ref,
        candidates=candidates,
        model_arguments={"top_n": parsed.top_n},
        kind="pathway_evidence",
        revision_field="gene_set_revision",
    )


def execute_chemistry_result(
    executor: Any, *, request: ToolRequest, context: ExecutionContext
) -> ToolResponse:
    suite = executor._chemistry_sandboxes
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
    return executor._store_result(
        request,
        context,
        kind=f"{request.tool_id}_evidence",
        revision=revision,
        input_ids=(suite.catalog_artifact.id,),
        data=result,
        additional_artifacts=(evidence_ref,),
        sandbox_receipt=receipt,
    )


def execute_compound_profile(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = CompoundProfileInput.model_validate(arguments)
    if len(parsed.candidate_ids) != len(set(parsed.candidate_ids)):
        raise ValueError("candidate IDs must be unique")
    if not set(parsed.candidate_ids).issubset(executor._frozen_candidates):
        raise ValueError("candidate ID is outside the frozen vocabulary")
    return execute_chemistry_result(executor, request=request, context=context)


def execute_compound_similarity(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = CompoundSimilarityInput.model_validate(arguments)
    references = parsed.reference_candidate_ids
    if len(references) != len(set(references)):
        raise ValueError("reference candidate IDs must be unique")
    requested = {parsed.query_candidate_id, *references}
    if not requested.issubset(executor._frozen_candidates):
        raise ValueError("candidate ID is outside the frozen vocabulary")
    return execute_chemistry_result(executor, request=request, context=context)


def execute_response_matrix_inspect(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    """Read matrix dimensions inside the sandbox; never values, identifiers, or paths."""

    from alphaapollo.domains.bio.tools._scientific.contracts import ResponseMatrixInspectInput

    parsed = ResponseMatrixInspectInput.model_validate(arguments)
    matrix_ref = executor.resolve_response_matrix(parsed.response_manifest_artifact_id)

    # candidate_count comes from the verified manifest, not from the matrix.
    _, payload = executor._lookup(parsed.response_manifest_artifact_id)
    data = payload.get("data") if isinstance(payload, Mapping) else {}
    candidate_count = data.get("candidate_count")
    if not isinstance(candidate_count, int) or candidate_count <= 0:
        raise ValueError("STATE response manifest has no positive candidate_count")

    sandbox = executor._response_matrix_sandbox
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


def execute_bio_retrieve(
    executor: Any, request: ToolRequest, context: ExecutionContext, arguments: BaseModel
) -> ToolResponse:
    parsed = BioRetrieveInput.model_validate(arguments)
    if not set(parsed.candidate_ids).issubset(executor._frozen_candidates):
        raise ValueError("candidate id is outside the frozen vocabulary")
    sandbox = executor._retrieval_sandbox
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
        return executor._error(request, "backend_failure", exit_code=1)
    _ensure_no_host_paths(result, path=f"$.{RETRIEVAL_TOOL_ID}")
    try:
        require_retrieval_coverage(
            result,
            candidate_ids=tuple(parsed.candidate_ids),
            evidence_kinds=tuple(parsed.evidence_kinds),
        )
    except ValueError:
        return executor._error(request, "backend_failure", exit_code=1)
    receipt = BioSandboxReceipt.model_validate(body.get("sandbox_receipt"))
    evidence_id = body.get("evidence_artifact_id")
    evidence_ref = next((ref for ref in response.artifacts if ref.id == evidence_id), None)
    if evidence_ref is None:
        raise ValueError("retrieval sandbox response omitted its evidence artifact")
    return executor._store_result(
        request,
        context,
        kind="retrieval_evidence",
        revision=result["ranking_revision"],
        input_ids=(sandbox.snapshot_artifact.id,),
        data=result,
        additional_artifacts=(evidence_ref,),
        sandbox_receipt=receipt,
    )
