"""Input contracts, media types, and injected backend protocols for Apollo-Bio tools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from alphacore.artifacts.schemas import ArtifactRef
from pydantic import BaseModel, ConfigDict, Field

from alphaapollo.tool_execution import ExecutionContext, ToolRequest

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


class StateBudgetExhausted(RuntimeError):
    """An injected STATE predictor refused a call because its budget is spent.

    Tool callers receive the typed ``state_budget_exhausted`` code instead of an
    opaque backend failure, so an agent can stop requesting STATE.
    """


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
