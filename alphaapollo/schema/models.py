"""Minimum compatible cross-boundary and persistent AlphaApollo models.

The historical field names come from v3 Phase 03-05. New fields on the event
envelope are optional/defaulted so historical JSON remains readable. Runtime
backend objects, DataProto tensors, and product-line policy do not belong here.
"""

from __future__ import annotations

import math
from typing import Annotated, Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

from alphaapollo.schema.enums import (
    Domain,
    TrajectoryEventType,
    Verdict,
    VerifierComposition,
    VerifierLayer,
)
from alphaapollo.schema.json_value import require_json_value
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef, TrajectoryRef
from alphaapollo.schema.version import SCHEMA_VERSION

_STRICT = ConfigDict(extra="forbid", validate_assignment=True)
TrustLevel = Annotated[StrictInt, Field(ge=0, le=4)]
ProbabilityFloat = Annotated[float, Field(ge=0.0, le=1.0)]


class CostProgressRecord(BaseModel):
    """Phase-compatible per-step cost delta or accumulated total."""

    model_config = _STRICT

    tokens: Annotated[StrictInt, Field(ge=0)] = 0
    reasoning_tokens: Annotated[StrictInt, Field(ge=0)] = 0
    wall_clock_s: Annotated[float, Field(ge=0.0)] = 0.0
    gpu_s: Annotated[float, Field(ge=0.0)] = 0.0
    cpu_s: Annotated[float, Field(ge=0.0)] = 0.0
    tool_calls: Annotated[StrictInt, Field(ge=0)] = 0
    verifier_calls: Annotated[StrictInt, Field(ge=0)] = 0
    sandbox_time_s: Annotated[float, Field(ge=0.0)] = 0.0
    cache_hits: Annotated[StrictInt, Field(ge=0)] = 0
    artifacts_produced: Annotated[StrictInt, Field(ge=0)] = 0
    trust_level_improvement: StrictInt = 0
    branch_progress_score: float = 0.0
    budget_consumed_fraction: float = 0.0

    @field_validator(
        "wall_clock_s",
        "gpu_s",
        "cpu_s",
        "sandbox_time_s",
        "branch_progress_score",
        "budget_consumed_fraction",
    )
    @classmethod
    def _reject_non_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("float fields must be finite")
        return value

    def __add__(self, other: CostProgressRecord) -> CostProgressRecord:
        return CostProgressRecord(
            tokens=self.tokens + other.tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            wall_clock_s=self.wall_clock_s + other.wall_clock_s,
            gpu_s=self.gpu_s + other.gpu_s,
            cpu_s=self.cpu_s + other.cpu_s,
            tool_calls=self.tool_calls + other.tool_calls,
            verifier_calls=self.verifier_calls + other.verifier_calls,
            sandbox_time_s=self.sandbox_time_s + other.sandbox_time_s,
            cache_hits=self.cache_hits + other.cache_hits,
            artifacts_produced=self.artifacts_produced + other.artifacts_produced,
            trust_level_improvement=(self.trust_level_improvement + other.trust_level_improvement),
            branch_progress_score=(self.branch_progress_score + other.branch_progress_score),
            budget_consumed_fraction=(
                self.budget_consumed_fraction + other.budget_consumed_fraction
            ),
        )


class Budget(BaseModel):
    model_config = _STRICT

    max_dollars: float | None = Field(default=None, ge=0.0)
    max_wall_clock: float | None = Field(default=None, ge=0.0)
    max_gpu_s: float | None = Field(default=None, ge=0.0)
    max_tool_calls: int | None = Field(default=None, ge=0)
    per_branch_caps: dict[str, Any] = Field(default_factory=dict)

    @field_validator("max_dollars", "max_wall_clock", "max_gpu_s")
    @classmethod
    def _finite_caps(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("budget caps must be finite")
        return value

    @field_validator("per_branch_caps")
    @classmethod
    def _json_caps(cls, value: dict[str, Any]) -> dict[str, Any]:
        return require_json_value(value, path="$.per_branch_caps")


class VerifierGraphConfig(BaseModel):
    model_config = _STRICT

    composition: VerifierComposition = VerifierComposition.AND
    weights: dict[str, float] = Field(default_factory=dict)

    @field_validator("weights")
    @classmethod
    def _finite_weights(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(weight) for weight in value.values()):
            raise ValueError("verifier weights must be finite")
        return value


class ProblemSpec(BaseModel):
    model_config = _STRICT

    problem_statement: str
    domain: Domain
    constraints: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    budget: Budget = Field(default_factory=Budget)
    success_criteria: list[str] = Field(default_factory=list)
    verifier_config: VerifierGraphConfig = Field(default_factory=VerifierGraphConfig)
    source_id: str | None = None


class ProblemView(BaseModel):
    """Ground-truth-free problem projection visible to Solver and Verifier."""

    model_config = _STRICT

    statement: str
    constraints: list[str] = Field(default_factory=list)
    domain: Domain = Domain.MATH


class CandidateSubmission(BaseModel):
    model_config = _STRICT

    candidate_id: str
    session_id: str
    branch_id: str = "main"
    round: int = Field(default=0, ge=0)
    answer_text: str
    declared_format: str | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    workspace_snapshot_ref: str | None = None
    problem_view: ProblemView
    parent_candidate_id: str | None = None


class ToolCallRecord(BaseModel):
    model_config = _STRICT

    tool_id: str
    args: dict[str, Any] = Field(default_factory=dict)
    sandbox: dict[str, Any] | None = None
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    fs_diff: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    cost: CostProgressRecord = Field(default_factory=CostProgressRecord)

    @field_validator("args", "sandbox", "fs_diff")
    @classmethod
    def _json_execution_fields(cls, value: Any) -> Any:
        return require_json_value(value)


class Artifact(BaseModel):
    model_config = _STRICT

    id: str
    type: str
    content_ref: str | None = None
    hash: str | None = None
    provenance: ProvenanceRef | None = None
    contamination_flags: list[str] = Field(default_factory=list)
    created_by: str | None = None


class VerifierResult(BaseModel):
    model_config = _STRICT

    verifier_id: str
    layer: VerifierLayer
    trust_level: TrustLevel
    verdict: Verdict
    score: float
    witness: ArtifactRef | None = None
    cost: CostProgressRecord = Field(default_factory=CostProgressRecord)
    # Omission must never be interpreted as a zero-risk certification claim.
    false_positive_risk: ProbabilityFloat = 1.0
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("score")
    @classmethod
    def _finite_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("score must be finite")
        return value

    @field_validator("details")
    @classmethod
    def _json_details(cls, value: dict[str, Any]) -> dict[str, Any]:
        return require_json_value(value, path="$.details")


class RepairableFailure(BaseModel):
    model_config = _STRICT

    code: str
    message: str
    evidence: ArtifactRef | None = None


class VoteSummary(BaseModel):
    model_config = _STRICT

    n: int = Field(ge=0)
    n_pass: int = Field(default=0, ge=0)
    n_fail: int = Field(default=0, ge=0)
    n_inconclusive: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _counts_fit_total(self) -> VoteSummary:
        if self.n_pass + self.n_fail + self.n_inconclusive != self.n:
            raise ValueError("vote counts must equal n")
        return self


class VerificationReport(BaseModel):
    model_config = _STRICT

    verdict: Verdict
    trust_level: TrustLevel = 0
    is_solve: bool = False
    failures: list[RepairableFailure] = Field(default_factory=list)
    votes: VoteSummary | None = None
    report_text: str | None = None
    results: list[VerifierResult] = Field(default_factory=list)
    cost: CostProgressRecord = Field(default_factory=CostProgressRecord)
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _solve_requires_pass(self) -> VerificationReport:
        require_json_value(self.details, path="$.details")
        if self.is_solve and self.verdict is not Verdict.PASS:
            raise ValueError("is_solve=True requires verdict=PASS")
        return self


class TrajectoryEvent(BaseModel):
    """Append-only audit envelope compatible with historical v3 records."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    type: TrajectoryEventType
    event_id: str
    session_id: str
    branch_id: str | None = None
    timestamp: AwareDatetime
    payload: dict[str, Any] = Field(default_factory=dict)
    cost_delta: CostProgressRecord = Field(default_factory=CostProgressRecord)
    provenance: ProvenanceRef | None = None
    schema_version: str = SCHEMA_VERSION
    # ``None`` is intentional for historical JSONL: old events stay readable but a
    # metrics reducer cannot mistake missing evidence guarantees for the current
    # contract. ``TrajectoryStore.append`` stamps every newly persisted event.
    trajectory_schema_version: int | None = Field(default=None, ge=1)
    sequence: int | None = Field(default=None, ge=0)
    artifact_refs: list[ArtifactRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _persistent_values_are_json_exact(self) -> TrajectoryEvent:
        require_json_value(self.payload, path="$.payload")
        require_json_value(self.model_extra or {}, path="$.extra")
        return self


class SolutionPackage(BaseModel):
    model_config = _STRICT

    final_answer: str
    reasoning_summary: str
    proof_or_derivation: str | None = None
    executable_evidence: list[ArtifactRef] = Field(default_factory=list)
    code: ArtifactRef | None = None
    formal_proof: ArtifactRef | None = None
    experiment: ArtifactRef | None = None
    verifier_results: list[VerifierResult] = Field(default_factory=list)
    trust_level: TrustLevel = 0
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    reproducibility_instructions: str = ""
    trajectory_summary: TrajectoryRef
    confidence: ProbabilityFloat = 0.0


__all__ = [
    "Artifact",
    "Budget",
    "CandidateSubmission",
    "CostProgressRecord",
    "ProblemSpec",
    "ProblemView",
    "RepairableFailure",
    "SolutionPackage",
    "ToolCallRecord",
    "TrajectoryEvent",
    "VerificationReport",
    "VerifierGraphConfig",
    "VerifierResult",
    "VoteSummary",
]
