"""All HLD §3 data contracts as strict Pydantic v2 models (the frozen bus).

Transcribed verbatim from docs/design/HLD.md §3.1-§3.8. Every model sets
``ConfigDict(extra="forbid", validate_assignment=True)`` (D-02): unknown fields
raise; in-place mutation re-validates.

Constraints:
  - Import direction: stdlib -> pydantic -> ``alphaapollo.schema.enums`` /
    ``alphaapollo.schema.refs``. NO verl import (XCUT-02, HLD §8 root node).
  - ``trust_level`` is a constrained ``int`` 0-4 via ``Annotated[StrictInt,
    Field(ge=0, le=4)]`` (D-04) — NOT an enum. ``StrictInt`` rejects ``bool``
    (WR-01).
  - Budget caps are ``Field(ge=0)`` — negatives rejected (SCHEMA-04).
  - All datetime fields are ``AwareDatetime`` — naive datetime rejected (D-04 UTC).
  - ``VerifierGraphConfig`` carries the composition mode ONLY; layer routing is
    Phase 2 (D-13).
  - ``Workspace``/``MemoryContext`` are minimal round-trippable placeholders; the
    rich behavior is Phase 3/5 (do NOT build it here).
"""

from __future__ import annotations

import math
from typing import Annotated, Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt, field_validator

from alphaapollo.schema.enums import (
    BranchStatus,
    ContaminationPolicy,
    Domain,
    LoggingPolicy,
    TrajectoryEventType,
    Verdict,
    VerifierComposition,
    VerifierLayer,
)
from alphaapollo.schema.refs import (
    ArtifactRef,
    ProvenanceRef,
    TrajectoryRef,
)

# Shared strict config applied to every §3 contract model (D-02).
_STRICT = ConfigDict(extra="forbid", validate_assignment=True)

# Reusable constrained-int annotation for trust_level (§3.1/§3.3/§3.4/§3.5, 0-4).
# Uses StrictInt to reject bool silently coercing to int (WR-01 fix).
TrustLevel = Annotated[StrictInt, Field(ge=0, le=4)]

# Reusable constrained-float for genuine probability fields (WR-03 fix).
# Applied ONLY to true probabilities: SolutionPackage.confidence,
# VerifierResult.false_positive_risk. Do NOT apply to score / priority /
# est_value_of_continuation — those are intentionally unbounded per HLD §3.
ProbabilityFloat = Annotated[float, Field(ge=0.0, le=1.0)]


# ===========================================================================
# §3.7 CostProgressRecord  (defined first — referenced by many contracts)
# ===========================================================================
class CostProgressRecord(BaseModel):
    """§3.7 budget-spend record. Per-step deltas sum to a session total (SCHEMA-05).

    ``add()`` / ``__add__`` perform field-wise summation so per-step deltas roll up
    to a running session total. ``budget_consumed_fraction`` tracks spend against
    the session's fixed budget B (constraint tracking); ``is_exhausted`` flags
    B-exhaustion. All arithmetic is data-only (no I/O).

    Delta vs total semantics (IN-06 clarification):
      - Each ``CostProgressRecord`` stores *delta* values (per-step increments).
      - ``add()`` sums deltas field-wise into a running *total*.
      - ``budget_consumed_fraction`` in a delta = fractional spend of ONE step.
      - ``budget_consumed_fraction`` in a total = cumulative fraction (may exceed 1.0
        when the sum of deltas exceeds the budget).
      - Use ``clamped_fraction`` to get a value in [0.0, 1.0] guaranteed.
      - ``is_exhausted`` is True when the total fraction >= 1.0.
    """

    model_config = _STRICT

    # WR-01: StrictInt rejects bool silently coercing to int; ge=0 on the
    # non-negative resource counters (a per-step delta is never negative).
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
    # A trust delta may be negative (regression), so no ge=0 here — but still
    # StrictInt so True/False can't masquerade as +1/0.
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
    def _reject_non_finite(cls, v: float) -> float:
        """Reject NaN and inf on every float field (WR-02 fix) — field-wise sums
        and ``is_exhausted`` must stay deterministic. ``Field(ge=0.0)`` already
        bars -inf on the duration fields; this also bars +inf and NaN, and
        covers the unbounded score/fraction fields too."""
        if not math.isfinite(v):
            raise ValueError("float fields must be finite (not NaN or inf)")
        return v

    def add(self, other: CostProgressRecord) -> CostProgressRecord:
        """Field-wise sum of two records (per-step delta -> running total, SCHEMA-05).

        Additive resource counters sum directly. ``budget_consumed_fraction`` also
        sums so that summing per-step fractional deltas yields the session total
        fraction; callers cap/derive against Budget as needed.
        """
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
            trust_level_improvement=self.trust_level_improvement + other.trust_level_improvement,
            branch_progress_score=self.branch_progress_score + other.branch_progress_score,
            budget_consumed_fraction=self.budget_consumed_fraction + other.budget_consumed_fraction,
        )

    def __add__(self, other: CostProgressRecord) -> CostProgressRecord:
        return self.add(other)

    @property
    def is_exhausted(self) -> bool:
        """True when the fixed budget B is exhausted (fraction >= 1.0, SCHEMA-05)."""
        return self.budget_consumed_fraction >= 1.0

    @property
    def clamped_fraction(self) -> float:
        """budget_consumed_fraction clamped to [0.0, 1.0] (IN-06 fix).

        Use this when you need a guaranteed-in-range fraction (e.g. for display
        or ratio calculations). The raw ``budget_consumed_fraction`` may exceed
        1.0 when summed deltas overshoot the budget.
        """
        return max(0.0, min(self.budget_consumed_fraction, 1.0))


# ===========================================================================
# §3.8 Budget  (referenced by ProblemSpec)
# ===========================================================================
class Budget(BaseModel):
    """§3.8 fixed compute budget B. Negative caps rejected (SCHEMA-04).

    CROSS-PLAN CONTRACT (consumed by 01-04 OQ-2): ``per_branch_caps`` is a flexible
    ``dict`` able to express per-branch token caps AND a branch count, because the
    standard B ("8 branches x 4k tokens") has no direct token/branch field. Do NOT
    over-constrain it to a scalar; do NOT add new top-level Budget fields (frozen).
    """

    model_config = _STRICT

    max_dollars: Annotated[float, Field(ge=0)] | None = None
    max_wall_clock: Annotated[float, Field(ge=0)] | None = None
    max_gpu_s: Annotated[float, Field(ge=0)] | None = None
    max_tool_calls: Annotated[StrictInt, Field(ge=0)] | None = None
    per_branch_caps: dict[str, Any] = Field(default_factory=dict)


# ===========================================================================
# §3.1 ComponentSpec + derived Specs
# ===========================================================================
class ComponentSpec(BaseModel):
    """§3.1 common spec all major components derive from."""

    model_config = _STRICT

    id: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    allowed_tools: list[str] = Field(default_factory=list)
    required_sandbox: dict[str, Any] | None = None
    cost_model: dict[str, Any] = Field(default_factory=dict)
    latency_model: dict[str, Any] = Field(default_factory=dict)
    trust_level: TrustLevel = 0
    failure_modes: list[str] = Field(default_factory=list)
    logging_policy: LoggingPolicy = LoggingPolicy.STANDARD
    verifier_relationship: str = ""
    contamination_policy: ContaminationPolicy = ContaminationPolicy.NONE
    reproducibility_requirements: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(ComponentSpec):
    """§3.1 derived spec for a tool."""


class VerifierSpec(ComponentSpec):
    """§3.1 derived spec for a verifier."""


class AgentSpec(ComponentSpec):
    """§3.1 derived spec for an agent."""


class RouterSpec(ComponentSpec):
    """§3.1 derived spec for a router."""


class MemorySpec(ComponentSpec):
    """§3.1 derived spec for memory."""


class SkillSpec(ComponentSpec):
    """§3.1 derived spec for a skill."""


class BenchmarkAdapterSpec(ComponentSpec):
    """§3.1 derived spec for a benchmark adapter."""


class EnvironmentSpec(ComponentSpec):
    """§3.1 derived spec for an environment."""


# ===========================================================================
# §3.4 VerifierGraphConfig + VerifierResult
# ===========================================================================
class VerifierGraphConfig(BaseModel):
    """§3.4 minimal verifier-graph config — composition mode ONLY (D-13).

    Layer routing (which layer judges which problem) is Phase 2 (VERIFY-*).
    Phase 1 leaves this minimally populated.
    """

    model_config = _STRICT

    composition: VerifierComposition = VerifierComposition.AND
    weights: dict[str, float] = Field(default_factory=dict)


class VerifierResult(BaseModel):
    """§3.4 result of a single verifier run."""

    model_config = _STRICT

    verifier_id: str
    layer: VerifierLayer
    trust_level: TrustLevel
    verdict: Verdict
    score: float  # domain-specific; intentionally unbounded per HLD §3.4
    witness: ArtifactRef | None = None
    cost: CostProgressRecord = Field(default_factory=CostProgressRecord)
    false_positive_risk: ProbabilityFloat = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


# ===========================================================================
# §3.5 SolutionPackage
# ===========================================================================
class SolutionPackage(BaseModel):
    """§3.5 final verifier-confirmed solution package."""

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


# ===========================================================================
# §3.3 ProgramGraph + ProgramNode + Edge + BranchState
# ===========================================================================
class ProgramNode(BaseModel):
    """§3.3 program-graph node.

    Node types (design-level): propose / tool_call / verify / critique /
    compare / human_steer / decompose.
    """

    model_config = _STRICT

    id: str
    type: str
    config: dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    """§3.3 directed edge between two ProgramNodes."""

    model_config = _STRICT

    source: str
    target: str
    condition: str | None = None


class ProgramGraph(BaseModel):
    """§3.3 program graph: nodes, edges, entry/exit."""

    model_config = _STRICT

    nodes: list[ProgramNode] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    entry_node_id: str | None = None
    exit_node_ids: list[str] = Field(default_factory=list)


class BranchState(BaseModel):
    """§3.3 per-branch execution state read by RunManager."""

    model_config = _STRICT

    branch_id: str
    parent_id: str | None = None
    current_context_ref: str | None = None
    active_sandbox: dict[str, Any] | None = None
    pending_tool_call: dict[str, Any] | None = None
    expected_next: str | None = None
    verifier_dependency: str | None = None
    artifact_deps: list[ArtifactRef] = Field(default_factory=list)
    priority: float = 0.0  # scheduler-defined scale; intentionally unbounded per HLD §3.3
    cost_so_far: CostProgressRecord = Field(default_factory=CostProgressRecord)
    est_value_of_continuation: float = 0.0  # marginal solve prob PER UNIT budget — a rate, can exceed 1.0 (HLD §3.3)
    trust_level: TrustLevel = 0
    status: BranchStatus = BranchStatus.ACTIVE


# ===========================================================================
# §3.8 Supporting records (ToolCallRecord, Artifact, Skill, Checkpoint)
# ===========================================================================
class ToolCallRecord(BaseModel):
    """§3.8 record of a single tool invocation."""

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


class Artifact(BaseModel):
    """§3.8 stored artifact produced during a session."""

    model_config = _STRICT

    id: str
    type: str
    content_ref: str | None = None
    hash: str | None = None
    provenance: ProvenanceRef | None = None
    contamination_flags: list[str] = Field(default_factory=list)
    created_by: str | None = None


class Skill(BaseModel):
    """§3.8 reusable skill record."""

    model_config = _STRICT

    name: str
    domain: Domain
    description: str = ""
    preconditions: list[str] = Field(default_factory=list)
    tool_requirements: list[str] = Field(default_factory=list)
    procedure: str = ""
    examples: list[str] = Field(default_factory=list)
    verifier: str | None = None
    failure_modes: list[str] = Field(default_factory=list)
    performance_stats: dict[str, Any] = Field(default_factory=dict)
    version: str = "0.1.0"
    update_history: list[str] = Field(default_factory=list)


class Checkpoint(BaseModel):
    """§3.8 session checkpoint snapshot references."""

    model_config = _STRICT

    session_snapshot_ref: str | None = None
    branch_snapshots: list[str] = Field(default_factory=list)
    workspace_snapshot: str | None = None
    timestamp: AwareDatetime


# ===========================================================================
# Minimal placeholders referenced by ProblemSession (rich behavior: Phase 3/5)
# ===========================================================================
class Workspace(BaseModel):
    """Minimal round-trippable Workspace placeholder (§3.2). Phase 3/5 fills it."""

    model_config = _STRICT

    id: str | None = None
    files: dict[str, Any] = Field(default_factory=dict)


class MemoryContext(BaseModel):
    """Minimal round-trippable MemoryContext placeholder (§3.2). Phase 3/5 fills it."""

    model_config = _STRICT

    entries: list[dict[str, Any]] = Field(default_factory=list)


# ===========================================================================
# §3.2 ProblemSpec + ProblemSession
# ===========================================================================
class ProblemSpec(BaseModel):
    """§3.2 problem definition."""

    model_config = _STRICT

    problem_statement: str
    domain: Domain
    constraints: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    budget: Budget = Field(default_factory=Budget)
    success_criteria: list[str] = Field(default_factory=list)
    verifier_config: VerifierGraphConfig = Field(default_factory=VerifierGraphConfig)
    # Optional provenance back to the source dataset row (e.g. AIME "60",
    # miniF2F "mathd_algebra_478"). Default None keeps every existing payload
    # valid. Carries the ingest source id that would otherwise be lost when a
    # session keys off a content hash (see ingest.make_problem_session).
    source_id: str | None = None


class ProblemSession(BaseModel):
    """§3.2 persistable session object driven by a SessionRunner."""

    model_config = _STRICT

    id: str
    created_at: AwareDatetime
    spec: ProblemSpec
    program_graph: ProgramGraph = Field(default_factory=ProgramGraph)
    branches: list[BranchState] = Field(default_factory=list)
    workspace: Workspace = Field(default_factory=Workspace)
    memory_context: MemoryContext = Field(default_factory=MemoryContext)
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    cost: CostProgressRecord = Field(default_factory=CostProgressRecord)
    trajectory_ref: TrajectoryRef | None = None
    solution_package: SolutionPackage | None = None


# ===========================================================================
# §3.6 TrajectoryEvent  (type is the 16-value enum from enums.py)
# ===========================================================================
class TrajectoryEvent(BaseModel):
    """§3.6 typed learning object (not a chat log). ``type`` is the 16-value enum."""

    model_config = _STRICT

    type: TrajectoryEventType
    event_id: str
    session_id: str
    branch_id: str | None = None
    timestamp: AwareDatetime
    payload: dict[str, Any] = Field(default_factory=dict)
    cost_delta: CostProgressRecord = Field(default_factory=CostProgressRecord)
    provenance: ProvenanceRef
