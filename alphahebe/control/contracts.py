"""Contracts exchanged by AlphaHebe's fixed candidate lifecycle."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Any, Protocol, TypeVar

from alphahebe.artifacts import ArtifactVersion
from alphahebe.evidence import ExecutionEvidence, SearchTrialFeedback

OPTIMIZATION_INTERFACE_VERSION = "reasoning-module.prompt.v2"
WORKFLOW_OPTIMIZATION_INTERFACE_VERSION = "reasoning-module.workflow.v1"

CandidateT = TypeVar("CandidateT")


def text_digest(text: str) -> str:
    """Return the content identity used to guard a text patch."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RolePromptTarget:
    """One inline role system-prompt slot in an provider Workflow."""

    role_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.role_id, str) or not self.role_id.strip():
            raise ValueError("role_id must be non-empty")


@dataclass(frozen=True, slots=True)
class PromptPatch:
    """A text-only mutation; it cannot express Workflow or tool changes."""

    target: RolePromptTarget
    before_digest: str
    after_text: str
    operator: str

    def __post_init__(self) -> None:
        if not isinstance(self.target, RolePromptTarget):
            raise TypeError("target must be a RolePromptTarget")
        if not isinstance(self.before_digest, str) or not self.before_digest.strip():
            raise ValueError("before_digest must be non-empty")
        if not isinstance(self.after_text, str) or not self.after_text.strip():
            raise ValueError("after_text must be non-empty")
        if not isinstance(self.operator, str) or not self.operator.strip():
            raise ValueError("operator must be non-empty")


@dataclass(frozen=True, slots=True)
class CandidateProposal:
    """One prompt patch and the search-only record that produced it."""

    patch: PromptPatch
    search_record: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.patch, PromptPatch):
            raise TypeError("patch must be a PromptPatch")
        if not isinstance(self.search_record, dict):
            raise TypeError("search_record must be a dict")

    @property
    def text(self) -> str:
        """Compatibility projection for consumers that only need candidate text."""

        return self.patch.after_text

    @property
    def optimizer(self) -> str:
        """Compatibility projection for the text operator name."""

        return self.patch.operator


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Auditable retain-or-rollback outcome for one Stage-1 iteration."""

    selected: str
    selected_version: ArtifactVersion
    reason: str
    proposal: CandidateProposal
    incumbent_version: ArtifactVersion
    candidate_version: ArtifactVersion
    incumbent: ExecutionEvidence
    candidate: ExecutionEvidence
    interface_version: str = OPTIMIZATION_INTERFACE_VERSION

    @property
    def promoted(self) -> bool:
        return self.selected == "candidate"

    def to_record(self) -> dict[str, Any]:
        """Return the complete JSON-shaped experiment record."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrialBudget:
    """Maximum complete Workflow trials available to one optimizer call."""

    max_trials: int

    def __post_init__(self) -> None:
        if isinstance(self.max_trials, bool) or not isinstance(self.max_trials, int):
            raise TypeError("max_trials must be an integer")
        if self.max_trials < 0:
            raise ValueError("max_trials must be non-negative")


@dataclass(frozen=True, slots=True)
class WorkflowCandidateProposal:
    """One provider-owned candidate and its method-owned search record."""

    method_id: str
    parent_artifact_digest: str
    candidate_config: Any = field(repr=False)
    mutation_record: dict[str, Any] = field(default_factory=dict)
    search_record: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("method_id", "parent_artifact_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        for name in ("mutation_record", "search_record"):
            if not isinstance(getattr(self, name), dict):
                raise TypeError(f"{name} must be a dict")


@dataclass(frozen=True, slots=True)
class WorkflowOptimizationResult:
    """Auditable outcome for one method-agnostic Workflow optimization call."""

    selected: str
    selected_version: ArtifactVersion
    reason: str
    method_id: str
    incumbent_version: ArtifactVersion
    proposal: WorkflowCandidateProposal | None = field(default=None, repr=False)
    candidate_version: ArtifactVersion | None = None
    incumbent: ExecutionEvidence | None = None
    candidate: ExecutionEvidence | None = None
    trial_count: int = 0
    interface_version: str = WORKFLOW_OPTIMIZATION_INTERFACE_VERSION

    @property
    def promoted(self) -> bool:
        return self.selected == "candidate"

    def to_record(self) -> dict[str, Any]:
        """Return an audit record without duplicating the RunConfig artifact."""

        record = {
            "selected": self.selected,
            "selected_version": asdict(self.selected_version),
            "reason": self.reason,
            "method_id": self.method_id,
            "incumbent_version": asdict(self.incumbent_version),
            "proposal": None,
            "candidate_version": (
                asdict(self.candidate_version) if self.candidate_version is not None else None
            ),
            "incumbent": asdict(self.incumbent) if self.incumbent is not None else None,
            "candidate": asdict(self.candidate) if self.candidate is not None else None,
            "trial_count": self.trial_count,
            "interface_version": self.interface_version,
        }
        if self.proposal is not None:
            record["proposal"] = {
                "method_id": self.proposal.method_id,
                "parent_artifact_digest": self.proposal.parent_artifact_digest,
                "candidate_artifact_digest": (
                    self.candidate_version.artifact_digest
                    if self.candidate_version is not None
                    else None
                ),
                "mutation_record": dict(self.proposal.mutation_record),
                "search_record": dict(self.proposal.search_record),
            }
        return record


class PromptSearchMethod(Protocol):
    """Produce one prompt candidate without promotion authority."""

    @property
    def target(self) -> RolePromptTarget: ...

    def propose(self, incumbent_text: str) -> CandidateProposal: ...


class PromptArtifactAdapter(Protocol):
    """Read and materialize provider-owned prompt artifacts."""

    def read_prompt(
        self,
        version: ArtifactVersion,
        target: RolePromptTarget,
    ) -> str: ...

    def materialize(
        self,
        parent: ArtifactVersion,
        patch: PromptPatch,
        candidate_id: str,
    ) -> ArtifactVersion: ...


class EvidenceCollector(Protocol):
    """Collect execution evidence without artifact mutation authority."""

    def collect(
        self,
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence: ...


class SearchTrialRunner(Protocol[CandidateT]):
    """Run bounded intermediate trials and expose only search feedback."""

    @property
    def trials_used(self) -> int: ...

    def run(self, candidate: CandidateT, *, candidate_id: str) -> SearchTrialFeedback: ...


class WorkflowOptimizer(Protocol[CandidateT]):
    """Method-neutral proposal strategy with no promotion authority."""

    @property
    def method_id(self) -> str: ...

    def optimize(
        self,
        incumbent: CandidateT,
        *,
        budget: TrialBudget,
        run_trial: SearchTrialRunner[CandidateT],
    ) -> WorkflowCandidateProposal: ...


class WorkflowArtifactAdapter(Protocol[CandidateT]):
    """Provider-owned validation and materialization used by the controller."""

    def read_config(self, version: ArtifactVersion) -> CandidateT: ...

    def candidate_digest(self, candidate: CandidateT) -> str: ...

    def validate_candidate(
        self,
        incumbent: CandidateT,
        candidate: CandidateT,
        mutation_policy: object,
    ) -> None: ...

    def materialize_workflow(
        self,
        parent: ArtifactVersion,
        candidate: CandidateT,
        candidate_id: str,
    ) -> ArtifactVersion: ...
