"""Contracts exchanged by AlphaHebe's fixed candidate lifecycle."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, TypeVar

from alphahebe.artifacts import (
    ArtifactVersion,
    PromptCandidateProposal,
    RolePromptTarget,
    WorkflowCandidateProposal,
)
from alphahebe.evidence import ExecutionEvidence
from alphahebe.search import SearchTrialRunner, TrialBudget

PROMPT_CONTROL_INTERFACE_VERSION = "alphahebe.prompt-control.v3"
WORKFLOW_CONTROL_INTERFACE_VERSION = "alphahebe.workflow-control.v2"

CandidateT = TypeVar("CandidateT")


@dataclass(frozen=True, slots=True)
class PromptOptimizationResult:
    """Auditable retain-or-rollback outcome for one Stage-1 iteration."""

    selected: str
    selected_version: ArtifactVersion
    reason: str
    proposal: PromptCandidateProposal
    incumbent_version: ArtifactVersion
    candidate_version: ArtifactVersion
    incumbent: ExecutionEvidence
    candidate: ExecutionEvidence
    interface_version: str = PROMPT_CONTROL_INTERFACE_VERSION

    @property
    def promoted(self) -> bool:
        return self.selected == "candidate"

    def to_record(self) -> dict[str, Any]:
        """Return the complete JSON-shaped experiment record."""

        return asdict(self)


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
    interface_version: str = WORKFLOW_CONTROL_INTERFACE_VERSION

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

    def propose(self, incumbent_text: str) -> PromptCandidateProposal: ...


class EvidenceCollector(Protocol):
    """Collect execution evidence without artifact mutation authority."""

    def collect(
        self,
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence: ...


class WorkflowSearchMethod(Protocol[CandidateT]):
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
