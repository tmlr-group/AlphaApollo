"""Public contracts and controllers for the candidate lifecycle."""

from alphahebe.artifacts import ArtifactVersion
from alphahebe.evidence import ExecutionCost, ExecutionEvidence, SearchTrialFeedback
from alphahebe.control.contracts import (
    OPTIMIZATION_INTERFACE_VERSION,
    CandidateProposal,
    EvidenceCollector,
    OptimizationResult,
    PromptArtifactAdapter,
    PromptPatch,
    PromptSearchMethod,
    RolePromptTarget,
    SearchTrialRunner,
    TrialBudget,
    WorkflowCandidateProposal,
    WorkflowOptimizationResult,
    WorkflowArtifactAdapter,
    WorkflowOptimizer,
    text_digest,
)
from alphahebe.control.controller import (
    PromptOptimizationController,
    TrialBudgetExceeded,
    WorkflowOptimizationController,
)

__all__ = [
    "CandidateProposal",
    "EvidenceCollector",
    "ExecutionCost",
    "ExecutionEvidence",
    "OptimizationResult",
    "OPTIMIZATION_INTERFACE_VERSION",
    "PromptArtifactAdapter",
    "PromptPatch",
    "PromptSearchMethod",
    "ArtifactVersion",
    "RolePromptTarget",
    "SearchTrialFeedback",
    "PromptOptimizationController",
    "WorkflowCandidateProposal",
    "TrialBudget",
    "WorkflowOptimizationController",
    "WorkflowOptimizationResult",
    "WorkflowArtifactAdapter",
    "WorkflowOptimizer",
    "TrialBudgetExceeded",
    "SearchTrialRunner",
    "text_digest",
]
