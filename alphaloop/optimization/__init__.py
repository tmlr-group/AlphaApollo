"""Supported contracts and controller for reasoning-module optimization."""

from alphaloop.evaluation import ExecutionCost, SearchTrialFeedback
from alphaloop.optimization.contracts import (
    OPTIMIZATION_INTERFACE_VERSION,
    ArtifactEvaluator,
    CandidateProposal,
    ExecutionEvidence,
    OptimizationResult,
    PromptOperator,
    PromptPatch,
    ReasoningModuleAdapter,
    ReasoningModuleVersion,
    RolePromptTarget,
    WorkflowCandidateProposal,
    WorkflowOptimizationBudget,
    WorkflowOptimizationResult,
    WorkflowOptimizer,
    WorkflowReasoningModuleAdapter,
    WorkflowTrialEvaluator,
    text_digest,
)
from alphaloop.optimization.controller import (
    PromptOptimizationController,
    WorkflowOptimizationController,
    WorkflowTrialBudgetExceeded,
)

__all__ = [
    "CandidateProposal",
    "ArtifactEvaluator",
    "ExecutionCost",
    "ExecutionEvidence",
    "OptimizationResult",
    "OPTIMIZATION_INTERFACE_VERSION",
    "PromptOperator",
    "PromptPatch",
    "ReasoningModuleAdapter",
    "ReasoningModuleVersion",
    "RolePromptTarget",
    "SearchTrialFeedback",
    "PromptOptimizationController",
    "WorkflowCandidateProposal",
    "WorkflowOptimizationBudget",
    "WorkflowOptimizationController",
    "WorkflowOptimizationResult",
    "WorkflowOptimizer",
    "WorkflowReasoningModuleAdapter",
    "WorkflowTrialBudgetExceeded",
    "WorkflowTrialEvaluator",
    "text_digest",
]
