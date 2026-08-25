"""Supported contracts and controller for reasoning-module optimization."""

from alphaloop.optimization.contracts import (
    OPTIMIZATION_INTERFACE_VERSION,
    CandidateProposal,
    ExecutionCost,
    ExecutionEvidence,
    OptimizationResult,
    PromptOperator,
    PromptPatch,
    ReasoningModuleAdapter,
    ReasoningModuleVersion,
    RolePromptTarget,
    text_digest,
)
from alphaloop.optimization.controller import PromptOptimizationController

__all__ = [
    "CandidateProposal",
    "ExecutionCost",
    "ExecutionEvidence",
    "OptimizationResult",
    "OPTIMIZATION_INTERFACE_VERSION",
    "PromptOperator",
    "PromptPatch",
    "ReasoningModuleAdapter",
    "ReasoningModuleVersion",
    "RolePromptTarget",
    "PromptOptimizationController",
    "text_digest",
]
