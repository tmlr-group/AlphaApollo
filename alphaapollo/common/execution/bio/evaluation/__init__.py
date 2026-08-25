"""Leak-resistant PerturbHD evaluation primitives."""

from .bundle import FinalEvaluationBundle, FinalEvaluationResult, evaluate_validation
from .ledger import (
    EvaluationBudgetExhausted,
    TestAlreadyConsumed,
    TestOnceLedger,
    ValidationBudget,
)
from .metrics import (
    AggregateMetrics,
    PerturbHDEvaluation,
    PhenotypeMetrics,
    evaluate_perturb_hd,
    evaluate_perturb_hd_details,
)
from .models import EvaluationKey, RankingRow, RankingSubmission
from .sandbox import AggregateRunner, EvaluationSandboxError, PodmanEvaluationSandbox, run_aggregate
from .validator import PodmanRankingValidator

__all__ = [
    "AggregateMetrics",
    "AggregateRunner",
    "EvaluationBudgetExhausted",
    "EvaluationKey",
    "EvaluationSandboxError",
    "FinalEvaluationBundle",
    "FinalEvaluationResult",
    "PodmanEvaluationSandbox",
    "PodmanRankingValidator",
    "PerturbHDEvaluation",
    "PhenotypeMetrics",
    "RankingRow",
    "RankingSubmission",
    "TestAlreadyConsumed",
    "TestOnceLedger",
    "ValidationBudget",
    "evaluate_perturb_hd",
    "evaluate_perturb_hd_details",
    "evaluate_validation",
    "run_aggregate",
]
