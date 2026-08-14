"""Out-of-loop evaluation for completed Workflow results."""

from importlib import import_module
from typing import Any

from alphaapollo.workflows.evaluation.evaluator import (
    EvaluationError,
    EvaluationReport,
    evaluate_results,
    load_prepared_private_rows,
    load_private_rows,
    validate_task_ids,
    write_report,
)

_LAZY_EXPORTS = {
    name: ("alphaapollo.workflows.evaluation.aime", name)
    for name in (
        "DATASETS",
        "AimeProblem",
        "check_aime_answer",
        "load_aime2024",
        "load_aime2026",
        "load_dataset",
        "normalize_integer_answer",
    )
}
_LAZY_EXPORTS.update(
    {
        name: ("alphaapollo.workflows.evaluation.harness", name)
        for name in (
            "BenchmarkOutcome",
            "BenchmarkReport",
            "FalsePositiveCertificationError",
            "ProblemResult",
            "run_aime2024",
        )
    }
)

__all__ = [
    "EvaluationError",
    "EvaluationReport",
    "evaluate_results",
    "load_private_rows",
    "load_prepared_private_rows",
    "validate_task_ids",
    "write_report",
    *_LAZY_EXPORTS,
]


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
