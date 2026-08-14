"""Resumable evaluation for canonical Workflow runs."""

from importlib import import_module
from typing import Any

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
