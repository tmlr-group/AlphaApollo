"""Import-light Reasoning evaluation surface.

Dataset helpers and the execution harness remain evaluation-owned, but importing
the package must not initialize model providers, tools, or platform-specific
sandboxes.  Concrete exports therefore load only when requested.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    name: ("alphaapollo.reasoning.eval.aime", name)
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
_EXPORTS.update(
    {
        name: ("alphaapollo.reasoning.eval.harness", name)
        for name in (
            "BenchmarkOutcome",
            "BenchmarkReport",
            "FalsePositiveCertificationError",
            "ProblemResult",
            "run_aime2024",
        )
    }
)

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
