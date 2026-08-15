"""Resumable evaluation for canonical Workflow runs."""

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    name: ("alphaapollo.workflows.evaluation.aime", name)
    for name in (
        "AimeProblem",
        "check_aime_answer",
        "normalize_integer_answer",
    )
}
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
