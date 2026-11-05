"""Online answer policies and compatibility access to Diana formal graders.

Declared-answer consensus and online Math equality remain Apollo policies.
Formal grading, protected Bio evaluation and registry ownership belong to
Diana and are loaded only when requested. Text scanning is shared through Core.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from alphaapollo.integrations.diana.grading.base import Grader, Verdict
from alphaapollo.domains.math.answers.equivalence import answers_equivalent, normalize_final_answer
from alphaapollo.domains.math.answers.extract import extract_boxed_answer, extract_final_answer
from alphaapollo.reasoning.verification.answers.declared import (
    declared_answer_key,
    declared_answers_equivalent,
    extract_declared_answer,
)
from alphaapollo.reasoning.verification.answers.text import scan_boxed, strip_presentation

__all__ = [
    "Grader",
    "Verdict",
    "answers_equivalent",
    "available_graders",
    "check_integer_answer",
    "check_exact_match",
    "declared_answer_key",
    "declared_answers_equivalent",
    "extract_boxed_answer",
    "extract_declared_answer",
    "extract_final_answer",
    "get_grader",
    "grade",
    "normalize_final_answer",
    "normalize_integer_answer",
    "register_grader",
    "require_offline_grader",
    "scan_boxed",
    "strip_presentation",
]


def __getattr__(name: str):
    # Formal scoring is optional for ordinary execution and online consensus.
    from importlib import import_module

    if name in {"Grader", "Verdict"}:
        module = "alphaapollo.integrations.diana.grading.base"
    elif name in {"check_integer_answer", "normalize_integer_answer"}:
        module = "alphaapollo.integrations.diana.grading.math.integer"
    elif name == "check_exact_match":
        module = "alphaapollo.integrations.diana.grading.exact"
    elif name in {
        "available_graders",
        "get_grader",
        "grade",
        "register_grader",
        "require_offline_grader",
    }:
        module = "alphaapollo.integrations.diana.grading.registry"
    else:
        raise AttributeError(name)
    return getattr(import_module(module), name)
