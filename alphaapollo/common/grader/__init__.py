"""Answer extraction, equivalence, and grader dispatch shared by all consumers.

The split is by domain, not by pipeline stage:

* ``base`` is the contract -- a verdict type and the grader shape.
* ``registry`` dispatches a prepared task's ``grader_id`` to its grader.
* ``text`` is domain-free: find the answer marker, strip presentation. Nothing
  here knows what an answer means.
* ``declared`` is the consensus layer's extractor, kept separate from the math
  one on purpose; see its module docstring.
* ``math/`` owns everything that needs to know an answer is a number or an
  expression: LaTeX normalization, extraction, equivalence, and the graders.
* ``bio/`` owns complete-ranking contracts, aggregate metrics, and protected
  evaluator isolation. It is deliberately not forced through the single-answer
  ``Grader`` protocol.

A grader owns both halves of its domain, extraction and comparison, so callers
dispatch on ``grader_id`` instead of encoding one benchmark's rules.

This package carries no product-line dependency, so reasoning verification,
workflow voting, workflow evaluation, and training reward can all reach it.
"""

from alphaapollo.common.grader.base import Grader, Verdict
from alphaapollo.common.grader.declared import (
    declared_answer_key,
    declared_answers_equivalent,
    extract_declared_answer,
)
from alphaapollo.common.grader.math.equivalence import answers_equivalent, normalize_final_answer
from alphaapollo.common.grader.math.extract import extract_boxed_answer, extract_final_answer
from alphaapollo.common.grader.text import scan_boxed, strip_presentation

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

    if name in {"check_integer_answer", "normalize_integer_answer"}:
        module = "alphaapollo.common.grader.math.integer"
    elif name == "check_exact_match":
        module = "alphaapollo.common.grader.exact"
    elif name in {
        "available_graders",
        "get_grader",
        "grade",
        "register_grader",
        "require_offline_grader",
    }:
        module = "alphaapollo.common.grader.registry"
    else:
        raise AttributeError(name)
    return getattr(import_module(module), name)
