"""Graders for mathematical answers.

``MathExpressionGrader`` is intentionally absent from these re-exports: importing
it pulls in the optional ``sympy`` dependency, which an integer-answer benchmark
should never have to install. Reach it through the registry (``get_grader
("math_expression")``) or import ``.symbolic`` directly.
"""

from alphaapollo.domains.math.answers.equivalence import (
    answers_equivalent,
    normalize_final_answer,
    numerically_equal,
    parse_number,
)
from alphaapollo.domains.math.answers.extract import extract_boxed_answer, extract_final_answer
from alphaapollo.domains.math.answers.latex import normalize_latex, strip_string

__all__ = [
    "IntegerAnswerGrader",
    "answers_equivalent",
    "check_integer_answer",
    "extract_boxed_answer",
    "extract_final_answer",
    "normalize_final_answer",
    "normalize_integer_answer",
    "normalize_latex",
    "numerically_equal",
    "parse_number",
    "strip_string",
]


def __getattr__(name: str):
    if name in {"IntegerAnswerGrader", "check_integer_answer", "normalize_integer_answer"}:
        from alphaapollo.integrations.diana.grading.math import integer

        return getattr(integer, name)
    raise AttributeError(name)
