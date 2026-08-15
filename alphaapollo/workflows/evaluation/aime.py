"""The scored task row bound by the evaluation runner.

Gold answers are not bundled with this package: they come from the private
projection of a prepared dataset built by ``alphaapollo.data_preprocess``, which
the batch runner reads through ``read_prepared``. ``AimeProblem`` is only the
in-memory shape that projection is bound to for scoring.

Answer extraction, normalization, and grading live in
``alphaapollo.common.grader`` so verification, voting, evaluation, and training
reward share one implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.common.grader import check_integer_answer, normalize_integer_answer

__all__ = [
    "AimeProblem",
    "check_aime_answer",
    "normalize_integer_answer",
]


@dataclass(frozen=True)
class AimeProblem:
    id: str
    problem: str
    gold_answer: str  # gold; kept out of the loop, used only for scoring
    year: str
    url: str
    # Declared by the prepared dataset, so scoring follows the data rather than
    # one benchmark's rules. Defaults to the integer grader for hand-built rows.
    grader_id: str = "integer_answer"


def check_aime_answer(answer: str | None, gold: str | None) -> bool | None:
    """Deprecated alias for the ``integer_answer`` grader.

    Retained so existing callers keep working; new code should dispatch on the
    prepared task's ``grader_id`` via ``alphaapollo.common.grader.grade``.
    """

    return check_integer_answer(answer, gold)
