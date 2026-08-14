"""Closed registry of deterministic graders for prepared datasets."""

from __future__ import annotations

import re
from collections.abc import Mapping

from alphaapollo.workflows.evaluation.answers import extract_final_answer

__all__ = ["GraderError", "extract_final_answer", "grade_answer"]


class GraderError(ValueError):
    """A grading record or candidate answer is unsupported."""


_INTEGER = re.compile(r"[+-]?\d+(?:\.0+)?")


def _integer(value: str | None) -> int | None:
    if value is None:
        return None
    normalized = value.strip()
    if len(normalized) >= 2 and normalized[0] == "$" and normalized[-1] == "$":
        normalized = normalized[1:-1].strip()
    if not _INTEGER.fullmatch(normalized):
        return None
    return int(normalized.split(".", 1)[0])


def grade_answer(
    *,
    grader_id: str,
    candidate: str | None,
    reference: str,
    answer_space: Mapping[str, object],
) -> bool | None:
    """Return correctness, or ``None`` when the candidate is unscoreable."""

    if grader_id != "integer_answer":
        raise GraderError(f"unknown grader_id {grader_id!r}")
    if answer_space.get("kind") != "integer":
        raise GraderError("integer_answer requires answer_space.kind='integer'")
    lower = answer_space.get("min")
    upper = answer_space.get("max")
    if isinstance(lower, bool) or not isinstance(lower, int):
        raise GraderError("integer answer_space.min must be an int")
    if isinstance(upper, bool) or not isinstance(upper, int) or upper < lower:
        raise GraderError("integer answer_space.max must be an int no smaller than min")
    expected = _integer(reference)
    if expected is None or not lower <= expected <= upper:
        raise GraderError("reference answer is invalid for its declared answer_space")
    observed = _integer(candidate)
    if observed is None or not lower <= observed <= upper:
        return None
    return observed == expected
