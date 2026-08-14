"""Closed registry of deterministic graders for prepared datasets."""

from __future__ import annotations

import re
from collections.abc import Mapping

__all__ = ["GraderError", "extract_final_answer", "grade_answer"]


class GraderError(ValueError):
    """A grading record or candidate answer is unsupported."""


_BOXED = "\\boxed{"
_ANSWER = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\s*([+-]?\d+)\b",
    re.IGNORECASE,
)
_STANDALONE_INTEGER = re.compile(r"[+-]?\d+")
_INTEGER = re.compile(r"[+-]?\d+(?:\.0+)?")
_ANSWER_HEADING = re.compile(r"(?:final\s+answer|answer)\s*:\s*", re.IGNORECASE)
_INTEGER_TOKEN = re.compile(r"(?<!\d)[+-]?\d+(?!\d)")


def _boxed(text: str) -> str | None:
    start = text.rfind(_BOXED)
    if start < 0:
        return None
    depth = 1
    chars: list[str] = []
    for char in text[start + len(_BOXED) :]:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars).strip()
        chars.append(char)
    return None


def extract_final_answer(text: str | None) -> str | None:
    """Extract the last explicit final answer without searching arbitrary prose."""

    if not text:
        return None
    boxed = _boxed(text)
    if boxed is not None:
        return boxed
    tail = text[-600:]
    statements = list(_ANSWER.finditer(tail))
    if statements:
        return statements[-1].group(1)
    headings = list(_ANSWER_HEADING.finditer(tail))
    if headings:
        # Models often render a short conclusion below an ``Answer:`` heading,
        # e.g. ``Answer:\nThe result is **204** minutes``. Search only that
        # bounded answer section rather than arbitrary reasoning prose.
        section = tail[headings[-1].end() : headings[-1].end() + 200]
        match = _INTEGER_TOKEN.search(section)
        if match:
            return match.group(0)
    for line in reversed(tail.splitlines()):
        candidate = line.strip().strip("$*` ").rstrip(".").strip()
        if _STANDALONE_INTEGER.fullmatch(candidate):
            return candidate
    return None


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
