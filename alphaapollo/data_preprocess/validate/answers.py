"""Declared answer spaces and their build-time check.

Two related but distinct concepts:

* ``answer_type`` (on ``PrivateGroundTruth``) describes how the *reference answer* is
  represented, so a scorer knows what it holds.
* ``answer_space`` (on ``GradingSpec``) describes the domain a *candidate* answer must
  fall in, and the constraints grading applies.

They stay separate because a source can ship one representation while accepting several
equivalent forms. They still have to be compatible: an integer reference answer cannot
live in a space that only admits a fixed set of strings.

This validates a *curated gold answer*, not model output. Model output never reaches
preprocessing, so parsing here is strict on purpose. The point is that the space is
declared once per source instead of being implied by whatever regex a consumer's scorer
happens to use.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["ANSWER_SPACE_KINDS", "ANSWER_TYPES", "check_answer_space", "check_answer_type"]

ANSWER_SPACE_KINDS = frozenset({"integer", "string", "choice"})
ANSWER_TYPES = frozenset({"integer", "expression", "text", "choice"})

# Which reference representations can live in which candidate space.
_COMPATIBLE: dict[str, frozenset[str]] = {
    "integer": frozenset({"integer", "string"}),
    "expression": frozenset({"string"}),
    "text": frozenset({"string"}),
    "choice": frozenset({"choice", "string"}),
}


def check_answer_type(answer_type: str, spec: Mapping[str, Any]) -> str | None:
    """Return an error message, or None when the declared pair can both hold."""

    if answer_type not in ANSWER_TYPES:
        return f"unknown answer_type {answer_type!r}; supported: {sorted(ANSWER_TYPES)}"
    kind = spec.get("kind")
    if kind not in ANSWER_SPACE_KINDS:
        return f"unknown answer_space kind {kind!r}; supported: {sorted(ANSWER_SPACE_KINDS)}"
    if kind not in _COMPATIBLE[answer_type]:
        return (
            f"answer_type {answer_type!r} cannot be graded in a {kind!r} answer_space; "
            f"compatible kinds: {sorted(_COMPATIBLE[answer_type])}"
        )
    return None


def check_answer_space(answer: str, spec: Mapping[str, Any]) -> str | None:
    """Return an error message, or None when ``answer`` is inside the declared space."""

    kind = spec.get("kind")
    if kind not in ANSWER_SPACE_KINDS:
        return f"unknown answer_space kind {kind!r}; supported: {sorted(ANSWER_SPACE_KINDS)}"

    if kind == "integer":
        try:
            value = int(answer.strip())
        except ValueError:
            return f"answer {answer!r} is not an integer"
        low, high = spec.get("min"), spec.get("max")
        if low is not None and value < low:
            return f"answer {value} below declared min {low}"
        if high is not None and value > high:
            return f"answer {value} above declared max {high}"
        return None

    if kind == "choice":
        options = spec.get("options")
        if not isinstance(options, list) or not options:
            return "choice answer_space needs a non-empty 'options' list"
        if answer not in options:
            return f"answer {answer!r} is not one of the declared options"
        return None

    if not answer.strip():
        return "answer is empty"
    return None
