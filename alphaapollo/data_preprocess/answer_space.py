"""Declared answer spaces and their build-time check.

This validates a *curated gold answer* against the space the source declares. It is
not answer extraction: model output never reaches preprocessing, so parsing here is
strict on purpose. The point is that the space is declared once per source instead of
being implied by whatever regex a consumer's scorer happens to use.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["ANSWER_SPACE_KINDS", "check_answer_space"]

ANSWER_SPACE_KINDS = frozenset({"integer", "string", "choice"})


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
