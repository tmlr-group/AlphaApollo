"""Task-agnostic extraction of a deliberately declared answer, for voting.

This is the consensus layer's key function: independent reasoning traces that
explicitly declare the same answer must vote together. It recognizes common
answer markers in English and Chinese and compares with exact rational
semantics, so ``204``, ``204.0`` and ``\\frac{408}{2}`` collapse to one vote.

It is deliberately *not* the same extractor as ``grader.extract``. That one is
tuned for integer-answer benchmarks: it confines its no-box fallbacks to the
tail of the solution and to one-to-three-digit integers, which is right for
scoring AIME and wrong for a general vote key. Merging the two would silently
change how branches are grouped, so they stay separate until that behavioural
change is chosen deliberately.
"""

from __future__ import annotations

import re
from fractions import Fraction

__all__ = [
    "declared_answer_key",
    "declared_answers_equivalent",
    "extract_declared_answer",
]

_ANSWER_LINE = re.compile(
    r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*([^\r\n]+)"
    r"|(?:最终答案|答案)\s*(?:是|=|:|：)\s*([^\r\n]+)",
    re.IGNORECASE,
)
_SIMPLE_FRACTION = re.compile(r"\\[dt]?frac\{([+-]?\d+)\}\{([+-]?\d+)\}")


def extract_declared_answer(text: str) -> str | None:
    """Extract a deliberately declared answer without importing an eval policy.

    Recognizes common, task-agnostic answer markers. Dataset-specific scoring
    stays in the graders; a consumer only needs a stable key so traces that
    declare the same answer group together.
    """

    boxed = _last_boxed(text)
    if boxed is not None:
        return _usable_declared_answer(boxed)
    matches = tuple(_ANSWER_LINE.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    answer = match.group(1) or match.group(2)
    return _usable_declared_answer(answer)


def declared_answers_equivalent(left: str | None, right: str | None) -> bool:
    """Compare two explicit answer values with the reducer's exact semantics."""

    if left is None or right is None:
        return False
    usable_left = _usable_declared_answer(left)
    usable_right = _usable_declared_answer(right)
    return (
        usable_left is not None
        and usable_right is not None
        and _normalize_answer(usable_left) == _normalize_answer(usable_right)
    )


def declared_answer_key(value: str) -> tuple[str, object]:
    """Return the grouping key two equivalent declarations must share.

    Exposed because voting groups branches by this key rather than by calling
    ``declared_answers_equivalent`` pairwise; both must agree, so they are one
    implementation.
    """

    return _normalize_answer(value)


def _last_boxed(text: str) -> str | None:
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    depth = 1
    value: list[str] = []
    for char in text[start + len(marker) :]:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(value)
        value.append(char)
    return None


def _usable_declared_answer(value: str) -> str | None:
    stripped = value.strip()
    if not stripped:
        return None
    kind, normalized = _normalize_answer(stripped)
    if kind == "text" and not normalized:
        return None
    return stripped


def _normalize_answer(value: str) -> tuple[str, object]:
    normalized = value.strip().strip("$*` ").rstrip(".,;:!?").strip().casefold()
    fraction = _SIMPLE_FRACTION.fullmatch(normalized)
    try:
        numeric = (
            Fraction(int(fraction.group(1)), int(fraction.group(2)))
            if fraction is not None
            else Fraction(normalized)
        )
    except (ValueError, ZeroDivisionError):
        return ("text", normalized)
    return ("number", numeric)
