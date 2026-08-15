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

from alphaapollo.common.grader.math.equivalence import parse_number
from alphaapollo.common.grader.text import ANSWER_STATEMENT_RE, scan_boxed, strip_presentation

__all__ = [
    "declared_answer_key",
    "declared_answers_equivalent",
    "extract_declared_answer",
]


def extract_declared_answer(text: str) -> str | None:
    """Extract a deliberately declared answer without importing an eval policy.

    Recognizes common, task-agnostic answer markers. Dataset-specific scoring
    stays in the graders; a consumer only needs a stable key so traces that
    declare the same answer group together.
    """

    boxed = scan_boxed(text)
    if boxed is not None:
        return _usable_declared_answer(boxed)
    matches = tuple(ANSWER_STATEMENT_RE.finditer(text))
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


def _usable_declared_answer(value: str) -> str | None:
    stripped = value.strip()
    if not stripped:
        return None
    kind, normalized = _normalize_answer(stripped)
    if kind == "text" and not normalized:
        return None
    return stripped


def _normalize_answer(value: str) -> tuple[str, object]:
    """Reduce a declaration to a comparable key, tagged by how it compares.

    Numbers are compared as exact rationals so ``204``, ``204.0`` and
    ``\\frac{408}{2}`` group together; everything else is compared as
    case-folded text. The tag keeps the two apart, so the string "204" and a
    genuinely textual answer never collide.
    """

    normalized = strip_presentation(value).casefold()
    numeric = parse_number(normalized)
    return ("text", normalized) if numeric is None else ("number", numeric)
