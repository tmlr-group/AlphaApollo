"""Extract a checkable final answer from a full model solution.

Candidates carry the solver's **full solution** so a verifier can audit the
reasoning line by line. The checkable answer is derived from that solution on
demand -- here -- wherever a consumer needs "the answer": the scorer, the
packaged workflow result, and a certifying verifier's recompute. One extractor
means those consumers agree.

``extract_boxed_answer`` returns the last balanced ``\\boxed{...}`` content,
normalized (one layer of common LaTeX wrappers / ``$...$`` stripped), or
``None`` when there is no closed box. ``None`` means "no boxed final answer to
score", not an error.

``extract_final_answer`` is the more forgiving surface used when a run finishes
without a box: most-reliable first, the last ``\\boxed{...}``, then an explicit
"answer is / = / :" statement in the tail, then a trailing standalone integer
line. It returns a short candidate string (never the whole prose), or ``None``.
It only surfaces what the model *put forward*; it does not judge correctness.
This exists because verbose "thinking" models frequently reason to the right
number but never emit a box, which would otherwise score as unscoreable rather
than right-or-wrong.

The tail-and-small-integer fallbacks are tuned for integer-answer benchmarks.
Consensus voting uses its own marker set in ``declared`` and the two are
deliberately not merged; unifying them would change voting behaviour.
"""

from __future__ import annotations

import re

from alphaapollo.common.grader.equivalence import _normalize_latex

__all__ = [
    "extract_boxed_answer",
    "extract_final_answer",
]

_BOXED_MARKER = "\\boxed{"

# Only the conclusion of a solution is searched for a fallback answer, so a number
# mentioned mid-reasoning is never mistaken for the final result.
_TAIL_CHARS = 600
# "the final answer is 204", "answer = 204", "answer: 204"; the last match wins.
_ANSWER_STMT_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*\$?\s*([+-]?\d{1,3})\b",
    re.IGNORECASE,
)
_ANSWER_HEADING_RE = re.compile(r"(?:final\s+answer|answer)\s*:\s*", re.IGNORECASE)
_INTEGER_TOKEN_RE = re.compile(r"(?<!\d)[+-]?\d+(?!\d)")
# A line that is nothing but an integer (after $...$ / **...** / trailing period
# are stripped) -- the strongest no-box signal a model leaves.
_STANDALONE_INT_RE = re.compile(r"[+-]?\d{1,3}")
_EMPHASIS_CHARS = "$*` "


def extract_boxed_answer(text: str | None) -> str | None:
    """Return the last balanced ``\\boxed{...}`` content, normalized, or None.

    A balanced-brace scan (not a flat regex) so nested LaTeX like
    ``\\boxed{\\text{204}}`` or ``\\boxed{\\frac{408}{2}}`` is captured whole. An
    unclosed box returns None rather than a truncated fragment.
    """

    if not text:
        return None
    start = text.rfind(_BOXED_MARKER)
    if start == -1:
        return None
    i = start + len(_BOXED_MARKER)
    depth = 1
    chars: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return _normalize_latex("".join(chars)).strip()
        chars.append(ch)
        i += 1
    return None  # unclosed \boxed{


def _strip_emphasis(line: str) -> str:
    """Strip surrounding math/emphasis delimiters and a trailing period."""

    return line.strip().strip(_EMPHASIS_CHARS).rstrip(".").strip(_EMPHASIS_CHARS).strip()


def extract_final_answer(text: str | None) -> str | None:
    """Best-effort scoreable answer from a full solution (boxed, else fallbacks).

    Layered, most-reliable first: (1) the last balanced ``\\boxed{...}``;
    (2) an explicit "answer is / = / :" statement in the tail; (3) a trailing
    line that is nothing but an integer. Returns a short candidate string or
    ``None``. Fallbacks are confined to the last ``_TAIL_CHARS`` and to 1-3 digit
    integers (the AIME answer range) so a number mentioned mid-reasoning, or a
    year like 2026, is never mistaken for the final answer.
    """

    if not text:
        return None
    boxed = extract_boxed_answer(text)
    if boxed is not None:
        return boxed
    tail = text[-_TAIL_CHARS:]
    matches = list(_ANSWER_STMT_RE.finditer(tail))
    if matches:
        return matches[-1].group(1)
    headings = list(_ANSWER_HEADING_RE.finditer(tail))
    if headings:
        section = tail[headings[-1].end() : headings[-1].end() + 200]
        match = _INTEGER_TOKEN_RE.search(section)
        if match:
            return match.group(0)
    for line in reversed(tail.splitlines()):
        stripped = _strip_emphasis(line)
        if not stripped:
            continue
        if _STANDALONE_INT_RE.fullmatch(stripped):
            return stripped
    return None
