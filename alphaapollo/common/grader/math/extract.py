"""Find the answer a mathematical solution puts forward.

Layered most-reliable first, because each later layer is a guess:

1. the last balanced ``\\boxed{...}`` -- what the prompt asked for;
2. a ``#### 204`` line, the GSM8K convention;
3. an explicit "answer is / = / :" statement near the end;
4. a trailing line that is nothing but a small integer.

Layers 3 and 4 are confined to the conclusion of the solution so a number
mentioned mid-reasoning, or a year like 2026, is never mistaken for the result.
This exists because verbose "thinking" models often reason to the right value and
never emit a box, which would otherwise score as unscoreable rather than as
right or wrong.

Nothing here judges correctness: it reports only what the model stated.
"""

from __future__ import annotations

import re

from alphaapollo.common.grader.math.latex import normalize_latex
from alphaapollo.common.grader.text import scan_boxed, strip_presentation, tail

__all__ = ["extract_boxed_answer", "extract_final_answer"]

# How much of the conclusion the guessing layers may look at.
_TAIL_CHARS = 600
_GSM8K_RE = re.compile(r"####\s*(-?[0-9.,]+)")
# Bounded on purpose. ``text.ANSWER_STATEMENT_RE`` captures the rest of the line,
# which is right for a declared answer but wrong here: in "answer is 7 ... but
# actually the answer is 42" it matches once and swallows both, so the later and
# more likely value never wins. Capturing just the number lets the last one win.
_ANSWER_STMT_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|=|:)?\s*\$?\s*([+-]?\d{1,3})\b",
    re.IGNORECASE,
)
_ANSWER_HEADING_RE = re.compile(r"(?:final\s+answer|answer)\s*:\s*", re.IGNORECASE)
_INTEGER_TOKEN_RE = re.compile(r"(?<!\d)[+-]?\d+(?!\d)")
# A line that is nothing but a small integer, after emphasis is stripped -- the
# strongest no-box signal a model leaves.
_STANDALONE_INT_RE = re.compile(r"[+-]?\d{1,3}")


def extract_boxed_answer(text: str | None) -> str | None:
    """Return the last balanced ``\\boxed{...}`` content, normalized, or None."""

    boxed = scan_boxed(text)
    return None if boxed is None else normalize_latex(boxed).strip()


def extract_final_answer(text: str | None) -> str | None:
    """Best-effort scoreable answer from a full solution."""

    if not text:
        return None
    boxed = extract_boxed_answer(text)
    if boxed is not None:
        return boxed

    conclusion = tail(text, _TAIL_CHARS)

    gsm8k = _GSM8K_RE.findall(conclusion)
    if gsm8k:
        return gsm8k[-1].replace(",", "").replace("$", "")

    statements = list(_ANSWER_STMT_RE.finditer(conclusion))
    if statements:
        return statements[-1].group(1)

    headings = list(_ANSWER_HEADING_RE.finditer(conclusion))
    if headings:
        section = conclusion[headings[-1].end() : headings[-1].end() + 200]
        integer = _INTEGER_TOKEN_RE.search(section)
        if integer:
            return integer.group(0)

    for line in reversed(conclusion.splitlines()):
        stripped = strip_presentation(line)
        if not stripped:
            continue
        if _STANDALONE_INT_RE.fullmatch(stripped):
            return stripped
    return None
