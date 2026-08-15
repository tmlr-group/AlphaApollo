"""Deterministic normalization and equivalence for extracted answers.

Normalization strips presentation noise -- markdown emphasis and backticks,
``$...$``, one layer of LaTeX wrappers, "answer is / = / :" prefixes, and
surrounding punctuation/whitespace -- then case-folds. Equivalence additionally
treats numerically equal forms (``204``, ``204.0``, ``\\frac{408}{2}``) as the
same answer via exact rational comparison, never floating point.

``None`` or empty-after-strip is never equivalent to anything, including itself:
an unscoreable answer must not silently agree with another unscoreable one.
"""

from __future__ import annotations

import re
from fractions import Fraction

__all__ = [
    "answers_equivalent",
    "normalize_final_answer",
]

_LATEX_WRAPPERS = ("\\text", "\\mathrm", "\\mathbf", "\\mathit")


def _normalize_latex(value: str) -> str:
    """Unwrap one layer of common LaTeX answer wrappers and math delimiters."""

    v = value.strip()
    for wrapper in _LATEX_WRAPPERS:
        if v.startswith(wrapper + "{") and v.endswith("}"):
            v = v[len(wrapper) + 1 : -1].strip()
            break
    if len(v) >= 2 and v[0] == "$" and v[-1] == "$":
        v = v[1:-1].strip()
    return v


# "the final answer is 204" / "answer = 204" / "Answer: 204" prefix wrappers.
_ANSWER_PREFIX_RE = re.compile(r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*")
# Characters that are presentation, never content, at either edge of an answer.
_NOISE_EDGE_CHARS = "$*`'\" \t\r\n"
# Sentence punctuation is noise only at the tail ('yes.'), never inside ('0.5').
_TRAILING_PUNCT = ".,;:!?"
# A whole-string simple fraction with integer parts: \frac{408}{2}, \dfrac, \tfrac.
_FRAC_RE = re.compile(r"\\[dt]?frac\{([+-]?\d+)\}\{([+-]?\d+)\}")


def normalize_final_answer(text: str | None) -> str | None:
    """Normalize a final-answer string for comparison: strip markdown/LaTeX noise
    ($...$, \\text{}, backticks, bold), answer-prefix wrappers, surrounding
    punctuation/whitespace, case-fold. Returns None for None/empty-after-strip.

    Case-fold happens first so wrappers like ``\\Text{...}`` are still peeled;
    stripping then runs to a fixed point, which makes the function idempotent.
    """

    if text is None:
        return None
    v = text.casefold()
    while True:
        prev = v
        v = v.strip(_NOISE_EDGE_CHARS)
        v = _ANSWER_PREFIX_RE.sub("", v)
        v = _normalize_latex(v)
        v = v.rstrip(_TRAILING_PUNCT)
        if v == prev:
            break
    return v or None


def _as_fraction(value: str) -> Fraction | None:
    """Exact rational value of a normalized answer, or None if non-numeric.

    Covers ints (leading zeros included), decimal floats parsed exactly as
    rationals (so ``204.0`` equals ``204`` and ``0.5`` equals 1/2 without any
    float rounding), and simple ``\\frac{a}{b}`` with integer a, b.
    """

    frac = _FRAC_RE.fullmatch(value)
    if frac:
        try:
            return Fraction(int(frac.group(1)), int(frac.group(2)))
        except ZeroDivisionError:
            return None
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def answers_equivalent(a: str | None, b: str | None) -> bool:
    """True iff two answers are equivalent after normalization, including numeric
    equivalence: '204' == '204.0' == '\\frac{408}{2}' == '$204$'. None is never
    equivalent to anything (including None)."""

    na = normalize_final_answer(a)
    nb = normalize_final_answer(b)
    if na is None or nb is None:
        return False
    if na == nb:
        return True
    fa = _as_fraction(na)
    fb = _as_fraction(nb)
    return fa is not None and fb is not None and fa == fb
