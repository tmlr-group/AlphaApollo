"""Evaluation-owned final-answer extraction from a full solution.

The candidate carries the solver's **full solution** in ``answer_text`` so the
verifier can audit the reasoning line by line (per D-06). The checkable final answer
is derived from that solution on demand -- here -- at the points that consume "the
answer": the eval scorer, the packaged workflow result, and a
certifying verifier's recompute. Keeping one extractor means those consumers agree.

``extract_boxed_answer`` returns the last balanced ``\\boxed{...}`` content, normalized
(one layer of common LaTeX wrappers / ``$...$`` stripped), or ``None`` when there is no
closed box. A ``None`` means "no boxed final answer to score", not an error.

``extract_final_answer`` is the more forgiving surface used when a run finishes
without a box: it tries, most-reliable first, the last ``\\boxed{...}``, then an
explicit "answer is / = / :" statement in the tail, then a trailing standalone
integer line. It returns a short candidate string (never the whole prose), or
``None``. It only surfaces what the model *put forward*; it does not judge
correctness. This exists because verbose "thinking" models frequently reason to
the right number but never emit a box, which would otherwise be scored as
unscoreable rather than right-or-wrong.

``normalize_final_answer`` / ``answers_equivalent`` are the deterministic
comparison layer built on the same extraction conventions (used by consensus
voting): normalization strips presentation noise -- markdown emphasis and
backticks, ``$...$``, one layer of LaTeX wrappers, "answer is / = / :"
prefixes, surrounding punctuation/whitespace -- and case-folds; equivalence
additionally treats numerically equal forms (``204``, ``204.0``,
``\\frac{408}{2}``) as the same answer via exact rational comparison. ``None``
or empty-after-strip is never equivalent to anything, including itself.
"""

from __future__ import annotations

import re
from fractions import Fraction

__all__ = [
    "answers_equivalent",
    "extract_boxed_answer",
    "extract_final_answer",
    "normalize_final_answer",
]

_BOXED_MARKER = "\\boxed{"
_LATEX_WRAPPERS = ("\\text", "\\mathrm", "\\mathbf", "\\mathit")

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


# ---- deterministic normalization / equivalence (consensus-voting layer) ----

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
