"""Find the answer a mathematical solution puts forward.

Two decisions, in this order. First *where* to look, because a model says more
than it means:

1. if the text contains ``</think>``, only what follows the last one is
   considered -- a reasoning block is where candidate values go to be rejected,
   so a box inside it must never beat a real answer after it;
2. if that region contains a closed ``<answer>...</answer>``, only the last such
   block is considered, because the model told us exactly where its answer is.

Then *what* to look for inside that span, layered most-reliable first because
each later layer is a guess:

1. the last balanced ``\\boxed{...}`` -- what the prompt asks for by name, so it
   is the most deliberate signal a model can leave;
2. a ``#### 204`` line, the GSM8K convention;
3. a JSON object the span ends with, carrying ``final_answer`` or ``answer``;
4. an explicit "answer is / = / :" statement near the end;
5. a trailing line that is nothing but a small integer.

Layer 3 outranks 4 and 5 because a keyed JSON object is a structured declaration
while those two are guesses at prose: a solver that imitated a sibling role's
JSON contract writes its working into the same object, and its ``reasoning``
string ending "so the answer is 12" must not outvote ``"final_answer": 277``
beside it. Promoting it is safe only because the parse is strict -- see
``text.json_tail_answer`` -- where layers 4 and 5 are deliberately loose.

Layers 4 and 5 are confined to the conclusion of the span so a number mentioned
mid-reasoning, or a year like 2026, is never mistaken for the result.

The span rules and the JSON parse are marker scanning, not mathematics, so they
live in ``grader.text`` with the boxed scan; this module only decides the order
they are applied in and how a match becomes a mathematical value.

Nothing here judges correctness: it reports only what the model stated.
"""

from __future__ import annotations

import re

from alphacore.text import (
    BOXED_MARKER,
    after_thinking,
    answer_block,
    json_tail_answer,
    scan_boxed,
    strip_presentation,
    tail,
)

from alphaapollo.domains.math.answers.latex import normalize_latex

__all__ = ["extract_boxed_answer", "extract_final_answer"]

# How much of the conclusion the guessing layers may look at.
_TAIL_CHARS = 600
_GSM8K_RE = re.compile(r"####\s*(-?[0-9.,]+)")
# Bounded on purpose. ``text.ANSWER_STATEMENT_RE`` captures the rest of the line,
# which is right for a declared answer but wrong here: in "answer is 7 ... but
# actually the answer is 42" it matches once and swallows both, so the later and
# more likely value never wins. Locating the last declaration marker and then
# parsing only the full candidate value immediately after it lets the last
# declaration win without truncating decimals or infix expressions like "42.5",
# "42/2", or "42-1" to their leading integer prefix.
_ANSWER_DECLARATION_RE = re.compile(
    r"\b(?:final\s+answer|answer)\b[*`]*\s*(?:is\b\s*[:=]?|[:=])"
    r"|\bfinal\s+answer\b[*`]*\s+(?=[$*`'\"(\\]*[+-]?(?:\d|\.\d))",
    re.IGNORECASE,
)
_NUMBER_ATOM = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_INFIX_OP = r"(?:\*\*|[+\-*/^×÷−]|\\(?:times|div|cdot)\b)"
_NUMERIC_EXPR_RE = re.compile(
    rf"{_NUMBER_ATOM}(?:[ \t]*{_INFIX_OP}[ \t]*{_NUMBER_ATOM})*"
)
_LEADING_WRAP_CHARS = "$*`'\""
_TRAILING_WRAP_CHARS = "$`'\""
_SENTENCE_PUNCT = ".,;:!?"
_CONTINUATION_OP_RE = re.compile(
    r"^(?:\*\*|[+*/^×÷−%]|\\(?:times|div|cdot)\b"
    r"|-(?=[ \t]*(?:[+-]?(?:\d|\.\d)|[(\\]|[A-Za-z](?=$|[\r\n.,;:!?+\-*/^)]))))"
)
# A line that is nothing but a small integer, after emphasis is stripped -- the
# strongest no-box signal a model leaves.
_STANDALONE_INT_RE = re.compile(r"[+-]?\d{1,3}")


def extract_boxed_answer(text: str | None) -> str | None:
    """Return the last balanced ``\\boxed{...}`` content, normalized, or None.

    Unscoped on purpose: this reports what the text contains. Deciding which part
    of a response is allowed to hold the answer is ``extract_final_answer``'s
    job, and callers that want the raw marker still get it.
    """

    boxed = scan_boxed(text)
    return None if boxed is None else normalize_latex(boxed).strip()


def extract_final_answer(text: str | None) -> str | None:
    """Best-effort scoreable answer from a full solution.

    Narrows to the span the model actually stands behind -- after the last
    ``</think>``, then inside the last ``<answer>`` block if there is one -- and
    applies the layered search there. An ``<answer>`` block that holds nothing
    scoreable yields None rather than a value from the surrounding text: the
    model pointed at the block, and second-guessing it would score a number it
    chose not to put forward.
    """

    if not text:
        return None
    visible = after_thinking(text)
    block = answer_block(visible)
    return _search_span(visible if block is None else block)


def _search_span(span: str) -> str | None:
    """Apply the layered search to the region that may hold the answer."""

    boxed = extract_boxed_answer(span)
    if boxed is not None:
        return boxed

    conclusion = tail(span, _TAIL_CHARS)

    gsm8k = _GSM8K_RE.findall(conclusion)
    if gsm8k:
        return gsm8k[-1].replace(",", "").replace("$", "")

    # Ahead of the prose layers: a keyed object is a declaration, and the working
    # a solver writes into the same object must not outvote the key it declared.
    declared = _from_json_tail(span)
    if declared is not None:
        return declared

    declarations = list(_ANSWER_DECLARATION_RE.finditer(conclusion))
    if declarations:
        # Once the conclusion makes an explicit answer declaration, the last
        # declaration is authoritative: never fall back to an earlier integer or
        # standalone line when it states a non-integer or unparseable value.
        return _extract_declared_candidate(conclusion[declarations[-1].end() :])

    for line in reversed(conclusion.splitlines()):
        stripped = strip_presentation(line)
        if not stripped:
            continue
        if _STANDALONE_INT_RE.fullmatch(stripped):
            return stripped

    return None


def _strip_closing_wrappers(text: str) -> str:
    """Strip closing presentation/math delimiters without eating infix ``*``."""

    current = text
    while True:
        previous = current
        if current.startswith(r"\)") or current.startswith(r"\]"):
            current = current[2:]
        elif current and current[0] in _TRAILING_WRAP_CHARS:
            current = current[1:]
        elif current.startswith("*"):
            stars_end = len(current) - len(current.lstrip("*"))
            after_stars = current[stars_end:]
            if not after_stars or after_stars[0] in " \t\r\n.,;:!?)]}$`'\"":
                current = after_stars
        if current == previous:
            return current


def _is_clean_candidate_boundary(rest: str) -> bool:
    """Return True when ``rest`` cleanly terminates a candidate rather than continuing it."""

    if not rest:
        return True
    first = rest[0]
    if first in "\r\n":
        return True
    if first in ")]}":
        after_close = rest[1:]
        if not after_close or after_close[0] in " \t\r\n.,;:!?)]}":
            return _CONTINUATION_OP_RE.match(after_close.lstrip(" \t")) is None
        return False
    if first in _SENTENCE_PUNCT:
        after_punct = rest.lstrip(_SENTENCE_PUNCT)
        if not after_punct:
            return True
        return after_punct[0] in " \t\r\n)]}$*`'\"" or after_punct.startswith((r"\)", r"\]"))
    if first in " \t":
        next_token = rest.lstrip(" \t")
        if not next_token or next_token[0] in "\r\n":
            return True
        return _CONTINUATION_OP_RE.match(next_token) is None
    return False


def _extract_declared_candidate(text: str) -> str | None:
    """Extract the full numeric/expression value right after a declaration marker."""

    current = text
    opened_paren = False
    while True:
        previous = current
        current = current.lstrip()
        if current.startswith(r"\(") or current.startswith(r"\["):
            current = current[2:]
        elif current and current[0] in _LEADING_WRAP_CHARS:
            current = current[1:]
        elif not opened_paren and current.startswith("("):
            opened_paren = True
            current = current[1:]
        if current == previous:
            break

    match = _NUMERIC_EXPR_RE.match(current)
    if match is None:
        return None

    candidate = match.group(0)
    rest = _strip_closing_wrappers(current[match.end() :])

    if opened_paren:
        rest_no_ws = rest.lstrip(" \t")
        if not rest_no_ws.startswith(")"):
            return None
        rest = _strip_closing_wrappers(rest_no_ws[1:])

    if not _is_clean_candidate_boundary(rest):
        return None
    return candidate


def _from_json_tail(span: str) -> str | None:
    """Read the answer out of a JSON object the span ends with, or None.

    The model imitated a JSON contract it saw in its context rather than writing
    a conclusion; the key it filled in is still a declaration. The value is prose
    to us, so a boxed value inside it is unwrapped and presentation is stripped,
    exactly as the earlier layers do.
    """

    declared = json_tail_answer(span)
    if declared is None:
        return None
    if BOXED_MARKER in declared:
        boxed = extract_boxed_answer(declared)
        if boxed is not None:
            return boxed
    return strip_presentation(declared) or None
