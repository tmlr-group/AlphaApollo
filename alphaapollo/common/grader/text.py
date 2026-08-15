"""Domain-free text handling shared by every grader.

Nothing here interprets what an answer *means*: it scans for the marker a model
was asked to use, and strips presentation so two spellings of the same string
compare equal. Anything that needs to know the answer is a number, an
expression, or a set belongs in a domain package under this one.
"""

from __future__ import annotations

import re

__all__ = [
    "ANSWER_PREFIX_RE",
    "ANSWER_STATEMENT_RE",
    "scan_boxed",
    "strip_presentation",
    "tail",
]

BOXED_MARKER = "\\boxed{"
# The answer marker every prompt in this repository asks for. Scanning it is
# bracket matching, not mathematics, so it lives here; understanding what is
# inside the braces is the domain's job.
_EMPHASIS_EDGE_CHARS = "$*`'\" \t\r\n"
_TRAILING_PUNCT = ".,;:!?"
# "the final answer is 204", "answer = 204", "Answer: 204" -- as a leading
# wrapper on an already-extracted value.
ANSWER_PREFIX_RE = re.compile(r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*", re.IGNORECASE)
# The same phrases used to *find* a value inside prose.
ANSWER_STATEMENT_RE = re.compile(
    r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*([^\r\n]+)"
    r"|(?:最终答案|答案)\s*(?:是|=|:|：)\s*([^\r\n]+)",
    re.IGNORECASE,
)


def scan_boxed(text: str | None) -> str | None:
    """Return the content of the last balanced ``\\boxed{...}``, or None.

    A brace-matching scan rather than a regex, so nested markup such as
    ``\\boxed{\\frac{408}{2}}`` comes back whole. An unclosed box returns None
    instead of a truncated fragment: a partial answer is worse than none, since
    it would be scored as a real one.
    """

    if not text:
        return None
    start = text.rfind(BOXED_MARKER)
    if start < 0:
        return None
    depth = 1
    chars: list[str] = []
    for char in text[start + len(BOXED_MARKER) :]:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars)
        chars.append(char)
    return None


def strip_presentation(value: str) -> str:
    """Remove markdown emphasis, quoting, and trailing sentence punctuation.

    Punctuation is stripped only at the tail (``"yes."``) and never inside a
    value (``"0.5"``), and the two passes repeat until stable so ``**204.**``
    reduces the same way regardless of nesting order.
    """

    current = value.strip()
    while True:
        previous = current
        current = current.strip(_EMPHASIS_EDGE_CHARS)
        current = current.rstrip(_TRAILING_PUNCT)
        current = current.strip()
        if current == previous:
            return current


def tail(text: str, characters: int) -> str:
    """Return the last ``characters`` of a solution.

    Fallback extraction is confined to the conclusion so a number mentioned
    mid-reasoning is never mistaken for the final result.
    """

    return text[-characters:] if characters > 0 else ""
