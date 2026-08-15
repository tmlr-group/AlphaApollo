"""AIME adapters: private-gold record type + deterministic answer checker.

An "environment" in this codebase is a dataset/problem adapter plus a deterministic
checker. These are the AIME ones.

Gold answers are **not** bundled with this package. They come from the private
projection of a prepared dataset built by ``alphaapollo.data_preprocess``, which
the batch runner reads through ``read_prepared``. ``AimeProblem`` is only the
in-memory shape that projection is bound to for scoring.

``check_aime_answer`` is the out-of-loop scorer: AIME answers are integers in
[0, 999], so it normalizes both sides to an int before comparing. It is used to
score a candidate against the gold **outside** the loop; a certifying verifier
(Shiyang's) may reuse the same normalization to emit a recompute witness, but that
witness path is not wired here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "AimeProblem",
    "check_aime_answer",
    "normalize_integer_answer",
]

_ANSWER_PREFIX_RE = re.compile(r"^(the\s+|final\s+)*answer\s*[:=]?\s*", re.IGNORECASE)
_INT_ANSWER_RE = re.compile(r"[+-]?\d+(?:\.0+)?")


@dataclass(frozen=True)
class AimeProblem:
    id: str
    problem: str
    gold_answer: str  # gold; kept out of the loop, used only for scoring
    year: str
    url: str


def normalize_integer_answer(value: str | None) -> int | None:
    """Parse a whole-string integer answer, or None if it is not one.

    Accepts ``"204"``, ``"$204$"``, ``"204."``, ``"204.0"``, ``"= 204"``, and a
    leading ``"answer:"`` prefix. It deliberately does NOT search arbitrary prose
    for a coincidental number, so disclaimers such as ``"204 is not justified"``
    parse to None (unscoreable) rather than a false match.
    """

    if value is None:
        return None
    v = value.strip()
    if len(v) >= 2 and v[0] == "$" and v[-1] == "$":
        v = v[1:-1].strip()
    v = _ANSWER_PREFIX_RE.sub("", v).strip()
    v = v.lstrip("=").strip().rstrip(".").strip()
    if not _INT_ANSWER_RE.fullmatch(v):
        return None
    # Parse the accepted ``digits`` / ``digits.0`` syntax as an arbitrary-precision
    # int directly. Never round-trip through ``float()``: a very long digit string
    # (e.g. a hostile 1000-digit boxed answer) overflows to ``inf`` and raises
    # ``OverflowError``; because scoring happens outside the per-run typed-failure
    # boundary, that would abort the whole threaded batch rather than fail one cell.
    if "." in v:
        v = v.split(".", 1)[0]
    try:
        return int(v)
    except ValueError:  # pragma: no cover - regex already constrains v to digits
        return None


def check_aime_answer(answer: str | None, gold: str | None) -> bool | None:
    """Deterministic AIME check: integer-normalized equality. None if unscoreable."""

    if answer is None or gold is None:
        return None
    gold_int = normalize_integer_answer(gold)
    answer_int = normalize_integer_answer(answer)
    if gold_int is None or answer_int is None:
        return None
    return answer_int == gold_int
