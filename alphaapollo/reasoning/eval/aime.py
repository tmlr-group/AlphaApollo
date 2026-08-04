"""AIME adapters: dataset loaders + deterministic answer checker.

An "environment" in this codebase is a dataset/problem adapter plus a deterministic
checker. These are the AIME ones. Each dataset ships as a package resource
(``data/<name>.jsonl``); each record is ``{id, problem, answer, url, year}``:

* ``aime2024_30`` -- AIME 2024 (30 problems), the original snapshot;
* ``aime2026_30`` -- AIME 2026 (30 problems, sourced from ``MathArena/aime_2026``),
  held after the model's training cutoff -- a non-saturated, contamination-free set.

``load_dataset(name)`` dispatches on the registered name; ``DATASETS`` is the
registry the batch runner reads to validate ``evaluation.dataset``.

``check_aime_answer`` is the out-of-loop scorer: AIME answers are integers in
[0, 999], so it normalizes both sides to an int before comparing. It is used to
score a candidate against the gold **outside** the loop; a certifying verifier
(Shiyang's) may reuse the same normalization to emit a recompute witness, but that
witness path is not wired here.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources

__all__ = [
    "AimeProblem",
    "DATASETS",
    "check_aime_answer",
    "load_aime2024",
    "load_aime2026",
    "load_dataset",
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


def _load_jsonl(filename: str) -> list[AimeProblem]:
    """Load a bundled AIME snapshot from ``data/<filename>``."""

    text = (
        resources.files("alphaapollo.reasoning.eval.data")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )
    problems: list[AimeProblem] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        problems.append(
            AimeProblem(
                id=str(record["id"]),
                problem=str(record["problem"]),
                gold_answer=str(record["answer"]),
                year=str(record.get("year", "")),
                url=str(record.get("url", "")),
            )
        )
    return problems


def load_aime2024() -> list[AimeProblem]:
    """Load the bundled AIME 2024 snapshot (30 problems)."""

    return _load_jsonl("aime2024_30.jsonl")


def load_aime2026() -> list[AimeProblem]:
    """Load the bundled AIME 2026 snapshot (30 problems, ``MathArena/aime_2026``).

    Held after the model's training cutoff -- a non-saturated, contamination-free
    counterpart to ``aime2024_30`` for a discriminative no_tool vs. python_code
    comparison.
    """

    return _load_jsonl("aime2026_30.jsonl")


# Registry the batch runner reads to validate ``evaluation.dataset`` and to load
# the tasks. Adding a dataset = drop a ``data/<name>.jsonl`` + one entry here.
DATASETS: dict[str, Callable[[], list[AimeProblem]]] = {
    "aime2024_30": load_aime2024,
    "aime2026_30": load_aime2026,
}


def load_dataset(name: str) -> list[AimeProblem]:
    """Load a registered dataset by name, or raise for an unknown one."""

    try:
        loader = DATASETS[name]
    except KeyError:
        raise ValueError(
            f"unknown dataset {name!r}; supported: {sorted(DATASETS)}"
        ) from None
    return loader()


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
