"""Offline ingest of the AIME 2024 + miniF2F-Lean4 slices into validated contracts.

Reads the committed in-repo ``.jsonl`` snapshots under ``snapshots/`` and returns
validated ``ProblemSpec`` objects, plus ``make_problem_session`` to wrap a spec into
a minimal valid ``ProblemSession``. This is a *pure contracts + ingest proof* (D-12):
NOT a ``BenchmarkAdapter`` (that is Phase 5). The runtime that *checks* the
``success_criteria`` strings is Phase 2's ``VerifierGraph`` (D-13) — here they are
inert strings only.

Constraints / invariants:
  - Reads a COMMITTED snapshot — offline, reproducible (XCUT-04). No live HuggingFace
    call at load time (D-11/D-12). The snapshots were generated once from the pinned
    HF dataset ids recorded in ``snapshots/README.md`` (OQ-1).
  - Schema is the HLD §8 root node: zero upstream-framework dependency (XCUT-02).
  - Field normalisation reuses the first-non-empty pattern from
    ``alphaapollo/data_preprocess/prepare_rl_training_data.py``.

OQ-2 — standard Budget B mapping (FROZEN §3.8 fields, NO new field added):
  The ROADMAP standard budget B is "up to 8 branches x 4k tokens + <=8 tool/verifier
  calls per problem". The frozen §3.8 ``Budget`` contract is
  ``{max_dollars, max_wall_clock, max_gpu_s, max_tool_calls, per_branch_caps}`` — it has
  NO direct token-count or branch-count field. The mapping (mirrors the cross-plan
  contract documented on ``Budget`` and the ``tests/schema`` conftest builder) is:
    * ``max_tool_calls = 8``            -> the "<=8 tool/verifier calls" half of B.
    * ``per_branch_caps = {"branch_count": 8, "max_tokens_per_branch": 4000}``
                                        -> the "8 branches x 4k tokens" half of B,
                                           carried in the flexible ``per_branch_caps``
                                           dict WITHOUT adding any top-level field.
  No field is added to ``Budget``; the frozen contract is honored (OQ-2).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from alphaapollo.schema.enums import Domain, VerifierComposition
from alphaapollo.schema.models import (
    Budget,
    ProblemSession,
    ProblemSpec,
    VerifierGraphConfig,
)

logger = logging.getLogger(__name__)

# --- Committed snapshot paths (in-repo, offline; D-11) -----------------------
_SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
_AIME_SNAPSHOT = _SNAPSHOT_DIR / "aime2024_30.jsonl"
_MINIF2F_SNAPSHOT = _SNAPSHOT_DIR / "minif2f_lean4_10.jsonl"

# --- Standard Budget B (OQ-2 mapping onto the frozen §3.8 fields ONLY) -------
# "up to 8 branches x 4k tokens + <=8 tool/verifier calls" (ROADMAP). See the
# module docstring for the full rationale. No new Budget field is introduced.
def _standard_budget() -> Budget:
    """Return a fresh standard Budget B (OQ-2 mapping; frozen §3.8 fields only).

    A factory rather than a module-level singleton, so no caller can alias or
    mutate a shared instance (IN-02). Each ingested ``ProblemSpec`` gets its own
    independent Budget.
    """
    return Budget(
        max_tool_calls=8,
        per_branch_caps={"branch_count": 8, "max_tokens_per_branch": 4000},
    )

# --- Field-normalisation keys (first-non-empty, prepare_rl_training_data.py) --
_AIME_STATEMENT_KEYS = ("problem", "question", "prompt", "Problem", "statement")
_AIME_ANSWER_KEYS = ("answer", "final_answer", "ground_truth", "solution")
_MINIF2F_STATEMENT_KEYS = ("formal_statement", "informal_stmt", "statement")
# Lean preamble (import Mathlib… / open …) needed to compile the theorem.
_MINIF2F_HEADER_KEYS = ("header",)

# Lean theorem-name extraction (success_criteria string, D-13).
_LEAN_THEOREM_RE = re.compile(r"theorem\s+([A-Za-z0-9_']+)")


def _normalise_text(value: Any) -> str:
    """Convert a raw snapshot value to a clean string (data_preprocess analog)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _first_non_empty(record: dict[str, Any], keys: Iterable[str]) -> str:
    """Return the first non-empty normalised value among ``keys`` (fail-loud caller)."""
    for key in keys:
        if key in record:
            value = _normalise_text(record[key])
            if value:
                return value
    return ""


def _normalise_minif2f_header(header: str) -> str:
    """Make miniF2F Lean preambles robust against stale granular Mathlib imports."""
    if not header:
        return ""
    non_mathlib_lines = [
        line for line in header.splitlines()
        if not line.lstrip().startswith("import Mathlib")
    ]
    return "\n".join(["import Mathlib", *non_mathlib_lines])


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a committed snapshot file into a list of dicts. Fails loud if absent."""
    if not path.exists():
        raise FileNotFoundError(
            f"Snapshot not found: {path}. Snapshots are committed in-repo and must "
            "exist for offline ingest (XCUT-04). Regenerate via the snapshots/README.md "
            "procedure if missing."
        )
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise ValueError(f"Malformed JSONL at {path}:{line_no}: {exc}") from exc
    return records


def load_aime2024() -> list[ProblemSpec]:
    """Load the 30-item AIME 2024 snapshot into validated ``ProblemSpec`` objects.

    domain = MATH; success_criteria = exact-match assertion on the integer answer
    (D-13); standard Budget B attached. Offline — reads the committed snapshot.
    """
    specs: list[ProblemSpec] = []
    for record in _read_jsonl(_AIME_SNAPSHOT):
        # A non-dict JSONL entry (bare scalar/array) yields empty fields and fails
        # loud below; guard id extraction so it raises ValueError, not AttributeError.
        record_id = record.get("id") if isinstance(record, dict) else None
        statement = _first_non_empty(record, _AIME_STATEMENT_KEYS)
        answer = _first_non_empty(record, _AIME_ANSWER_KEYS)
        if not statement:
            raise ValueError(f"AIME record missing problem statement: {record_id!r}")
        if not answer:
            raise ValueError(f"AIME record missing answer: {record_id!r}")
        if not re.fullmatch(r"-?\d+", answer):
            raise ValueError(
                f"AIME answer not an integer: {answer!r} (id={record_id!r})"
            )
        ival = int(answer)
        if not 0 <= ival <= 999:
            raise ValueError(
                f"AIME answer out of 0..999: {ival} (id={record_id!r})"
            )
        specs.append(
            ProblemSpec(
                problem_statement=statement,
                domain=Domain.MATH,
                constraints=["final answer is an integer in 0..999"],
                allowed_tools=["python"],
                budget=_standard_budget(),
                # Emit the parsed int so the criterion never carries a
                # leading-zero literal (e.g. "025") that a future verifier
                # evaluating the string as code could misread.
                success_criteria=[f"final_answer == {ival}"],
                verifier_config=VerifierGraphConfig(composition=VerifierComposition.AND),
                source_id=_normalise_text(record_id) or None,
            )
        )
    logger.info("Loaded %d AIME 2024 ProblemSpec from %s", len(specs), _AIME_SNAPSHOT)
    return specs


def load_minif2f_lean4() -> list[ProblemSpec]:
    """Load the 10-item miniF2F-Lean4 snapshot into validated ``ProblemSpec`` objects.

    domain = FORMAL; success_criteria = Lean compile assertion on the theorem name
    (D-13); standard Budget B attached. Offline — reads the committed snapshot.
    """
    specs: list[ProblemSpec] = []
    for record in _read_jsonl(_MINIF2F_SNAPSHOT):
        # A non-dict JSONL entry (bare scalar/array) yields empty fields and fails
        # loud below; guard id extraction so it raises ValueError, not AttributeError.
        record_id = record.get("id") if isinstance(record, dict) else None
        statement = _first_non_empty(record, _MINIF2F_STATEMENT_KEYS)
        if not statement:
            raise ValueError(f"miniF2F record missing formal statement: {record_id!r}")
        # Theorem name: prefer the parsed name from the Lean statement, fall back to id.
        match = _LEAN_THEOREM_RE.search(statement)
        theorem_name = match.group(1) if match else _normalise_text(record_id)
        if not theorem_name:
            raise ValueError(f"miniF2F record missing theorem name: {record_id!r}")
        # Fallback id must be a valid Lean identifier (letters/digits/_, starts with letter).
        if not match and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", theorem_name):
            raise ValueError(
                f"miniF2F fallback theorem name is not a valid identifier: {theorem_name!r}"
            )
        # Preserve the Lean preamble (open / set_option, with a version-robust
        # umbrella Mathlib import): a Phase 2 Lean verifier needs it to compile
        # the theorem. ProblemSpec has no separate header field (frozen §3.2), so
        # carry the full compilable unit (header + formal_statement) in
        # problem_statement.
        header = _normalise_minif2f_header(
            _first_non_empty(record, _MINIF2F_HEADER_KEYS)
        )
        problem_statement = f"{header}\n\n{statement}" if header else statement
        specs.append(
            ProblemSpec(
                problem_statement=problem_statement,
                domain=Domain.FORMAL,
                allowed_tools=["lean4"],
                budget=_standard_budget(),
                success_criteria=[f"lean4 theorem {theorem_name} compiles with no sorry"],
                verifier_config=VerifierGraphConfig(composition=VerifierComposition.AND),
                source_id=_normalise_text(record_id) or None,
            )
        )
    logger.info("Loaded %d miniF2F-Lean4 ProblemSpec from %s", len(specs), _MINIF2F_SNAPSHOT)
    return specs


def make_problem_session(spec: ProblemSpec) -> ProblemSession:
    """Wrap a ``ProblemSpec`` into a minimal valid ``ProblemSession`` (round-trips).

    The standard Budget B is carried on ``spec.budget`` (set by the loaders); the
    session's other required fields are minimally populated. ``id`` is derived from
    ``spec.source_id`` when present (so a session traces back to its source row,
    e.g. ``session-formal-mathd_algebra_478``), else a stable hash of the
    statement. Either way it is deterministic (XCUT-04 replay-friendly) and does
    not depend on wall-clock state.
    """
    if spec.source_id:
        # Slug the source id to keep the session id a clean, stable token.
        key = re.sub(r"[^A-Za-z0-9_.-]+", "-", spec.source_id.strip()).strip("-")
    if not spec.source_id or not key:
        key = hashlib.sha256(spec.problem_statement.encode("utf-8")).hexdigest()[:16]
    return ProblemSession(
        id=f"session-{spec.domain.value}-{key}",
        created_at=datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        spec=spec,
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke entry point
    logging.basicConfig(level=logging.INFO)
    aime = load_aime2024()
    minif2f = load_minif2f_lean4()
    logger.info("ingest OK: %d AIME + %d miniF2F", len(aime), len(minif2f))
    session = make_problem_session(aime[0])
    logger.info("sample session id=%s budget.max_tool_calls=%s",
                session.id, session.spec.budget.max_tool_calls)
