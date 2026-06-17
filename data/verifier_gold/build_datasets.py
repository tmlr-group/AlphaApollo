#!/usr/bin/env python3
"""Deterministic generator for the verifier gold + corrupted labeled sets.

This is the XCUT-04 reproducibility tool for the VERIFY-07 headline gate
(TP >= 99% on gold, FP = 0 on corrupted). It reads the committed gold reference
sets and emits *labeled corrupted copies* that the verifier MUST reject:

  - Executable corrupted (>= 100 samples): from the vendored HumanEval MIT
    canonical solutions, applying three mutation kinds —
      (1) off-by-one  : mutate a numeric literal by +/-1
      (2) wrong-return : replace a returned value with a constant of wrong type
      (3) deleted-stmt : delete one statement line from the solution body
    then FILTERED to genuinely-wrong mutants: each is run against the HumanEval
    ``check`` and kept only if the check fails / raises / times out (a
    behaviour-preserving mutant is a correct solution, not a corrupted one).
  - Formal corrupted (>= 40 samples): from the formal gold Lean proofs (placed
    under ``formal/gold/`` by the Task-3 Lean-image checkpoint), applying the
    3-way GUARANTEED-wrong scheme (each is structurally invalid regardless of the
    statement) —
      (a) sorry        : replace the proof body with ``sorry``
      (b) wrong-tactic : append a tactic after the goals close -> "no goals" error
      (c) syntax-error : introduce a deliberate syntax error
    (``mutated_literal`` was dropped — a shifted statement literal often stays a
    true theorem the original proof still proves, i.e. NOT a wrong solution.)

Determinism (XCUT-04): all randomness is seeded from a fixed ``SEED`` and is
``PYTHONHASHSEED``-independent (no set/dict iteration drives output ordering;
inputs are sorted; mutation choices come from a seeded ``random.Random``). Two
runs produce byte-identical outputs.

Usage:
    python data/verifier_gold/build_datasets.py            # write the sets
    python data/verifier_gold/build_datasets.py --dry-run  # report planned counts only

Offline, zero third-party dependency (stdlib only). Tag: ZERO verl import.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import pathlib
import random
import re
import subprocess
import sys

logger = logging.getLogger(__name__)

# --- Reproducibility -------------------------------------------------------
SEED = 0xA110  # fixed seed (XCUT-04); PYTHONHASHSEED-independent.

# --- Layout ----------------------------------------------------------------
_ROOT = pathlib.Path(__file__).resolve().parent
_HUMANEVAL_GZ = _ROOT / "humaneval" / "HumanEval.jsonl.gz"
_EXEC_GOLD = _ROOT / "executable" / "gold"
_EXEC_CORRUPTED = _ROOT / "executable" / "corrupted"
_FORMAL_GOLD = _ROOT / "formal" / "gold"
_FORMAL_CORRUPTED = _ROOT / "formal" / "corrupted"

# Minimum labeled-corrupted counts the VERIFY-07 gate needs.
_MIN_EXEC_CORRUPTED = 100
_MIN_FORMAL_CORRUPTED = 40

_NUM_RE = re.compile(r"(?<![\w.])(\d+)(?![\w.])")


# ===========================================================================
# HumanEval (executable) reading
# ===========================================================================
def _read_humaneval() -> list[dict]:
    """Read the vendored HumanEval problems (sorted by task_id for determinism)."""
    if not _HUMANEVAL_GZ.exists():
        raise FileNotFoundError(
            f"vendored HumanEval data missing: {_HUMANEVAL_GZ} "
            "(vendor openai/human-eval data/HumanEval.jsonl.gz, MIT)"
        )
    records: list[dict] = []
    with gzip.open(_HUMANEVAL_GZ, "rt") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    records.sort(key=lambda r: int(str(r["task_id"]).split("/")[-1]))
    return records


# ===========================================================================
# Executable mutation kinds (3-way scheme, OQ-2)
# ===========================================================================
def _mutate_off_by_one(body: str, rng: random.Random) -> str | None:
    """(1) off-by-one: shift one numeric literal in the body by +/-1."""
    matches = list(_NUM_RE.finditer(body))
    if not matches:
        return None
    target = rng.choice(matches)
    value = int(target.group(1))
    delta = 1 if rng.random() < 0.5 else -1
    mutated_value = value + delta
    return body[: target.start()] + str(mutated_value) + body[target.end() :]


def _mutate_wrong_return(body: str, rng: random.Random) -> str | None:
    """(2) wrong-return: replace a ``return <expr>`` with a wrong constant."""
    lines = body.split("\n")
    return_idxs = [i for i, ln in enumerate(lines) if ln.lstrip().startswith("return ")]
    if not return_idxs:
        return None
    idx = rng.choice(return_idxs)
    indent = lines[idx][: len(lines[idx]) - len(lines[idx].lstrip())]
    lines[idx] = f"{indent}return None  # corrupted: wrong-return"
    return "\n".join(lines)


def _mutate_deleted_stmt(body: str, rng: random.Random) -> str | None:
    """(3) deleted-stmt: delete one non-trivial statement line from the body."""
    lines = body.split("\n")
    deletable = [
        i
        for i, ln in enumerate(lines)
        if ln.strip() and not ln.strip().startswith(("#", '"""', "'''"))
    ]
    # Avoid producing an empty body or deleting the sole line.
    if len(deletable) <= 1:
        return None
    idx = rng.choice(deletable)
    del lines[idx]
    return "\n".join(lines)


_EXEC_MUTATIONS = (
    ("off_by_one", _mutate_off_by_one),
    ("wrong_return", _mutate_wrong_return),
    ("deleted_stmt", _mutate_deleted_stmt),
)

# Seconds a single mutant's HumanEval check may run before it is treated as a
# (non-terminating ⇒ wrong) corrupted sample.
_EXEC_CHECK_TIMEOUT = 10


def _mutant_is_genuinely_wrong(
    prompt: str, mutated_body: str, test: str, entry_point: str
) -> bool:
    """True iff the mutated solution is GENUINELY WRONG (the label must be correct).

    A mutation is only a valid ``corrupted`` (wrong) sample if it actually breaks
    correctness — i.e. the HumanEval ``check`` FAILS, raises, or does not terminate.
    A *behaviour-preserving* mutation (off-by-one on a literal the tests never
    exercise, a deleted no-op line, …) still PASSES the check, so it is a CORRECT
    solution and must NOT be labelled corrupted — otherwise it is a mislabeled
    sample that the verifier rightly accepts, manifesting as a spurious FP. The
    HumanEval ``check`` is the ground-truth oracle of code correctness here.

    Run in a clean subprocess (timeout + isolated interpreter) so a mutant cannot
    hang or corrupt the generator. Deterministic: a fixed (solution, check) pair has
    a fixed verdict (``PYTHONHASHSEED=0``). Missing oracle ⇒ keep (conservative).
    """
    if not test or not entry_point:
        return True
    script = f"{prompt}{mutated_body}\n{test}\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(  # noqa: S603 — fixed argv, sandboxed-ish (clean env + timeout)
            [sys.executable, "-c", script],
            capture_output=True,
            timeout=_EXEC_CHECK_TIMEOUT,
            env={
                "PYTHONHASHSEED": "0",
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
    except subprocess.TimeoutExpired:
        return True  # non-terminating mutant → genuinely wrong
    return proc.returncode != 0  # check raised / asserted → genuinely wrong


# ===========================================================================
# Formal mutation kinds (4-way scheme, OQ-2)
# ===========================================================================
def _formal_sorry(source: str, rng: random.Random) -> str:
    """(a) sorry: replace everything after ``:= by`` with ``sorry``."""
    if ":= by" in source:
        head, _ = source.split(":= by", 1)
        return head + ":= by\n  sorry\n"
    return source.rstrip() + "\n  := by sorry\n"


def _formal_wrong_tactic(source: str, rng: random.Random) -> str:
    """(b) wrong-tactic: append a tactic that will not close the goal."""
    return source.rstrip() + "\n  -- corrupted: wrong-tactic\n  exact absurd rfl (by decide)\n"


def _formal_mutated_literal(source: str, rng: random.Random) -> str:
    """(c) mutated-lit: shift one numeric literal in the statement by +1."""
    matches = list(_NUM_RE.finditer(source))
    if not matches:
        return source.rstrip() + "\n  -- corrupted: mutated-literal (no literal found)\n"
    target = rng.choice(matches)
    value = int(target.group(1))
    return source[: target.start()] + str(value + 1) + source[target.end() :]


def _formal_syntax_error(source: str, rng: random.Random) -> str:
    """(d) syntax-error: introduce an unbalanced delimiter."""
    return source.rstrip() + "\n  -- corrupted: syntax-error\n  exact (((\n"


# Only GUARANTEED-wrong mutations are used: each makes the proof structurally
# invalid regardless of the theorem statement —
#   sorry        → Lean flags an incomplete proof,
#   wrong_tactic → an extra tactic after the goals are closed → "no goals" error,
#   syntax_error → an unbalanced delimiter → parse error.
# ``mutated_literal`` (shift a literal in the *statement*) is DELIBERATELY EXCLUDED:
# the mutated statement is often STILL TRUE and the original proof STILL compiles
# (verified: 4/12 such mutants compiled), so it is not a wrong solution — labelling
# it corrupted produced spurious FPs in the VERIFY-07 gate. ``_formal_mutated_literal``
# is kept for reference but unused.
_FORMAL_MUTATIONS = (
    ("sorry", _formal_sorry),
    ("wrong_tactic", _formal_wrong_tactic),
    ("syntax_error", _formal_syntax_error),
)


# ===========================================================================
# Plan + write
# ===========================================================================
def _plan_executable(records: list[dict]) -> list[dict]:
    """Build the deterministic executable gold + corrupted plan (no I/O)."""
    rng = random.Random(SEED)
    gold: list[dict] = []
    corrupted: list[dict] = []
    for record in records:
        task_id = str(record["task_id"])
        slug = task_id.replace("/", "_")
        full_solution = record["prompt"] + record["canonical_solution"]
        gold.append({"name": slug, "source": full_solution, "task_id": task_id})
        body = record["canonical_solution"]
        test = str(record.get("test", ""))
        entry_point = str(record.get("entry_point", ""))
        for kind, mutate in _EXEC_MUTATIONS:
            mutated_body = mutate(body, rng)
            if mutated_body is None:
                continue
            # Keep ONLY genuinely-wrong mutants (the check fails / raises / hangs).
            # Behaviour-preserving mutants are correct solutions, not corrupted ones.
            if not _mutant_is_genuinely_wrong(
                record["prompt"], mutated_body, test, entry_point
            ):
                continue
            corrupted.append(
                {
                    "name": f"{slug}__{kind}",
                    "source": record["prompt"] + mutated_body,
                    "task_id": task_id,
                    "mutation": kind,
                    "label": "wrong",
                }
            )
    return [{"gold": gold, "corrupted": corrupted}][0]


def _plan_formal() -> dict:
    """Build the formal corrupted plan from whatever gold .lean proofs exist."""
    rng = random.Random(SEED ^ 0xF0)
    gold_files = sorted(_FORMAL_GOLD.glob("*.lean"))
    gold = [{"name": p.stem, "source": p.read_text(encoding="utf-8")} for p in gold_files]
    corrupted: list[dict] = []
    for entry in gold:
        for kind, mutate in _FORMAL_MUTATIONS:
            corrupted.append(
                {
                    "name": f"{entry['name']}__{kind}",
                    "source": mutate(entry["source"], rng),
                    "mutation": kind,
                    "label": "wrong",
                }
            )
    return {"gold": gold, "corrupted": corrupted}


def _write_set(items: list[dict], target_dir: pathlib.Path, suffix: str) -> None:
    """Write each item deterministically (sorted by name) to ``target_dir``.

    Idempotent: stale ``*{suffix}`` files + ``manifest.json`` from a previous build
    (e.g. a dropped ``mutated_literal`` formal variant, or a filtered-out
    behaviour-preserving executable mutant) are removed first so the on-disk set
    matches the manifest exactly. ``.gitkeep`` is preserved.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    for stale in [*target_dir.glob(f"*{suffix}"), target_dir / "manifest.json"]:
        if stale.name != ".gitkeep" and stale.exists():
            stale.unlink()
    for item in sorted(items, key=lambda i: i["name"]):
        path = target_dir / f"{item['name']}{suffix}"
        path.write_text(item["source"], encoding="utf-8")
    # A manifest carries the labels (gold=correct, corrupted=wrong) deterministically.
    manifest = [
        {k: v for k, v in item.items() if k != "source"}
        for item in sorted(items, key=lambda i: i["name"])
    ]
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    """Generate (or, with --dry-run, report) the gold + corrupted labeled sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned counts without writing any file.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    records = _read_humaneval()
    exec_plan = _plan_executable(records)
    formal_plan = _plan_formal()

    n_exec_gold = len(exec_plan["gold"])
    n_exec_corrupted = len(exec_plan["corrupted"])
    n_formal_gold = len(formal_plan["gold"])
    n_formal_corrupted = len(formal_plan["corrupted"])

    logger.info("Executable gold:       %d", n_exec_gold)
    logger.info("Executable corrupted:  %d (min %d)", n_exec_corrupted, _MIN_EXEC_CORRUPTED)
    logger.info("Formal gold:           %d", n_formal_gold)
    logger.info("Formal corrupted:      %d (min %d)", n_formal_corrupted, _MIN_FORMAL_CORRUPTED)

    if n_exec_corrupted < _MIN_EXEC_CORRUPTED:
        raise ValueError(
            f"executable corrupted count {n_exec_corrupted} < required {_MIN_EXEC_CORRUPTED}"
        )
    if n_formal_gold == 0:
        logger.warning(
            "No formal gold .lean proofs under %s yet — formal corrupted set is empty "
            "until the Task-3 Lean-image checkpoint populates the gold proofs.",
            _FORMAL_GOLD,
        )
    elif n_formal_corrupted < _MIN_FORMAL_CORRUPTED:
        logger.warning(
            "Formal corrupted count %d < target %d — add more gold proofs "
            "(3 corrupted per gold; need >= %d gold).",
            n_formal_corrupted,
            _MIN_FORMAL_CORRUPTED,
            (_MIN_FORMAL_CORRUPTED + 2) // 3,
        )

    if args.dry_run:
        logger.info("--dry-run: no files written.")
        return 0

    _write_set(exec_plan["gold"], _EXEC_GOLD, ".py")
    _write_set(exec_plan["corrupted"], _EXEC_CORRUPTED, ".py")
    if n_formal_gold:
        _write_set(formal_plan["gold"], _FORMAL_GOLD, ".lean")
        _write_set(formal_plan["corrupted"], _FORMAL_CORRUPTED, ".lean")
    logger.info("Wrote gold + corrupted labeled sets under %s", _ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
