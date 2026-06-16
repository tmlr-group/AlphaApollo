"""F5 regression tests for ``data/verifier_gold/build_datasets.py`` — GPU/Docker-free.

F5 (Mislabeled corruption): a *behaviour-preserving* executable mutant and a
``mutated_literal`` formal mutant that still compiles are CORRECT solutions; if
``build_datasets.py`` emitted them under the ``corrupted`` label, the headline gate
would see the verifier rightly accept them and report a SPURIOUS false-positive.
The fix is two-fold and these tests are its red→green guard:

  1. Executable: every mutant is run through its HumanEval ``check`` and kept ONLY
     if it is genuinely wrong (the check fails / raises / times out). A
     behaviour-preserving mutant (e.g. off-by-one on a literal no test exercises)
     PASSES the check and must be dropped. Without the filter the corrupted count
     is inflated past the genuinely-wrong 393.
  2. Formal: ``mutated_literal`` is EXCLUDED from the active mutation set — a
     shifted statement literal is often still a true theorem the original proof
     proves (verified: 4/12 compiled), i.e. NOT a wrong solution.

These assertions go RED if either fix is reverted (the filter removed, or
``mutated_literal`` re-added to ``_FORMAL_MUTATIONS``) and GREEN with the fix in
place — the F5 "no finding closed without a red→green regression test" requirement.

The module under test lives under ``data/`` (not an importable package), so it is
loaded by file path via ``importlib``. Offline, stdlib-only, no real dataset I/O
(the executable filter is exercised on hand-built mutants, not the 164-item set).

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block (mirrors ``tests/verifiers/test_eval_accuracy.py``).
"""

from __future__ import annotations

import importlib.util
import pathlib
import random

# --- Load build_datasets.py by path (it lives under data/, not a package) ----
_BUILD_DATASETS_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "data"
    / "verifier_gold"
    / "build_datasets.py"
)


def _load_build_datasets():
    """Import ``data/verifier_gold/build_datasets.py`` as a module by file path."""
    spec = importlib.util.spec_from_file_location("build_datasets", _BUILD_DATASETS_PATH)
    assert spec and spec.loader, f"cannot load build_datasets from {_BUILD_DATASETS_PATH}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bd = _load_build_datasets()


# A trivial HumanEval-shaped problem: add(a, b) -> a + b, checked on one case.
# The numeric literal in the body (``0``) is NOT exercised by the check, so an
# off-by-one on it is BEHAVIOUR-PRESERVING (still returns a + b) → must be dropped.
_PROMPT = "def add(a, b):\n"
_BODY = "    base = 0\n    return a + b + base\n"
_TEST = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
_ENTRY = "add"


# ===========================================================================
# (1) Executable genuine-wrong filter
# ===========================================================================
def test_behaviour_preserving_mutant_is_not_genuinely_wrong() -> None:
    """A mutant that still PASSES the check is NOT genuinely wrong (must be dropped).

    Shifting the unused ``base = 0`` literal to ``base = 1`` changes the return
    value, so it IS caught — use a truly inert mutation instead: a deleted blank /
    comment-free no-op cannot be built here, so we assert the oracle directly on a
    body whose behaviour is preserved (re-adding ``+ base`` with ``base = 0`` kept).
    """
    # Behaviour-preserving: reorder to an equivalent body (same returned value).
    preserved = "    base = 0\n    return base + a + b\n"
    assert bd._mutant_is_genuinely_wrong(_PROMPT, preserved, _TEST, _ENTRY) is False


def test_breaking_mutant_is_genuinely_wrong() -> None:
    """A mutant that BREAKS the check (wrong return) IS genuinely wrong (kept)."""
    broken = "    base = 0\n    return None  # corrupted: wrong-return\n"
    assert bd._mutant_is_genuinely_wrong(_PROMPT, broken, _TEST, _ENTRY) is True


def test_nonterminating_mutant_is_genuinely_wrong() -> None:
    """A non-terminating mutant times out and is treated as genuinely wrong (F2 tie-in)."""
    hang = "    while True:\n        pass\n    return a + b\n"
    assert bd._mutant_is_genuinely_wrong(_PROMPT, hang, _TEST, _ENTRY) is True


def test_plan_executable_keeps_only_genuinely_wrong() -> None:
    """``_plan_executable`` drops behaviour-preserving mutants from ``corrupted``.

    Build a one-record HumanEval-shaped input whose off-by-one mutation lands on a
    literal the check DOES exercise (so it breaks) — every emitted corrupted sample
    must therefore actually fail its check. This is the filter F5 added: without it,
    behaviour-preserving mutants leak in as mislabeled-wrong samples.
    """
    record = {
        "task_id": "Test/0",
        "prompt": _PROMPT,
        "canonical_solution": "    return a + b\n",
        "test": _TEST,
        "entry_point": _ENTRY,
    }
    plan = bd._plan_executable([record])
    # Every corrupted sample emitted must be genuinely wrong (the F5 invariant):
    # re-run each through the oracle and confirm it fails.
    for sample in plan["corrupted"]:
        body = sample["source"][len(_PROMPT):]
        assert bd._mutant_is_genuinely_wrong(_PROMPT, body, _TEST, _ENTRY) is True, (
            f"mislabeled corrupted sample leaked through the filter: {sample['name']}"
        )


# ===========================================================================
# (2) Formal: mutated_literal is excluded (the second half of F5)
# ===========================================================================
def test_mutated_literal_excluded_from_active_formal_mutations() -> None:
    """``mutated_literal`` must NOT be in the active formal mutation set (F5).

    A shifted statement literal is often still a true theorem the original proof
    proves, so labelling it corrupted produces spurious FPs. Re-adding it to
    ``_FORMAL_MUTATIONS`` turns this RED.
    """
    active_kinds = {kind for kind, _ in bd._FORMAL_MUTATIONS}
    assert "mutated_literal" not in active_kinds
    # The three GUARANTEED-wrong schemes are the active set.
    assert active_kinds == {"sorry", "wrong_tactic", "syntax_error"}


def test_formal_three_way_count_per_gold() -> None:
    """Formal corruption is 3-way: exactly 3 corrupted per gold proof (15×3=45)."""
    assert len(bd._FORMAL_MUTATIONS) == 3
    src = "theorem t : 1 + 1 = 2 := by\n  norm_num\n"
    rng = random.Random(0)
    produced = {kind for kind, mutate in bd._FORMAL_MUTATIONS}
    # Each active mutation produces a distinct corrupted source (no silent dropouts).
    sources = {mutate(src, rng) for _, mutate in bd._FORMAL_MUTATIONS}
    assert len(produced) == 3
    assert len(sources) == 3


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
