"""Offline ingest round-trip suite — SCHEMA-06 (Phase 1 Success Criterion 5).

Covers:
  (a) test_load_aime2024_offline: 30 AIME ProblemSpec, domain=MATH, exact-match
      success_criteria, standard Budget B attached.
  (b) test_load_minif2f_lean4_offline: 10 miniF2F ProblemSpec, domain=FORMAL, Lean
      success_criteria, standard Budget B attached.
  (c) test_specs_round_trip: every ingested ProblemSpec round-trips losslessly
      (model_validate(json.loads(model_dump_json())) == spec).
  (d) test_make_problem_session_round_trips: make_problem_session() returns a valid
      ProblemSession that round-trips and carries the standard Budget via spec.budget.
  (e) test_standard_budget_mapping_frozen: OQ-2 — B maps onto frozen §3.8 fields only.
  (f) test_pull_live_matches_snapshot [network]: optional drift guard — re-pulls the
      pinned HF datasets and confirms the committed snapshot still matches (OQ-1).

No GPU. Offline tests require NO network (read committed snapshots, XCUT-04).

Run:  pytest tests/schema/test_ingest.py -q -p no:cacheprovider -m "not network"
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.schema.enums import Domain
from alphaapollo.schema.ingest import (
    _AIME_SNAPSHOT,
    _MINIF2F_SNAPSHOT,
    _standard_budget,
    load_aime2024,
    load_minif2f_lean4,
    make_problem_session,
)
from alphaapollo.schema.models import ProblemSession, ProblemSpec


def _round_trips(model) -> bool:
    """A model round-trips iff re-validating its JSON dump reproduces it exactly."""
    cls = type(model)
    return cls.model_validate(json.loads(model.model_dump_json())) == model


# --- (a) AIME ----------------------------------------------------------------
def test_load_aime2024_offline():
    specs = load_aime2024()
    assert len(specs) == 30
    assert all(isinstance(s, ProblemSpec) for s in specs)
    assert all(s.domain is Domain.MATH for s in specs)
    assert all(s.problem_statement for s in specs)
    assert all(s.success_criteria for s in specs)
    assert all(s.success_criteria[0].startswith("final_answer ==") for s in specs)
    assert all(s.budget.max_tool_calls == 8 for s in specs)


# --- (b) miniF2F -------------------------------------------------------------
def test_load_minif2f_lean4_offline():
    specs = load_minif2f_lean4()
    assert len(specs) == 10
    assert all(isinstance(s, ProblemSpec) for s in specs)
    assert all(s.domain is Domain.FORMAL for s in specs)
    assert all(s.problem_statement for s in specs)
    assert all(s.success_criteria for s in specs)
    assert all(
        s.success_criteria[0].startswith("lean4 theorem")
        and s.success_criteria[0].endswith("compiles with no sorry")
        for s in specs
    )
    assert all(s.budget.max_tool_calls == 8 for s in specs)


# --- (c) round-trip — 100% parse + round-trip for all 40 items ---------------
def test_specs_round_trip():
    specs = load_aime2024() + load_minif2f_lean4()
    assert len(specs) == 40
    assert all(_round_trips(s) for s in specs)


# --- (d) ProblemSession wrap + round-trip ------------------------------------
def test_make_problem_session_round_trips():
    for spec in load_aime2024() + load_minif2f_lean4():
        session = make_problem_session(spec)
        assert isinstance(session, ProblemSession)
        assert session.spec == spec
        assert session.spec.budget.max_tool_calls == 8
        assert _round_trips(session)


def test_make_problem_session_deterministic():
    """Same spec -> same session id (XCUT-04 replay-friendly, no wall-clock state)."""
    spec = load_aime2024()[0]
    assert make_problem_session(spec).id == make_problem_session(spec).id


# --- (e) OQ-2: standard Budget B mapped onto frozen §3.8 fields only ---------
def test_standard_budget_mapping_frozen():
    b = _standard_budget()
    # "<=8 tool/verifier calls" half of B
    assert b.max_tool_calls == 8
    # "8 branches x 4k tokens" half carried in the flexible per_branch_caps dict
    assert b.per_branch_caps == {"branch_count": 8, "max_tokens_per_branch": 4000}
    # Frozen §3.8 field set — NO new field introduced (mutation would break the bus).
    assert set(type(b).model_fields) == {
        "max_dollars",
        "max_wall_clock",
        "max_gpu_s",
        "max_tool_calls",
        "per_branch_caps",
    }


# --- (e2) IN-02 / IN-03 regressions (Issue #9) -------------------------------
def test_standard_budget_is_a_fresh_factory():
    """IN-02: the standard Budget B is a factory, not a shared mutable singleton.

    RED before the fix (no ``_standard_budget``; a module-level ``_STANDARD_BUDGET``
    instance is shared and mutable). GREEN after: each call returns a fresh,
    non-aliased Budget, and the old singleton is gone.
    """
    from alphaapollo.schema import ingest

    assert not hasattr(ingest, "_STANDARD_BUDGET"), (
        "module-level mutable singleton must be removed (IN-02)"
    )
    a = ingest._standard_budget()
    b = ingest._standard_budget()
    assert a is not b  # distinct instances
    assert a.per_branch_caps is not b.per_branch_caps  # dict not aliased
    a_caps = dict(a.per_branch_caps)  # copy before mutation to avoid dirty state
    a_caps["injected"] = True
    assert "injected" not in b.per_branch_caps  # mutation cannot leak
    # mapping itself unchanged (OQ-2 frozen §3.8 fields only)
    assert b.max_tool_calls == 8
    assert b.per_branch_caps == {"branch_count": 8, "max_tokens_per_branch": 4000}


def test_make_problem_session_has_no_function_level_imports():
    """IN-03: ``make_problem_session`` must not contain function-level imports.

    RED before the fix (``import hashlib`` / ``from datetime import ...`` inside the
    function body). GREEN after they are hoisted to the module top.
    """
    import ast
    import inspect

    from alphaapollo.schema import ingest

    tree = ast.parse(inspect.getsource(ingest))
    fn = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "make_problem_session"
        ),
        None,
    )
    assert fn is not None, "make_problem_session not found in ingest module"
    offending = [
        n.lineno for n in ast.walk(fn) if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    assert offending == [], f"hoist imports out of make_problem_session (lines {offending})"


# --- (f) optional live drift guard (skipped by default) ----------------------
@pytest.mark.network
def test_pull_live_matches_snapshot():
    """Re-pull the pinned HF datasets and confirm the committed snapshot matches (OQ-1).

    Drift detection for the vendored snapshot. Requires network; skipped by default.
    Run with: pytest tests/schema/test_ingest.py -m network
    """
    load_dataset = pytest.importorskip("datasets").load_dataset

    def _snapshot_ids(path: Path) -> list[str]:
        return [str(json.loads(line).get("id", "")) for line in path.read_text().splitlines() if line.strip()]

    aime = load_dataset("HuggingFaceH4/aime_2024", split="train", revision="2fe88a2f1091")
    live_aime_ids = [str(ex["id"]) for ex in aime]
    assert live_aime_ids == _snapshot_ids(_AIME_SNAPSHOT)

    mf = load_dataset("cat-searcher/minif2f-lean4", split="test", revision="70a1249ce240")
    live_mf_ids = [str(ex["id"]) for ex in mf.select(range(10))]
    assert live_mf_ids == _snapshot_ids(_MINIF2F_SNAPSHOT)


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider", "-m", "not network"]))
