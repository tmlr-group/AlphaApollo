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
    _STANDARD_BUDGET,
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
    b = _STANDARD_BUDGET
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


# --- (f) optional live drift guard (skipped by default) ----------------------
@pytest.mark.network
def test_pull_live_matches_snapshot():
    """Re-pull the pinned HF datasets and confirm the committed snapshot matches (OQ-1).

    Drift detection for the vendored snapshot. Requires network; skipped by default.
    Run with: pytest tests/schema/test_ingest.py -m network
    """
    load_dataset = pytest.importorskip("datasets").load_dataset

    def _snapshot_ids(path: Path) -> list[str]:
        return [json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()]

    def _pull_or_skip(*args, **kwargs):
        # Optional drift guard: only meaningful when the host can actually reach the
        # Hub and write its cache.  Offline / read-only-cache / hub-error environments
        # skip gracefully (repo idiom — see test_make_envs_succeeds) so the documented
        # quick-suite command stays green regardless of network.
        try:
            return load_dataset(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — network/cache/hub failures are all "unavailable"
            pytest.skip(f"live dataset pull skipped (network/cache unavailable): {exc}")

    aime = _pull_or_skip("HuggingFaceH4/aime_2024", split="train", revision="2fe88a2f1091")
    live_aime_ids = [str(ex["id"]) for ex in aime]
    assert live_aime_ids == _snapshot_ids(_AIME_SNAPSHOT)

    mf = _pull_or_skip("cat-searcher/minif2f-lean4", split="test", revision="70a1249ce240")
    live_mf_ids = [str(ex["id"]) for ex in mf.select(range(10))]
    assert live_mf_ids == _snapshot_ids(_MINIF2F_SNAPSHOT)


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider", "-m", "not network"]))
