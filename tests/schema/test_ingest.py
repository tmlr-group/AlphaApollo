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
  (g) error-path tests: empty JSONL, missing field, non-dict entry, malformed answer.
  (h) field-coverage tests: constraints, allowed_tools, verifier_config, assumptions.

No GPU. Offline tests require NO network (read committed snapshots, XCUT-04).

Run:  pytest tests/schema/test_ingest.py -q -p no:cacheprovider -m "not network"
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from alphaapollo.schema.enums import Domain, VerifierComposition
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
    assert b.max_tool_calls == 8
    assert b.per_branch_caps == {"branch_count": 8, "max_tokens_per_branch": 4000}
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

    aime = load_dataset("HuggingFaceH4/aime_2024", split="train", revision="2fe88a2f1091")
    live_aime_ids = [str(ex["id"]) for ex in aime]
    assert live_aime_ids == _snapshot_ids(_AIME_SNAPSHOT)

    mf = load_dataset("cat-searcher/minif2f-lean4", split="test", revision="70a1249ce240")
    live_mf_ids = [str(ex["id"]) for ex in mf.select(range(10))]
    assert live_mf_ids == _snapshot_ids(_MINIF2F_SNAPSHOT)


# --- (g) error-path tests ----------------------------------------------------

def test_load_aime2024_empty_jsonl():
    """Empty snapshot returns an empty list — no crash."""
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[]):
        specs = load_aime2024()
    assert specs == []


def test_load_aime2024_missing_statement():
    """Record with no recognisable statement key raises ValueError (fail-loud)."""
    bad_record = {"id": "bad-1", "answer": "42"}
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[bad_record]):
        with pytest.raises(ValueError, match="missing problem statement"):
            load_aime2024()


def test_load_aime2024_missing_answer():
    """Record with no recognisable answer key raises ValueError (fail-loud)."""
    bad_record = {"id": "bad-2", "problem": "What is 1+1?"}
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[bad_record]):
        with pytest.raises(ValueError, match="missing answer"):
            load_aime2024()


def test_load_aime2024_non_dict_entry():
    """Non-dict entry in JSONL (e.g. a bare string) raises ValueError, not a silent skip."""
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=["not a dict"]):
        with pytest.raises(ValueError, match="missing problem statement"):
            load_aime2024()


def test_load_aime2024_malformed_answer_prose():
    """Non-integer answer (prose blob) raises ValueError after validation (WR-04)."""
    bad_record = {"id": "bad-3", "problem": "What is 1+1?", "answer": "204 (mod 1000)"}
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[bad_record]):
        with pytest.raises(ValueError, match="not an integer"):
            load_aime2024()


def test_load_aime2024_malformed_answer_out_of_range():
    """Answer outside 0..999 raises ValueError."""
    for bad_answer in ("1000", "9999"):
        bad_record = {"id": "bad-4", "problem": "What is 1+1?", "answer": bad_answer}
        with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[bad_record]):
            with pytest.raises(ValueError, match="out of 0..999"):
                load_aime2024()


def test_load_aime2024_malformed_answer_negative():
    """Negative answer raises ValueError (out of 0..999 range)."""
    bad_record = {"id": "bad-5", "problem": "What is 1+1?", "answer": "-1"}
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[bad_record]):
        with pytest.raises(ValueError, match="out of 0..999"):
            load_aime2024()


def test_load_aime2024_answer_boundary_values():
    """Inclusive boundary values 0 and 999 are accepted (regression guard for off-by-one)."""
    for boundary in ("0", "999"):
        good_record = {"id": "boundary", "problem": "What is 1+1?", "answer": boundary}
        with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[good_record]):
            specs = load_aime2024()
            assert len(specs) == 1
            assert specs[0].success_criteria == [f"final_answer == {boundary}"]


def test_aime_answer_keys_excludes_solution():
    """'solution' must not be in _AIME_ANSWER_KEYS — prose blobs bypass integer validation (WR-04)."""
    from alphaapollo.schema.ingest import _AIME_ANSWER_KEYS
    assert "solution" not in _AIME_ANSWER_KEYS, (
        "'solution' is back in _AIME_ANSWER_KEYS; re-introducing it silently accepts prose answers"
    )


def test_load_minif2f_missing_statement():
    """miniF2F record with no recognisable statement key raises ValueError."""
    bad_record = {"id": "bad-mf-1"}
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[bad_record]):
        with pytest.raises(ValueError, match="missing formal statement"):
            load_minif2f_lean4()


# --- (h) ProblemSpec field coverage ------------------------------------------

def test_aime_specs_field_coverage():
    """constraints, allowed_tools, verifier_config, and assumptions are populated."""
    specs = load_aime2024()
    for s in specs:
        assert s.constraints == ["final answer is an integer in 0..999"]
        assert s.allowed_tools == ["python"]
        assert s.verifier_config.composition is VerifierComposition.AND
        assert s.assumptions == []


def test_minif2f_specs_field_coverage():
    """allowed_tools, verifier_config, and assumptions are populated for miniF2F."""
    specs = load_minif2f_lean4()
    for s in specs:
        assert s.allowed_tools == ["lean4"]
        assert s.verifier_config.composition is VerifierComposition.AND
        assert s.assumptions == []


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider", "-m", "not network"]))
