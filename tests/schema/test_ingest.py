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


# --- (i) IN-fix: Lean header preserved (silent-data-loss regression) ---------
def test_minif2f_header_preserved_in_problem_statement():
    """The Lean preamble (import / open) must survive ingest so a Phase 2 Lean
    verifier can compile the theorem. Without folding the header into
    problem_statement the imports are dropped and this fails. Granular Mathlib
    imports are normalised to the umbrella import for v4.24 compatibility."""
    record = {
        "id": "mathd_test_1",
        "formal_statement": "theorem mathd_test_1 : 1 + 1 = 2 := sorry",
        "header": (
            "import Mathlib.Data.Real.Basic\n"
            "import Mathlib.Algebra.BigOperators.Basic\n"
            "\n"
            "open Real\n"
            "set_option maxHeartbeats 0"
        ),
    }
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[record]):
        specs = load_minif2f_lean4()
    assert len(specs) == 1
    ps = specs[0].problem_statement
    assert ps.startswith("import Mathlib\n"), "Lean umbrella import missing"
    assert "import Mathlib.Data.Real.Basic" not in ps
    assert "import Mathlib.Algebra.BigOperators.Basic" not in ps
    assert "open Real" in ps
    assert "set_option maxHeartbeats 0" in ps
    assert "theorem mathd_test_1" in ps
    # header must precede the theorem (compilable order)
    assert ps.index("import Mathlib") < ps.index("theorem mathd_test_1")


def test_real_minif2f_specs_carry_header():
    """Every committed miniF2F snapshot row carries a header -> every loaded
    spec's problem_statement must include the import preamble."""
    specs = load_minif2f_lean4()
    assert all("import Mathlib" in s.problem_statement for s in specs)


def test_real_minif2f_headers_use_umbrella_mathlib_import():
    """Committed miniF2F granular imports are stale under the pinned Lean image;
    ingest must replace them with a single umbrella ``import Mathlib`` while
    preserving non-import preamble lines."""
    specs = load_minif2f_lean4()
    for spec in specs:
        header = spec.problem_statement.split("\n\ntheorem ", maxsplit=1)[0]
        assert header.splitlines()[0] == "import Mathlib"
        assert all(
            line == "import Mathlib" or not line.lstrip().startswith("import Mathlib.")
            for line in header.splitlines()
        )
        assert "open BigOperators" in header


# --- (j) IN-fix: source-id provenance ----------------------------------------
def test_source_id_preserved_and_used_for_session_id():
    """Ingest must preserve the source row id (provenance) on ProblemSpec, and
    make_problem_session must key the session off it. Without the source_id
    field + slug, sessions key off a content hash and provenance is lost."""
    assert all(s.source_id for s in load_aime2024()), "AIME source ids dropped"
    assert all(s.source_id for s in load_minif2f_lean4()), "miniF2F source ids dropped"

    record = {
        "id": "mathd_algebra_478",
        "formal_statement": "theorem mathd_algebra_478 : 1 = 1 := sorry",
        "header": "import Mathlib",
    }
    with patch("alphaapollo.schema.ingest._read_jsonl", return_value=[record]):
        spec = load_minif2f_lean4()[0]
    assert spec.source_id == "mathd_algebra_478"
    session = make_problem_session(spec)
    assert session.id == "session-formal-mathd_algebra_478", session.id
    assert _round_trips(spec) and _round_trips(session)


def test_make_problem_session_falls_back_to_hash_without_source_id():
    """A spec with no source_id keeps the legacy content-hash session id
    (backward compatible)."""
    spec = ProblemSpec(problem_statement="x", domain=Domain.MATH)
    assert spec.source_id is None
    session = make_problem_session(spec)
    assert session.id.startswith("session-math-")
    assert len(session.id.split("-")[-1]) == 16  # sha256[:16] digest fallback


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider", "-m", "not network"]))
