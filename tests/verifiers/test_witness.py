"""fp_risk floors+bumps (D-08) + witness storage via ArtifactStore (D-09 / VERIFY-06).

Behavior contracts:

  - ``false_positive_risk`` per-layer FLOORS: formal pass = 0.0; executable pass
    ≤ 0.05; weak pass = high (> 0.5). DETERMINISTIC — same inputs → same float.
  - risk SIGNALS bump a pass floor upward, clamped to ``[0, 1]``.
  - a PASS writes a layer-typed witness Artifact whose ref is retrievable via
    ``ArtifactStore.get(ref)`` returning the EXACT witness bytes; the ref carries a
    stable sha256 hash (VERIFY-06 / T-02-20).
  - ``FormalVerifier`` wired with a ``WitnessWriter`` sets ``VerifierResult.witness``
    on a clean compile, and the witness round-trips.

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec
from alphaapollo.verifiers.executable import _canonical_pytest_report
from alphaapollo.verifiers.formal import FormalVerifier
from alphaapollo.verifiers.fp_risk import WitnessWriter, false_positive_risk
from tests.verifiers.conftest import FakeLeanRunner


def _formal_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_statement="theorem t : 1 = 1",
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem t compiles with no sorry"],
    )


# ===========================================================================
# fp_risk per-layer floors (D-08)
# ===========================================================================
def test_formal_pass_floor_is_zero() -> None:
    assert false_positive_risk(VerifierLayer.FORMAL, Verdict.PASS) == 0.0


def test_executable_pass_floor_is_low() -> None:
    # Pin the exact contract floor (D-08: EXECUTABLE pass = 0.02), not just a bound:
    # a drift (e.g. 0.02 -> 0.04) must fail the test.
    assert false_positive_risk(VerifierLayer.EXECUTABLE, Verdict.PASS) == 0.02


def test_weak_pass_floor_is_high() -> None:
    # Pin the exact contract floor (D-08: WEAK pass = 0.8, advisory-only / high risk).
    assert false_positive_risk(VerifierLayer.WEAK, Verdict.PASS) == 0.8


def test_fail_floors_are_low_for_deterministic_layers() -> None:
    assert false_positive_risk(VerifierLayer.FORMAL, Verdict.FAIL) == 0.0
    assert false_positive_risk(VerifierLayer.EXECUTABLE, Verdict.FAIL) == 0.0


def test_weak_inconclusive_is_maximal() -> None:
    assert false_positive_risk(VerifierLayer.WEAK, Verdict.INCONCLUSIVE) == 1.0


# ===========================================================================
# fp_risk determinism + signal bumps (D-08 / XCUT-04)
# ===========================================================================
def test_fp_risk_is_deterministic() -> None:
    """Same inputs → same float, always (no side effects)."""
    a = false_positive_risk(VerifierLayer.EXECUTABLE, Verdict.PASS, ["flaky_test"])
    b = false_positive_risk(VerifierLayer.EXECUTABLE, Verdict.PASS, ["flaky_test"])
    assert a == b


def test_signal_bumps_raise_pass_floor() -> None:
    base = false_positive_risk(VerifierLayer.EXECUTABLE, Verdict.PASS)
    bumped = false_positive_risk(VerifierLayer.EXECUTABLE, Verdict.PASS, ["flaky_test"])
    assert bumped > base


def test_signal_order_does_not_matter() -> None:
    a = false_positive_risk(
        VerifierLayer.EXECUTABLE, Verdict.PASS, ["flaky_test", "timeout"]
    )
    b = false_positive_risk(
        VerifierLayer.EXECUTABLE, Verdict.PASS, ["timeout", "flaky_test"]
    )
    assert a == b


def test_risk_is_clamped_to_one() -> None:
    risk = false_positive_risk(
        VerifierLayer.WEAK,
        Verdict.PASS,
        ["flaky_test", "timeout", "low_coverage", "answer_extracted_not_executed"],
    )
    # The clamp must actually engage: unclamped this is 0.8 + 0.15+0.10+0.05+0.10 = 1.2.
    # Assert == 1.0 (not just <= 1.0) so a broken clamp can't pass silently.
    assert risk == 1.0


def test_unknown_signal_is_ignored() -> None:
    base = false_positive_risk(VerifierLayer.EXECUTABLE, Verdict.PASS)
    unknown = false_positive_risk(
        VerifierLayer.EXECUTABLE, Verdict.PASS, ["not_a_real_signal"]
    )
    assert unknown == base


# ===========================================================================
# Witness storage round-trip (D-09 / VERIFY-06)
# ===========================================================================
def test_formal_witness_is_retrievable(tmp_path: pathlib.Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)

    ref = writer.write_formal_witness(
        proof="theorem t : 1 = 1 := by rfl",
        exit_code=0,
        stdout="",
        stderr="",
        problem_statement="theorem t",
    )

    assert ref.hash  # stable sha256 present
    fetched = store.get(ref)
    payload = json.loads(fetched.decode("utf-8"))
    assert payload["kind"] == "formal_witness"
    assert payload["proof"] == "theorem t : 1 = 1 := by rfl"
    assert payload["compile_log"]["exit_code"] == 0


def test_witness_hash_is_stable_across_writes(tmp_path: pathlib.Path) -> None:
    """Same evidence → same canonical bytes → same sha256 (T-02-20 re-checkability)."""
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)

    ref1 = writer.write_formal_witness(proof="p", exit_code=0, stdout="", stderr="")
    ref2 = writer.write_formal_witness(proof="p", exit_code=0, stdout="", stderr="")
    assert ref1.hash == ref2.hash


def test_executable_witness_round_trips(tmp_path: pathlib.Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)
    ref = writer.write_executable_witness(
        code="def f(): return 1",
        test="def test_f(): assert f() == 1",
        report={"tests": [{"nodeid": "t::ok", "outcome": "passed"}], "exitcode": 0},
    )
    payload = json.loads(store.get(ref).decode("utf-8"))
    assert payload["kind"] == "executable_witness"
    assert payload["report"]["exitcode"] == 0


def test_executable_witness_hash_is_stable_across_writes(tmp_path: pathlib.Path) -> None:
    """Same evidence → same sha256 for the executable witness too (T-02-20).

    The executable payload embeds a nested ``report`` dict, where canonical
    (sorted-key) serialization matters most — guard it explicitly, not just the
    formal witness.
    """
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)
    report = {"tests": [{"nodeid": "t::ok", "outcome": "passed"}], "exitcode": 0}
    ref1 = writer.write_executable_witness(code="c", test="t", report=report)
    ref2 = writer.write_executable_witness(code="c", test="t", report=report)
    assert ref1.hash == ref2.hash


def test_weak_witness_round_trips(tmp_path: pathlib.Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)
    ref = writer.write_weak_witness(prompt="q", completion="a", score=0.91)
    payload = json.loads(store.get(ref).decode("utf-8"))
    assert payload["kind"] == "weak_witness"
    assert payload["score"] == 0.91


def test_weak_witness_hash_is_stable_across_writes(tmp_path: pathlib.Path) -> None:
    """Same evidence → same sha256 for the weak witness too (T-02-20)."""
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)
    ref1 = writer.write_weak_witness(prompt="q", completion="a", score=0.91)
    ref2 = writer.write_weak_witness(prompt="q", completion="a", score=0.91)
    assert ref1.hash == ref2.hash


def test_executable_witness_hash_is_stable_across_runtime_metadata(
    tmp_path: pathlib.Path,
) -> None:
    """Two runs with the same logical test result but different runtime metadata
    (``duration`` / tmp paths) produce the SAME executable witness hash (VERIFY-06 /
    T-02-20). The producer (``SubprocessPytestRunner``) projects the full
    pytest-json-report through ``_canonical_pytest_report`` before it reaches the
    witness writer, so the volatile fields never enter the hashed bytes.
    """
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)

    report1 = _canonical_pytest_report({
        "tests": [{"nodeid": "t::ok", "outcome": "passed"}],
        "exitcode": 0,
        "duration": 0.123,
        "root": "/tmp/pytest-abc123",
        "environment": {"Python": "3.11.0"},
    })
    report2 = _canonical_pytest_report({
        "tests": [{"nodeid": "t::ok", "outcome": "passed"}],
        "exitcode": 0,
        "duration": 0.999,
        "root": "/tmp/pytest-def456",
        "environment": {"Python": "3.11.7"},
    })

    ref1 = writer.write_executable_witness(code="c", test="t", report=report1)
    ref2 = writer.write_executable_witness(code="c", test="t", report=report2)
    assert ref1.hash == ref2.hash


# ===========================================================================
# FormalVerifier wired with a WitnessWriter (end-to-end VERIFY-06)
# ===========================================================================
def test_formal_pass_sets_retrievable_witness(tmp_path: pathlib.Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)
    verifier = FormalVerifier(FakeLeanRunner(exit_code=0), witness_writer=writer)

    result = verifier.verify("theorem t : 1 = 1 := by rfl", _formal_spec())

    assert result.verdict is Verdict.PASS
    assert result.witness is not None
    assert result.witness.hash  # stable sha256
    # The witness is retrievable and carries the proof source (D-09).
    payload = json.loads(store.get(result.witness).decode("utf-8"))
    assert payload["proof"] == "theorem t : 1 = 1 := by rfl"
    assert payload["compile_log"]["exit_code"] == 0


def test_formal_fail_writes_no_witness(tmp_path: pathlib.Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    writer = WitnessWriter(store)
    verifier = FormalVerifier(FakeLeanRunner(exit_code=1, stderr="error: nope"), witness_writer=writer)

    result = verifier.verify("theorem t : 1 = 2 := by rfl", _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.witness is None  # only a PASS writes a witness


def test_formal_pass_without_writer_has_no_witness() -> None:
    """A pass still emits a correct result when no writer is wired (witness optional).

    Candidate matches the spec's statement (``: 1 = 1``) so it clears the #1
    statement-preservation gate and reaches the clean-compile PASS.
    """
    result = FormalVerifier(FakeLeanRunner(exit_code=0)).verify(
        "theorem t : 1 = 1 := by rfl", _formal_spec()
    )
    assert result.verdict is Verdict.PASS
    assert result.witness is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
