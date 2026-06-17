"""FormalVerifier (trust-3 Lean compile-check) + scientific/meta stub tests.

Behavior contracts (VERIFY-02 / D-04/D-05), ALL via the CPU ``FakeLeanRunner``
(no Docker daemon / no Lean image — the real-image path is 02-07, lean-marked):

  - clean compile (exit 0, no ``sorry``/``error:``) → ``PASS`` ``trust_level=3``,
    ``false_positive_risk == 0.0`` (T-02-17 deterministic gold standard).
  - known-bad (exit != 0, or ``error:`` in output) → ``FAIL`` (no crash).
  - broken syntax (a runner that blows up on garbage) → ``FAIL`` WITHOUT raising
    (T-02-18 "no crash").
  - a ``sorry`` warning (incomplete proof) → ``FAIL``.
  - the SMT entry point exists as a no-trust ``INCONCLUSIVE`` stub (D-04).
  - the scientific/meta stubs return ``INCONCLUSIVE`` at ``trust_level=0`` — present
    in the ordering, NO trust contribution (D-05).

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block (mirrors ``tests/schema/test_round_trip.py``).
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.formal import (
    DockerLeanRunner,
    FormalVerifier,
    is_formal_problem,
)
from alphaapollo.verifiers.stubs import MetaVerifier, ScientificVerifier
from tests.verifiers.conftest import FakeLeanRunner

_CLEAN_PROOF = "theorem t : 1 = 1 := by rfl"
_SORRY_PROOF = "theorem t : 1 = 1 := by sorry"


def _formal_spec() -> ProblemSpec:
    """A minimal valid miniF2F-Lean ProblemSpec (domain FORMAL, lean4 criterion)."""
    return ProblemSpec(
        problem_statement="theorem mathd_algebra_001 : 1 = 1",
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem mathd_algebra_001 compiles with no sorry"],
    )


# ===========================================================================
# FormalVerifier — clean compile → PASS trust 3 (VERIFY-02 / T-02-17)
# ===========================================================================
def test_clean_compile_passes_at_trust_three() -> None:
    runner = FakeLeanRunner(exit_code=0, stdout="", stderr="")
    result = FormalVerifier(runner).verify(_CLEAN_PROOF, _formal_spec())

    assert isinstance(result, VerifierResult)
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 3
    assert result.layer is VerifierLayer.FORMAL


def test_clean_pass_has_zero_false_positive_risk() -> None:
    """A clean formal pass is the gold standard: fp_risk floor == 0.0 (D-08)."""
    runner = FakeLeanRunner(exit_code=0)
    result = FormalVerifier(runner).verify(_CLEAN_PROOF, _formal_spec())

    assert result.verdict is Verdict.PASS
    assert result.false_positive_risk == 0.0


# ===========================================================================
# FormalVerifier — known-bad → FAIL (VERIFY-02)
# ===========================================================================
def test_nonzero_exit_fails() -> None:
    runner = FakeLeanRunner(exit_code=1, stderr="some failure")
    result = FormalVerifier(runner).verify("theorem t : 1 = 2 := by rfl", _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.trust_level == 3  # still the formal layer, just a failing verdict


def test_error_marker_fails_even_on_exit_zero() -> None:
    """An ``error:`` in the output is a FAIL even if the driver exits 0 (defensive)."""
    runner = FakeLeanRunner(exit_code=0, stderr="proof.lean:1:0: error: unknown identifier")
    result = FormalVerifier(runner).verify("theorem t := by foo", _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.details.get("reason") == "compile_error"


# ===========================================================================
# FormalVerifier — sorry warning → FAIL (incomplete) (VERIFY-02)
# ===========================================================================
def test_sorry_warning_fails_as_incomplete() -> None:
    runner = FakeLeanRunner(
        exit_code=0,
        stdout="proof.lean:1:0: warning: declaration uses 'sorry'",
    )
    result = FormalVerifier(runner).verify(_SORRY_PROOF, _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.details.get("reason") == "incomplete_sorry"


# ===========================================================================
# FormalVerifier — broken syntax / garbage → FAIL WITHOUT crashing (T-02-18)
# ===========================================================================
def test_broken_syntax_fails_without_crashing() -> None:
    """A runner that raises on garbage must yield a FAIL, NEVER an exception."""

    def _exploding_runner(proof: str) -> tuple[int, str, str]:
        raise RuntimeError("lean process crashed on garbage input")

    # Must not raise — the behavior assertion is that verify() returns, FAIL.
    result = FormalVerifier(_exploding_runner).verify("%%% not lean %%%", _formal_spec())

    assert result.verdict is Verdict.FAIL
    assert result.trust_level == 3
    assert result.details.get("reason") == "runner_failed"


def test_garbage_candidate_does_not_raise() -> None:
    """Even a non-string candidate must be judged FAIL (via the runner) not crash."""
    runner = FakeLeanRunner(exit_code=1, stderr="parse error")
    result = FormalVerifier(runner).verify(object(), _formal_spec())

    assert result.verdict is Verdict.FAIL


def test_none_candidate_does_not_raise() -> None:
    runner = FakeLeanRunner(exit_code=1, stderr="error: empty file")
    result = FormalVerifier(runner).verify(None, _formal_spec())

    assert result.verdict is Verdict.FAIL


# ===========================================================================
# FormalVerifier — candidate coercion (dict / object with .proof)
# ===========================================================================
def test_dict_candidate_proof_field_is_compiled() -> None:
    seen: dict[str, str] = {}

    def _capturing_runner(proof: str) -> tuple[int, str, str]:
        seen["proof"] = proof
        return 0, "", ""

    result = FormalVerifier(_capturing_runner).verify(
        {"proof": _CLEAN_PROOF}, _formal_spec()
    )
    assert result.verdict is Verdict.PASS
    assert seen["proof"] == _CLEAN_PROOF


# ===========================================================================
# FormalVerifier — domain-gating: abstains on a non-FORMAL spec (F3 / VERIFY-02)
# ===========================================================================
def test_non_formal_spec_votes_inconclusive_without_compiling() -> None:
    """The trust-3 formal layer abstains (INCONCLUSIVE) on a non-FORMAL spec.

    Domain-gating is the ``formal.py`` half of the F3 fix (commit ``b4a2b37``): a
    layer votes INCONCLUSIVE outside its domain, so the formal verifier never
    spuriously compiles a CODE/MATH candidate (nor spins up a Lean container). This
    is a regression guard — reverting the ``spec.domain is not Domain.FORMAL``
    early-return makes the runner fire and the candidate get judged, turning this
    RED; it is GREEN on current code. (Complements PR #43's executable-layer guard.)
    """
    called = {"n": 0}

    def _counting_runner(proof: str) -> tuple[int, str, str]:
        called["n"] += 1
        return 0, "", ""

    code_spec = ProblemSpec(
        problem_statement="Implement f.",
        domain=Domain.CODE,
        success_criteria=["pytest suite passes"],
    )
    result = FormalVerifier(_counting_runner).verify(_CLEAN_PROOF, code_spec)

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 3  # still the formal layer — just abstaining
    assert result.layer is VerifierLayer.FORMAL
    assert result.details.get("inapplicable") == "non-formal domain"
    assert called["n"] == 0  # no wasted compile / container spin-up


# ===========================================================================
# SMT stub entry point (D-04)
# ===========================================================================
def test_smt_entry_point_is_inconclusive_stub() -> None:
    runner = FakeLeanRunner(exit_code=0)
    result = FormalVerifier(runner).verify_smt("(assert true)", _formal_spec())

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 0  # no trust contribution — stub only


# ===========================================================================
# Scientific / Meta pass-through stubs (D-05)
# ===========================================================================
def test_scientific_stub_is_inconclusive_no_trust() -> None:
    result = ScientificVerifier().verify("anything", _formal_spec())

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 0  # NO trust contribution (D-05)
    assert result.layer is VerifierLayer.SCIENTIFIC


def test_meta_stub_is_inconclusive_no_trust() -> None:
    result = MetaVerifier().verify("anything", _formal_spec())

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 0  # NO trust contribution (D-05)
    assert result.layer is VerifierLayer.META


def test_stubs_never_pass_or_fail() -> None:
    """A pass-through stub never votes — only ever INCONCLUSIVE (D-05)."""
    for stub in (ScientificVerifier(), MetaVerifier()):
        for candidate in ("", "x", None, object()):
            result = stub.verify(candidate, _formal_spec())
            assert result.verdict is Verdict.INCONCLUSIVE
            assert result.trust_level == 0


# ===========================================================================
# Routing (Pattern 4 / D-13)
# ===========================================================================
def test_is_formal_problem_routes_minif2f() -> None:
    assert is_formal_problem(_formal_spec()) is True


def test_is_formal_problem_rejects_non_formal() -> None:
    aime = ProblemSpec(
        problem_statement="x",
        domain=Domain.MATH,
        success_criteria=["final_answer == 42"],
    )
    assert is_formal_problem(aime) is False


def test_is_formal_problem_rejects_formal_domain_without_lean4_criterion() -> None:
    """FORMAL domain alone is not enough — the lean4-compile criterion is required.

    Guards the second half of the routing predicate (``domain == FORMAL`` AND a
    ``"lean4 … compile"`` success-criterion): a FORMAL spec lacking that criterion
    must NOT route to the formal layer.
    """
    formal_no_lean4 = ProblemSpec(
        problem_statement="prove something",
        domain=Domain.FORMAL,
        success_criteria=["prove it"],
    )
    assert is_formal_problem(formal_no_lean4) is False


# ===========================================================================
# Source / construction assertions
# ===========================================================================
def test_docker_lean_runner_is_constructible() -> None:
    """The prod Docker-backed runner is constructible without a daemon (lazy use)."""
    runner = DockerLeanRunner(sandbox_manager=object())
    assert callable(runner)


# ===========================================================================
# Real-Docker Lean path (lean-marked — needs the built image; runs in 02-07)
# ===========================================================================
@pytest.mark.lean
def test_real_gold_proof_passes_in_image() -> None:  # pragma: no cover - needs Lean image
    pytest.skip("requires the built alphaapollo-lean:v4.24.0 image (02-01 checkpoint / 02-07)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q", "-m", "not lean"]))
