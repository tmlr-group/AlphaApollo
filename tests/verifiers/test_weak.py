"""Structural invariants for the trust-1 advisory ``WeakVerifier`` (VERIFY-04 / D-07).

Post-D-17b the weak layer is a Qwen3-4B-Instruct-2507 LLM **step-judge** over an injected
``JudgeClient`` (the behaviour suite is ``test_weak_judge.py``). This module keeps
the two load-bearing STRUCTURAL invariants that must hold regardless of the judge:

  - the trust cap: every result (pass included) is ``trust_level == 1`` so a weak
    pass can never alone certify a verified solve (D-07 / threat T-02-12);
  - never-raises: any judge failure / malformed verdict → ``INCONCLUSIVE``
    (VERIFY-04 / threat T-02-13), ``verify`` never raises across its boundary.

Runs GPU/Ray-free against the CPU ``FakeJudgeClient`` from
``tests/verifiers/conftest.py``.
"""

from __future__ import annotations

import pathlib

import pytest

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec
from alphaapollo.verifiers.weak import WeakVerifier

# Import the CPU fake from the verifier conftest (no GPU/Ray).
from tests.verifiers.conftest import FakeJudgeClient

_WEAK_SOURCE = pathlib.Path("alphaapollo/verifiers/weak.py").read_text(encoding="utf-8")


def _spec(statement: str = "What is 2 + 2?") -> ProblemSpec:
    """A minimal valid frozen ProblemSpec for the weak layer."""
    return ProblemSpec(problem_statement=statement, domain=Domain.MATH)


# ---------------------------------------------------------------------------
# Trust cap (D-07 / T-02-12) — a weak result can never certify a solve
# ---------------------------------------------------------------------------
def test_trust_level_is_one_on_pass() -> None:
    result = WeakVerifier(judge=FakeJudgeClient({"converged": True})).verify("ok", _spec())
    assert result.verdict is Verdict.PASS
    assert result.layer is VerifierLayer.WEAK
    assert result.trust_level == 1  # advisory-only — never >= 2 (structural FP=0)


def test_trust_level_is_one_on_fail_and_inconclusive() -> None:
    fail = WeakVerifier(
        judge=FakeJudgeClient({"converged": False, "wrong_step": 1, "step_feedback": "bad"})
    ).verify("x", _spec())
    inconclusive = WeakVerifier(judge=FakeJudgeClient(raises=True)).verify("x", _spec())
    assert fail.verdict is Verdict.FAIL
    assert fail.trust_level == 1
    assert inconclusive.verdict is Verdict.INCONCLUSIVE
    assert inconclusive.trust_level == 1


# ---------------------------------------------------------------------------
# Never-raises (VERIFY-04 / T-02-13)
# ---------------------------------------------------------------------------
def test_judge_exception_yields_inconclusive_not_raise() -> None:
    verifier = WeakVerifier(judge=FakeJudgeClient(raises=True))
    result = verifier.verify("anything", _spec())  # must NOT raise
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 1
    assert result.score == 0.0
    assert result.false_positive_risk == 1.0


def test_none_candidate_does_not_raise() -> None:
    # A None candidate is str-coerced before the judge sees it (the verifier never
    # passes a raw None through), so verify must NOT raise — it yields a normal
    # advisory verdict at trust 1.
    verifier = WeakVerifier(judge=FakeJudgeClient({"converged": True}))
    result = verifier.verify(None, _spec())  # must NOT raise
    assert result.verdict in (Verdict.PASS, Verdict.FAIL, Verdict.INCONCLUSIVE)
    assert result.trust_level == 1


def test_judge_that_chokes_on_solution_is_absorbed_to_inconclusive() -> None:
    # A judge that itself raises on the (coerced) solution is absorbed into
    # INCONCLUSIVE by the never-raise boundary.
    def _explode(problem: str, solution: str, steps: list[str] | None) -> dict:
        raise ValueError("judge cannot handle this solution")

    verifier = WeakVerifier(judge=FakeJudgeClient(judge_fn=_explode))
    result = verifier.verify("x", _spec())
    assert result.verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("garbage", ["", "\x00\x01garbage", "🙂" * 100, "}{][)("])
def test_malformed_text_never_raises(garbage: str) -> None:
    # Even with garbage text and a converged judge, no exception escapes.
    verifier = WeakVerifier(judge=FakeJudgeClient({"converged": True}))
    result = verifier.verify(garbage, _spec())
    assert result.verdict in (Verdict.PASS, Verdict.FAIL, Verdict.INCONCLUSIVE)


# ---------------------------------------------------------------------------
# Source assertions (acceptance criteria)
# ---------------------------------------------------------------------------
def test_source_uses_weak_layer_enum() -> None:
    assert "VerifierLayer.WEAK" in _WEAK_SOURCE


def test_source_has_try_except_returning_inconclusive() -> None:
    assert "try:" in _WEAK_SOURCE
    assert "except" in _WEAK_SOURCE
    assert "Verdict.INCONCLUSIVE" in _WEAK_SOURCE


def test_source_pins_trust_at_one() -> None:
    # The weak layer must structurally pin trust at 1 (no trust_level=2 anywhere).
    assert "trust_level=2" not in _WEAK_SOURCE
