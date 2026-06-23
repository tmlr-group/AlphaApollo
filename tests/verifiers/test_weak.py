"""Behaviour tests for the trust-1 advisory ``WeakVerifier`` (VERIFY-04 / D-07).

Runs GPU/Ray-free against the CPU ``FakeScorer`` from
``tests/verifiers/conftest.py``. The load-bearing assertions:

  - never-raises on malformed / ``None`` / scorer-error input -> ``INCONCLUSIVE``
    (VERIFY-04 / threat T-02-13);
  - the trust cap: every result (pass included) is ``trust_level == 1`` so a weak
    pass can never alone certify a verified solve (D-07 / threat T-02-12);
  - threshold routing: ``score >= threshold`` -> PASS, else FAIL; score is a float;
  - source assertions: ``VerifierLayer.WEAK`` + a try/except returning INCONCLUSIVE.
"""

from __future__ import annotations

import pathlib

import pytest

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec
from alphaapollo.verifiers.weak import WeakVerifier

# Import the CPU fakes from the verifier conftest (no GPU/Ray).
from tests.verifiers.conftest import FakeScorer

_WEAK_SOURCE = pathlib.Path("alphaapollo/verifiers/weak.py").read_text(encoding="utf-8")


def _spec(statement: str = "What is 2 + 2?") -> ProblemSpec:
    """A minimal valid frozen ProblemSpec for the weak layer."""
    return ProblemSpec(problem_statement=statement, domain=Domain.MATH)


# ---------------------------------------------------------------------------
# Threshold routing + float score
# ---------------------------------------------------------------------------
def test_score_at_or_above_threshold_passes() -> None:
    verifier = WeakVerifier(FakeScorer(constant=0.9), threshold=0.5)
    result = verifier.verify("4", _spec())
    assert result.verdict is Verdict.PASS
    assert result.layer is VerifierLayer.WEAK
    assert isinstance(result.score, float) and result.score == pytest.approx(0.9)


def test_score_below_threshold_fails() -> None:
    verifier = WeakVerifier(FakeScorer(constant=0.1), threshold=0.5)
    result = verifier.verify("nonsense", _spec())
    assert result.verdict is Verdict.FAIL
    assert isinstance(result.score, float) and result.score == pytest.approx(0.1)


def test_exact_threshold_is_inclusive_pass() -> None:
    # score == threshold -> PASS (>= boundary).
    verifier = WeakVerifier(FakeScorer(constant=0.5), threshold=0.5)
    assert verifier.verify("x", _spec()).verdict is Verdict.PASS


def test_scorer_receives_problem_statement_and_candidate() -> None:
    seen: dict[str, str] = {}

    def _capture(prompt: str, completion: str) -> float:
        seen["prompt"] = prompt
        seen["completion"] = completion
        return 1.0

    verifier = WeakVerifier(FakeScorer(score_fn=_capture), threshold=0.5)
    verifier.verify("my-candidate", _spec("the-statement"))
    assert seen == {"prompt": "the-statement", "completion": "my-candidate"}


# ---------------------------------------------------------------------------
# Trust cap (D-07 / T-02-12) — a weak pass can never certify a solve
# ---------------------------------------------------------------------------
def test_trust_level_is_one_on_pass() -> None:
    result = WeakVerifier(FakeScorer(constant=1.0), threshold=0.5).verify("ok", _spec())
    assert result.verdict is Verdict.PASS
    assert result.trust_level == 1  # advisory-only — never >= 2 (structural FP=0)


def test_trust_level_is_one_on_fail_and_inconclusive() -> None:
    fail = WeakVerifier(FakeScorer(constant=0.0), threshold=0.5).verify("x", _spec())
    inconclusive = WeakVerifier(FakeScorer(raises=True), threshold=0.5).verify("x", _spec())
    assert fail.trust_level == 1
    assert inconclusive.trust_level == 1


# ---------------------------------------------------------------------------
# Never-raises (VERIFY-04 / T-02-13)
# ---------------------------------------------------------------------------
def test_scorer_exception_yields_inconclusive_not_raise() -> None:
    verifier = WeakVerifier(FakeScorer(raises=True), threshold=0.5)
    result = verifier.verify("anything", _spec())  # must NOT raise
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 1
    assert result.score == 0.0
    assert result.false_positive_risk == 1.0


def test_none_candidate_does_not_raise() -> None:
    # A scorer that chokes on None must be absorbed into INCONCLUSIVE.
    def _explode(prompt: str, completion: str) -> float:
        return len(completion)  # TypeError when completion is None

    verifier = WeakVerifier(FakeScorer(score_fn=_explode), threshold=0.5)
    result = verifier.verify(None, _spec())
    assert result.verdict is Verdict.INCONCLUSIVE


def test_non_numeric_score_yields_inconclusive() -> None:
    def _bad(prompt: str, completion: str) -> float:
        return "not-a-number"  # type: ignore[return-value]

    verifier = WeakVerifier(FakeScorer(score_fn=_bad), threshold=0.5)
    result = verifier.verify("x", _spec())
    assert result.verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("garbage", ["", "\x00\x01garbage", "🙂" * 100, "}{][)("])
def test_malformed_text_never_raises(garbage: str) -> None:
    # Even with garbage text and a passing scorer, no exception escapes.
    verifier = WeakVerifier(FakeScorer(constant=1.0), threshold=0.5)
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
