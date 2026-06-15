"""Regression tests for WR-01/02/03 schema validation fixes (Issue #5).

WR-01: bool must not coerce to int on StrictInt fields.
WR-02: NaN/inf must be rejected on budget_consumed_fraction (defeats is_exhausted).
WR-03: probability fields (false_positive_risk, confidence) must be in [0.0, 1.0].
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from alphaapollo.schema.models import (
    Budget,
    CostProgressRecord,
    SolutionPackage,
    TrustLevel,
    VerifierResult,
)
from alphaapollo.schema.refs import TrajectoryRef


# ---------------------------------------------------------------------------
# WR-01: bool coercion rejected on StrictInt fields
# ---------------------------------------------------------------------------

class TestWR01BoolRejection:
    def test_trust_level_rejects_bool(self):
        with pytest.raises(ValidationError, match="int_type"):
            VerifierResult(
                verifier_id="v", layer="weak", trust_level=True,
                verdict="pass", score=0.5,
            )

    def test_budget_max_tool_calls_rejects_bool(self):
        with pytest.raises(ValidationError, match="int_type"):
            Budget(max_tool_calls=True)

    def test_cost_tokens_rejects_bool(self):
        with pytest.raises(ValidationError, match="int_type"):
            CostProgressRecord(tokens=True)

    def test_cost_tool_calls_rejects_bool(self):
        with pytest.raises(ValidationError, match="int_type"):
            CostProgressRecord(tool_calls=False)

    def test_trust_level_accepts_valid_int(self):
        vr = VerifierResult(
            verifier_id="v", layer="weak", trust_level=2, verdict="pass", score=0.5,
        )
        assert vr.trust_level == 2

    def test_trust_level_rejects_out_of_range(self):
        with pytest.raises(ValidationError):
            VerifierResult(
                verifier_id="v", layer="weak", trust_level=5, verdict="pass", score=0.5,
            )


# ---------------------------------------------------------------------------
# WR-02: NaN/inf rejected on budget_consumed_fraction (defeats is_exhausted)
# ---------------------------------------------------------------------------

class TestWR02NonFiniteRejection:
    def test_budget_consumed_fraction_rejects_nan(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(budget_consumed_fraction=float("nan"))

    def test_budget_consumed_fraction_rejects_inf(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(budget_consumed_fraction=float("inf"))

    def test_budget_consumed_fraction_rejects_neg_inf(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(budget_consumed_fraction=float("-inf"))

    def test_wall_clock_s_rejects_nan(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(wall_clock_s=float("nan"))

    def test_gpu_s_rejects_inf(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(gpu_s=float("inf"))

    def test_is_exhausted_correct_with_valid_fraction(self):
        assert CostProgressRecord(budget_consumed_fraction=1.0).is_exhausted is True
        assert CostProgressRecord(budget_consumed_fraction=0.99).is_exhausted is False

    def test_score_rejects_nan(self):
        with pytest.raises(ValidationError):
            VerifierResult(
                verifier_id="v", layer="weak", trust_level=0,
                verdict="pass", score=float("nan"),
            )


# ---------------------------------------------------------------------------
# WR-03: probability fields constrained to [0.0, 1.0]
# ---------------------------------------------------------------------------

class TestWR03ProbabilityBounds:
    def test_false_positive_risk_rejects_above_one(self):
        with pytest.raises(ValidationError):
            VerifierResult(
                verifier_id="v", layer="weak", trust_level=0,
                verdict="pass", score=0.5, false_positive_risk=1.1,
            )

    def test_false_positive_risk_rejects_negative(self):
        with pytest.raises(ValidationError):
            VerifierResult(
                verifier_id="v", layer="weak", trust_level=0,
                verdict="pass", score=0.5, false_positive_risk=-0.1,
            )

    def test_false_positive_risk_accepts_boundary_values(self):
        for v in (0.0, 1.0):
            vr = VerifierResult(
                verifier_id="v", layer="weak", trust_level=0,
                verdict="pass", score=0.5, false_positive_risk=v,
            )
            assert vr.false_positive_risk == v

    def test_confidence_rejects_above_one(self):
        tref = TrajectoryRef(session_id="s", event_count=0)
        with pytest.raises(ValidationError):
            SolutionPackage(
                final_answer="42", reasoning_summary="r",
                trajectory_summary=tref, confidence=1.5,
            )

    def test_confidence_rejects_negative(self):
        tref = TrajectoryRef(session_id="s", event_count=0)
        with pytest.raises(ValidationError):
            SolutionPackage(
                final_answer="42", reasoning_summary="r",
                trajectory_summary=tref, confidence=-0.01,
            )

    def test_confidence_accepts_boundary_values(self):
        tref = TrajectoryRef(session_id="s", event_count=0)
        for v in (0.0, 1.0):
            pkg = SolutionPackage(
                final_answer="42", reasoning_summary="r",
                trajectory_summary=tref, confidence=v,
            )
            assert pkg.confidence == v


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q"]))
