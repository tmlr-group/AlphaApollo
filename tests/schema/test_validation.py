"""Schema validation suite — SCHEMA-04 (validation rules) + SCHEMA-05 (arithmetic).

Covers (Success Criteria 2 + 4):
  SCHEMA-04 (fail-loud validation):
    (a) test_trust_level_upper_bound_rejected : trust_level=5 raises
    (b) test_trust_level_negative_rejected     : trust_level=-1 raises
    (c) test_verdict_enum_rejected             : verdict="maybe" raises
    (d) test_negative_budget_rejected          : Budget(max_tool_calls=-1) raises
    (e) test_negative_budget_float_rejected    : Budget(max_dollars=-1.0) raises
    (f) test_extra_field_forbidden             : unknown field raises (extra="forbid")
    (g) test_naive_datetime_rejected           : naive datetime raises (D-04 UTC)
    (h) test_validate_assignment_rejects_bad   : in-place bad assignment raises
    (i) test_trajectory_event_type_has_16      : len(TrajectoryEventType) == 16
    (j) test_verdict_values_exact              : Verdict == {pass, fail, inconclusive}
    (k) test_budget_per_branch_caps_flexible   : per_branch_caps holds token cap + count
  SCHEMA-05 (budget arithmetic):
    (l) test_cost_deltas_sum_to_total          : summed per-step deltas == session total
    (m) test_budget_consumed_fraction_derivable: fraction present + derivable
    (n) test_b_exhaustion_detectable           : fraction >= 1.0 -> is_exhausted

No GPU/network. Run:  pytest tests/schema/test_validation.py -q
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from alphaapollo.schema.enums import TrajectoryEventType, Verdict, VerifierLayer
from alphaapollo.schema.models import (
    BranchState,
    Budget,
    CostProgressRecord,
    SolutionPackage,
    TrajectoryEvent,
    VerifierResult,
)
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef, TrajectoryRef

_UTC_NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _valid_verifier_kwargs(**overrides):
    base = dict(
        verifier_id="v0",
        layer=VerifierLayer.WEAK,
        trust_level=1,
        verdict=Verdict.PASS,
        score=1.0,
    )
    base.update(overrides)
    return base


# --- SCHEMA-04 -------------------------------------------------------------
def test_trust_level_upper_bound_rejected():
    """(a) trust_level above 4 must raise (constrained int 0-4)."""
    with pytest.raises(ValidationError):
        VerifierResult(**_valid_verifier_kwargs(trust_level=5))


def test_trust_level_negative_rejected():
    """(b) negative trust_level must raise."""
    with pytest.raises(ValidationError):
        VerifierResult(**_valid_verifier_kwargs(trust_level=-1))


def test_verdict_enum_rejected():
    """(c) verdict outside {pass,fail,inconclusive} must raise."""
    with pytest.raises(ValidationError):
        VerifierResult(**_valid_verifier_kwargs(verdict="maybe"))


def test_negative_budget_rejected():
    """(d) Budget(max_tool_calls=-1) must raise (ge=0)."""
    with pytest.raises(ValidationError):
        Budget(max_tool_calls=-1)


def test_negative_budget_float_rejected():
    """(e) negative float cap must raise (ge=0)."""
    with pytest.raises(ValidationError):
        Budget(max_dollars=-1.0)


def test_extra_field_forbidden():
    """(f) unknown field must raise (extra='forbid', D-02)."""
    with pytest.raises(ValidationError):
        VerifierResult(**_valid_verifier_kwargs(unknown_field="x"))


def test_naive_datetime_rejected():
    """(g) naive (tz-unaware) datetime must raise (AwareDatetime, D-04)."""
    with pytest.raises(ValidationError):
        TrajectoryEvent(
            type=TrajectoryEventType.TOOL_CALLED,
            event_id="e",
            session_id="s",
            timestamp=datetime(2024, 1, 1, 12, 0, 0),  # naive
            provenance=ProvenanceRef(id="p"),
        )


def test_validate_assignment_rejects_bad(builders):
    """(h) in-place assignment of a bad value must re-validate and raise (D-02)."""
    vr = builders.verifier_result()
    with pytest.raises(ValidationError):
        vr.trust_level = 99


def test_trajectory_event_type_has_16():
    """(i) TrajectoryEventType has exactly 16 members (§3.6, frozen)."""
    assert len(list(TrajectoryEventType)) == 16


def test_verdict_values_exact():
    """(j) Verdict values are exactly {pass, fail, inconclusive} (§3.4)."""
    assert {v.value for v in Verdict} == {"pass", "fail", "inconclusive"}


def test_budget_per_branch_caps_flexible():
    """(k) per_branch_caps expresses per-branch token cap AND a branch count (OQ-2)."""
    b = Budget(
        max_tool_calls=8,
        per_branch_caps={"branch_count": 8, "max_tokens_per_branch": 4000},
    )
    assert b.per_branch_caps["branch_count"] == 8
    assert b.per_branch_caps["max_tokens_per_branch"] == 4000


# --- SCHEMA-05 -------------------------------------------------------------
def test_cost_deltas_sum_to_total(builders):
    """(l) field-wise sum of per-step deltas equals the constructed session total."""
    deltas = [
        builders.cost_record(tokens=10, tool_calls=1, budget_consumed_fraction=0.1),
        builders.cost_record(tokens=20, tool_calls=2, budget_consumed_fraction=0.2),
        builders.cost_record(tokens=30, tool_calls=0, budget_consumed_fraction=0.3),
    ]
    total = CostProgressRecord()
    for d in deltas:
        total = total + d  # exercises __add__ / add()

    assert total.tokens == sum(d.tokens for d in deltas)
    assert total.tool_calls == sum(d.tool_calls for d in deltas)
    assert abs(total.budget_consumed_fraction - sum(d.budget_consumed_fraction for d in deltas)) < 1e-9


def test_budget_consumed_fraction_derivable(builders):
    """(m) budget_consumed_fraction is present and tracks fractional spend."""
    rec = builders.cost_record(budget_consumed_fraction=0.5)
    assert hasattr(rec, "budget_consumed_fraction")
    assert rec.budget_consumed_fraction == 0.5
    assert not rec.is_exhausted


def test_b_exhaustion_detectable(builders):
    """(n) B-exhaustion (fraction >= 1.0) is detectable via is_exhausted."""
    a = builders.cost_record(budget_consumed_fraction=0.6)
    b = builders.cost_record(budget_consumed_fraction=0.6)
    assert (a + b).budget_consumed_fraction >= 1.0
    assert (a + b).is_exhausted
    assert CostProgressRecord(budget_consumed_fraction=1.0).is_exhausted


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))


# ---------------------------------------------------------------------------
# Regression tests for WR-01 / WR-02 / WR-03 / IN-06 fixes
# ---------------------------------------------------------------------------


class TestWR01BoolRejected:
    """WR-01: bool values must not silently coerce to int in trust_level or Budget caps."""

    def test_trust_level_rejects_true(self):
        """trust_level=True (which is int(1)) must raise."""
        with pytest.raises(ValidationError):
            VerifierResult(**_valid_verifier_kwargs(trust_level=True))

    def test_trust_level_rejects_false(self):
        """trust_level=False (which is int(0)) must raise."""
        with pytest.raises(ValidationError):
            VerifierResult(**_valid_verifier_kwargs(trust_level=False))

    def test_budget_max_tool_calls_rejects_true(self):
        """Budget(max_tool_calls=True) must raise."""
        with pytest.raises(ValidationError):
            Budget(max_tool_calls=True)

    def test_budget_max_tool_calls_rejects_false(self):
        """Budget(max_tool_calls=False) must raise."""
        with pytest.raises(ValidationError):
            Budget(max_tool_calls=False)

    def test_trust_level_accepts_plain_int(self):
        """Plain int values must still work after StrictInt fix."""
        vr = VerifierResult(**_valid_verifier_kwargs(trust_level=3))
        assert vr.trust_level == 3

    def test_budget_max_tool_calls_accepts_plain_int(self):
        """Plain int values must still work after StrictInt fix."""
        b = Budget(max_tool_calls=8)
        assert b.max_tool_calls == 8


class TestWR02NanInfRejected:
    """WR-02: NaN and inf must be rejected for budget_consumed_fraction."""

    def test_nan_rejected(self):
        """float('nan') must raise."""
        with pytest.raises(ValidationError):
            CostProgressRecord(budget_consumed_fraction=float("nan"))

    def test_positive_inf_rejected(self):
        """float('inf') must raise."""
        with pytest.raises(ValidationError):
            CostProgressRecord(budget_consumed_fraction=float("inf"))

    def test_negative_inf_rejected(self):
        """float('-inf') must raise."""
        with pytest.raises(ValidationError):
            CostProgressRecord(budget_consumed_fraction=float("-inf"))

    def test_finite_zero_ok(self):
        """0.0 is valid (default)."""
        rec = CostProgressRecord(budget_consumed_fraction=0.0)
        assert rec.budget_consumed_fraction == 0.0

    def test_finite_fraction_ok(self):
        """Normal finite fraction is valid."""
        rec = CostProgressRecord(budget_consumed_fraction=0.75)
        assert rec.budget_consumed_fraction == 0.75

    def test_is_exhausted_deterministic_after_fix(self):
        """After NaN rejection, is_exhausted is always deterministic."""
        rec = CostProgressRecord(budget_consumed_fraction=1.0)
        assert rec.is_exhausted is True
        rec2 = CostProgressRecord(budget_consumed_fraction=0.5)
        assert rec2.is_exhausted is False


class TestWR03ProbabilityBounds:
    """WR-03: genuine probability fields must be constrained to [0.0, 1.0].

    Per reviewer feedback, ProbabilityFloat applies ONLY to true probabilities
    (confidence, false_positive_risk). score / priority / est_value_of_continuation
    are intentionally unbounded (HLD §3) and tested separately below.
    """

    # --- VerifierResult.false_positive_risk (genuine probability) ---
    def test_false_positive_risk_above_1_rejected(self):
        with pytest.raises(ValidationError):
            VerifierResult(**_valid_verifier_kwargs(false_positive_risk=2.0))

    def test_false_positive_risk_negative_rejected(self):
        with pytest.raises(ValidationError):
            VerifierResult(**_valid_verifier_kwargs(false_positive_risk=-0.01))

    def test_false_positive_risk_boundary_ok(self):
        vr = VerifierResult(**_valid_verifier_kwargs(false_positive_risk=1.0))
        assert vr.false_positive_risk == 1.0

    # --- SolutionPackage.confidence (genuine probability) ---
    def test_confidence_above_1_rejected(self):
        with pytest.raises(ValidationError):
            SolutionPackage(
                final_answer="42",
                reasoning_summary="test",
                trajectory_summary=TrajectoryRef(id="t"),
                confidence=1.5,
            )

    def test_confidence_negative_rejected(self):
        with pytest.raises(ValidationError):
            SolutionPackage(
                final_answer="42",
                reasoning_summary="test",
                trajectory_summary=TrajectoryRef(id="t"),
                confidence=-0.1,
            )

    def test_confidence_boundary_ok(self):
        pkg = SolutionPackage(
            final_answer="42",
            reasoning_summary="test",
            trajectory_summary=TrajectoryRef(id="t"),
            confidence=0.95,
        )
        assert pkg.confidence == 0.95

    # --- score / priority / est_value_of_continuation: intentionally unbounded ---
    def test_verifier_score_above_1_accepted(self):
        """score is domain-specific; values > 1.0 are legal (HLD §3.4)."""
        vr = VerifierResult(**_valid_verifier_kwargs(score=1.5))
        assert vr.score == 1.5

    def test_branch_priority_above_1_accepted(self):
        """priority is scheduler-scale; values > 1.0 are legal (HLD §3.3)."""
        bs = BranchState(branch_id="b0", priority=2.5)
        assert bs.priority == 2.5

    def test_est_value_above_1_accepted(self):
        """est_value_of_continuation is a marginal-prob-per-unit-budget rate;
        it legitimately exceeds 1.0 (HLD §3.3)."""
        bs = BranchState(branch_id="b0", est_value_of_continuation=1.2)
        assert bs.est_value_of_continuation == 1.2


class TestIN06ClampedFraction:
    """IN-06: clamped_fraction property + delta-vs-total semantics."""

    def test_clamped_fraction_below_1(self):
        """clamped_fraction returns the raw value when < 1.0."""
        rec = CostProgressRecord(budget_consumed_fraction=0.3)
        assert rec.clamped_fraction == 0.3

    def test_clamped_fraction_at_1(self):
        """clamped_fraction returns 1.0 when exactly at budget."""
        rec = CostProgressRecord(budget_consumed_fraction=1.0)
        assert rec.clamped_fraction == 1.0

    def test_clamped_fraction_above_1(self):
        """clamped_fraction caps at 1.0 when summed deltas exceed budget."""
        rec = CostProgressRecord(budget_consumed_fraction=1.5)
        assert rec.clamped_fraction == 1.0
        assert rec.budget_consumed_fraction == 1.5  # raw is unmodified

    def test_clamped_fraction_from_summed_deltas(self):
        """Summing per-step deltas can exceed 1.0; clamped_fraction caps it."""
        a = CostProgressRecord(budget_consumed_fraction=0.6)
        b = CostProgressRecord(budget_consumed_fraction=0.6)
        total = a + b
        assert total.budget_consumed_fraction == 1.2  # raw sum
        assert total.clamped_fraction == 1.0  # clamped
        assert total.is_exhausted  # still detected

    def test_delta_vs_total_semantics(self):
        """Each record is a delta; add() produces a running total."""
        step1 = CostProgressRecord(tokens=100, budget_consumed_fraction=0.2)
        step2 = CostProgressRecord(tokens=50, budget_consumed_fraction=0.3)
        total = step1 + step2
        assert total.tokens == 150  # additive
        assert total.budget_consumed_fraction == 0.5  # additive
        assert not total.is_exhausted


class TestCostProgressRecordHardening:
    """WR-01/02 completion on CostProgressRecord: bool coercion, negatives, and
    non-finite floats rejected on ALL fields (not just budget_consumed_fraction).

    These are behavioral guards — the JSON-schema drift test does not serialize
    field_validators, so removing the finite check would leave drift green;
    these tests catch it directly.
    """

    def test_int_counter_rejects_bool(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(tokens=True)
        with pytest.raises(ValidationError):
            CostProgressRecord(tool_calls=False)

    def test_int_counter_rejects_negative(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(tokens=-1)
        with pytest.raises(ValidationError):
            CostProgressRecord(verifier_calls=-5)

    def test_int_counter_accepts_plain_int(self):
        rec = CostProgressRecord(tokens=10, tool_calls=3)
        assert rec.tokens == 10 and rec.tool_calls == 3

    def test_float_field_rejects_inf(self):
        for field in ("wall_clock_s", "gpu_s", "cpu_s", "sandbox_time_s",
                      "branch_progress_score"):
            with pytest.raises(ValidationError):
                CostProgressRecord(**{field: float("inf")})

    def test_float_field_rejects_nan(self):
        for field in ("wall_clock_s", "gpu_s", "cpu_s", "sandbox_time_s",
                      "branch_progress_score"):
            with pytest.raises(ValidationError):
                CostProgressRecord(**{field: float("nan")})

    def test_duration_float_rejects_negative(self):
        with pytest.raises(ValidationError):
            CostProgressRecord(wall_clock_s=-0.1)

    def test_trust_level_improvement_allows_negative_but_not_bool(self):
        # A trust delta may regress (negative ok); StrictInt still bars bool.
        rec = CostProgressRecord(trust_level_improvement=-1)
        assert rec.trust_level_improvement == -1
        with pytest.raises(ValidationError):
            CostProgressRecord(trust_level_improvement=True)

    def test_valid_record_still_constructs(self):
        rec = CostProgressRecord(
            tokens=100, wall_clock_s=1.5, gpu_s=0.0,
            trust_level_improvement=2, branch_progress_score=-0.5,
        )
        assert rec.tokens == 100 and rec.branch_progress_score == -0.5
