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
    Budget,
    CostProgressRecord,
    TrajectoryEvent,
    VerifierResult,
)
from alphaapollo.schema.refs import ProvenanceRef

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
