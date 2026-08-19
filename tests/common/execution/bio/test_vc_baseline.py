"""Tests for the deterministic VC-only ranking contract."""

from __future__ import annotations

import math

import pytest

from alphaapollo.common.execution.bio import rank_vc_effects


def test_vc_baseline_ranks_positive_effects_without_absolute_value() -> None:
    result = rank_vc_effects(
        ("negative-extreme", "positive", "tie-b", "tie-a"),
        {
            "negative-extreme": -10.0,
            "positive": 2.0,
            "tie-b": 1.0,
            "tie-a": 1.0,
        },
    )

    assert result.ranking == ("positive", "tie-a", "tie-b", "negative-extreme")
    assert result.to_submission("phenotype").to_wire()[0] == {
        "pert": "positive",
        "pheno": "phenotype",
        "hit_score": 2.0,
    }


@pytest.mark.parametrize(
    ("candidates", "effects", "match"),
    [
        (("G1", "G1"), {"G1": 1.0}, "duplicates"),
        (("G1", "G2"), {"G1": 1.0}, "exactly cover"),
        (("G1",), {"G1": math.nan}, "finite number"),
    ],
)
def test_vc_baseline_rejects_invalid_or_incomplete_evidence(
    candidates: tuple[str, ...], effects: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        rank_vc_effects(candidates, effects)
