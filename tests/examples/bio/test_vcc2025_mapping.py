from __future__ import annotations

import pytest

from examples.bio.vcc2025_mapping import (
    _deterministic_random_order,
    _score_candidates,
    _softmax_weights,
)


def test_candidate_scoring_excludes_target_self_and_freezes_tie_break() -> None:
    scored, ranked = _score_candidates(
        "TARGET",
        {"TARGET", "B", "A", "NO_EVIDENCE"},
        {
            "TARGET": {"GO:1", "GO:2"},
            "A": {"GO:1"},
            "B": {"GO:2"},
        },
        {},
    )

    by_analog = {item["analog"]: item for item in scored}
    assert by_analog["TARGET"]["eligible"] is False
    assert by_analog["TARGET"]["exclusion"] == "target_self"
    assert by_analog["NO_EVIDENCE"]["exclusion"] == "no_GO_or_STRING_pair_coverage"
    assert [item["analog"] for item in ranked] == ["A", "B"]


def test_random_analog_order_is_deterministic_and_target_specific() -> None:
    candidates = ["A", "B", "C", "D", "E", "F"]
    first = _deterministic_random_order("TARGET", 1729, candidates)
    second = _deterministic_random_order("TARGET", 1729, candidates)
    other_target = _deterministic_random_order("OTHER", 1729, candidates)

    assert first == second
    assert first != other_target
    assert sorted(first[1]) == candidates


def test_similarity_temperature_weights_are_normalized() -> None:
    weights = _softmax_weights([0.2, 0.4, 0.8], 0.5)

    assert sum(weights) == pytest.approx(1.0)
    assert weights[2] > weights[1] > weights[0]
