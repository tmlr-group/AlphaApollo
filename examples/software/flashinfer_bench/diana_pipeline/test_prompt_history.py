import pytest
from prompt_profile import PROFILE, history_indices, validate_history_window


def record(reward, *, valid=True, correct=True):
    return {
        "official_valid": valid,
        "search_reward": reward,
        "feedback": {"all_workloads_correct": correct},
    }


def test_recent_failure_and_best_correct_survive_with_chronological_order():
    records = [
        record(2),
        record(100, valid=False),
        record(30, correct=False),
        record(2),
        record(1),
        record(0, correct=False),
    ]
    assert history_indices({}, records) == list(range(6))
    assert history_indices({"history_window": 2}, records) == [0, 4, 5]
    assert history_indices({"history_window": 1}, records) == [0, 5]
    assert history_indices({"history_window": 9}, records) == list(range(6))
    assert history_indices({"history_window": 2}, []) == []


def test_no_correct_anchor_keeps_recent_failed_attempts():
    records = [record(0, correct=False)] * 5
    assert history_indices({"history_window": 2}, records) == [3, 4]


@pytest.mark.parametrize("window", [0, -1, True, 1.5, "2", None])
def test_invalid_window_rejected(window):
    with pytest.raises(ValueError, match="positive integer"):
        validate_history_window({"history_window": window, "prompt_profile": PROFILE})


def test_window_cannot_silently_change_other_prompt_or_retained_conversation():
    validate_history_window({}, fresh_sessions=False)
    validate_history_window({"history_window": 2, "prompt_profile": PROFILE})
    with pytest.raises(ValueError, match="official prompt profile and fresh sessions"):
        validate_history_window({"history_window": 2})
    with pytest.raises(ValueError, match="official prompt profile and fresh sessions"):
        validate_history_window(
            {"history_window": 2, "prompt_profile": PROFILE}, fresh_sessions=False
        )
