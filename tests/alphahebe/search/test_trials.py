"""Contracts for artifact-neutral bounded search trials."""

import pytest

from alphahebe.search import TrialBudget


def test_trial_budget_accepts_zero_and_positive_limits() -> None:
    assert TrialBudget(0).max_trials == 0
    assert TrialBudget(3).max_trials == 3


@pytest.mark.parametrize("value", [-1, True, 1.5, "2"])
def test_trial_budget_rejects_invalid_limits(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        TrialBudget(value)  # type: ignore[arg-type]
