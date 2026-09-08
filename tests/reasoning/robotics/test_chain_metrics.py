"""Contract tests for CALVIN chain-valued scoring."""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.robotics.chain_metrics import (
    OFFICIAL_CHAIN_LENGTH,
    ChainOutcome,
    aggregate_chain_metrics,
    chain_outcome_from_payload,
)

_CHAIN = (
    "rotate_blue_block_right",
    "move_slider_right",
    "lift_red_block_slider",
    "place_in_slider",
    "turn_off_lightbulb",
)


def _outcome(episode_id: str, completed: int, *, chain: tuple[str, ...] = _CHAIN) -> ChainOutcome:
    attempted = completed if completed == len(chain) else completed + 1
    return ChainOutcome(
        episode_id=episode_id,
        subtasks=chain,
        attempted_subtasks=chain[:attempted],
        subtasks_completed=completed,
    )


def test_score_and_completion_agree_with_the_boolean_contract() -> None:
    partial = _outcome("e0", 3)
    assert partial.score == 3
    assert partial.complete is False

    full = _outcome("e1", OFFICIAL_CHAIN_LENGTH)
    assert full.score == OFFICIAL_CHAIN_LENGTH
    assert full.complete is True


def test_chain_must_stop_at_the_first_failed_subtask() -> None:
    with pytest.raises(ValueError, match="must stop at the first"):
        ChainOutcome(
            episode_id="e0",
            subtasks=_CHAIN,
            # Completed two but attempted four: the protocol forbids continuing
            # past a failure.
            attempted_subtasks=_CHAIN[:4],
            subtasks_completed=2,
        )


def test_attempted_subtasks_must_be_a_prefix_of_the_chain() -> None:
    with pytest.raises(ValueError, match="must be a prefix"):
        ChainOutcome(
            episode_id="e0",
            subtasks=_CHAIN,
            attempted_subtasks=(_CHAIN[1], _CHAIN[0]),
            subtasks_completed=1,
        )


def test_completed_cannot_exceed_the_chain_length() -> None:
    with pytest.raises(ValueError, match="cannot exceed the chain length"):
        ChainOutcome(
            episode_id="e0",
            subtasks=_CHAIN,
            attempted_subtasks=_CHAIN,
            subtasks_completed=6,
        )


def test_average_sequence_length_and_chain_rates_match_the_official_definition() -> None:
    outcomes = [
        _outcome("e0", 0),
        _outcome("e1", 2),
        _outcome("e2", 5),
        _outcome("e3", 5),
    ]
    metrics = aggregate_chain_metrics(outcomes)

    assert metrics.chains == 4
    assert metrics.avg_seq_len == pytest.approx((0 + 2 + 5 + 5) / 4)
    # chain_success_rate[i - 1] is P(score >= i).
    assert metrics.chain_success_rate == pytest.approx((0.75, 0.75, 0.5, 0.5, 0.5))
    assert metrics.score_histogram == (1, 0, 1, 0, 0, 2)

    rendered = metrics.to_json()
    assert rendered["chain_success_rate"]["1"] == pytest.approx(0.75)
    assert rendered["chain_success_rate"]["5"] == pytest.approx(0.5)


def test_five_in_a_row_rate_equals_the_boolean_success_rate() -> None:
    """The existing boolean contract must stay meaningful, not become a new number."""

    outcomes = [_outcome(f"e{index}", index % 6) for index in range(30)]
    metrics = aggregate_chain_metrics(outcomes)
    boolean_rate = sum(item.complete for item in outcomes) / len(outcomes)
    assert metrics.chain_success_rate[-1] == pytest.approx(boolean_rate)


def test_per_task_rates_use_the_attempts_that_actually_reached_the_subtask() -> None:
    """Subtask k is only attempted when 1..k-1 succeeded, so denominators differ."""

    outcomes = [
        _outcome("e0", 0),  # attempts subtask 1 only, fails it
        _outcome("e1", 1),  # completes 1, attempts and fails 2
        _outcome("e2", 5),  # completes all five
    ]
    metrics = aggregate_chain_metrics(outcomes)
    by_task = {item.task: item for item in metrics.tasks}

    first = by_task[_CHAIN[0]]
    assert (first.attempts, first.successes) == (3, 2)
    assert first.success_rate == pytest.approx(2 / 3)

    second = by_task[_CHAIN[1]]
    assert (second.attempts, second.successes) == (2, 1)
    assert second.success_rate == pytest.approx(0.5)

    last = by_task[_CHAIN[4]]
    assert (last.attempts, last.successes) == (1, 1)
    assert last.success_rate == pytest.approx(1.0)

    # A task no chain reached must not appear with a fabricated zero denominator.
    assert set(by_task) == set(_CHAIN)


def test_tasks_never_reached_are_absent_rather_than_scored_zero() -> None:
    metrics = aggregate_chain_metrics([_outcome("e0", 0)])
    assert [item.task for item in metrics.tasks] == [_CHAIN[0]]


def test_mixed_chain_lengths_are_refused() -> None:
    short = ("open_drawer", "close_drawer")
    with pytest.raises(ValueError, match="expect chains of 5 subtasks"):
        aggregate_chain_metrics([_outcome("e0", 1), _outcome("e1", 1, chain=short)])


def test_duplicate_episode_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="duplicate Episode IDs"):
        aggregate_chain_metrics([_outcome("e0", 1), _outcome("e0", 2)])


def test_empty_input_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one chain outcome"):
        aggregate_chain_metrics([])


def test_outcome_is_built_from_the_private_chain_payload() -> None:
    outcome = chain_outcome_from_payload(
        episode_id="e0",
        env_payload={"subtasks": list(_CHAIN)},
        attempted=3,
        completed=2,
    )
    assert outcome.subtasks == _CHAIN
    assert outcome.attempted_subtasks == _CHAIN[:3]
    assert outcome.score == 2


def test_payload_without_a_chain_is_refused() -> None:
    with pytest.raises(ValueError, match="env_payload.subtasks"):
        chain_outcome_from_payload(
            episode_id="e0",
            env_payload={},
            attempted=1,
            completed=0,
        )
