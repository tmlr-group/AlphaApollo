# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Chain-valued scoring for CALVIN LH-MTLC.

Every other robotics grader in this repository is binary, and a CALVIN episode
is not: one chain is five ordered subtasks, the chain stops at the first
failure, and the reported score is the number completed, an integer in ``[0, 5]``.

**Who owns the outcome.** The backend does. Only it sees the per-subtask oracle
verdict, which upstream evaluates by comparing ``env.get_info()`` against the
``start_info`` captured at *that subtask's* start. Neither a grader nor the
metrics layer can recover that from a transcript, so the backend reports
:class:`ChainOutcome` and this module only aggregates.

**How it meets the existing boolean contract.** ``RobotEpisodeStatus.success``,
``EpisodeMetricInput.correct`` and ``SuiteMetrics.success_rate`` stay boolean and
keep their meaning: a chain is "successful" when it is *fully* completed. That
makes the existing suite success rate exactly the official ``chain_sr[5]``, the
five-in-a-row rate, rather than a new quantity that happens to share a name. The
0-5 score is reported alongside it here and never squeezed into the boolean.

**Why per-task rates need their own denominator.** Subtask *k* is attempted only
when subtasks 1..*k*-1 succeeded, so tasks appear in wildly different numbers of
chains. A per-task rate over a fixed 1,000 would be meaningless, so
:class:`ChainTaskMetrics` carries the attempt count it was computed against.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OFFICIAL_CHAIN_LENGTH",
    "ChainOutcome",
    "ChainTaskMetrics",
    "LongHorizonChainMetrics",
    "aggregate_chain_metrics",
]

# evaluate_policy.py builds five-subtask sequences; the reported score is 0-5.
OFFICIAL_CHAIN_LENGTH = 5


def _non_empty(value: object, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


def _non_negative_int(value: object, *, where: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{where} must be a non-negative int")
    return value


@dataclass(frozen=True, slots=True)
class ChainOutcome:
    """One episode's chain result as the backend observed it.

    ``attempted_subtasks`` is the prefix the backend actually ran. Under the
    official protocol the chain aborts at the first failure, so it holds
    ``subtasks_completed`` names when the chain was completed and one more when
    it failed -- the failing subtask included, because a per-task denominator
    has to count the attempt that failed.
    """

    episode_id: str
    subtasks: tuple[str, ...]
    attempted_subtasks: tuple[str, ...]
    subtasks_completed: int

    def __post_init__(self) -> None:
        _non_empty(self.episode_id, where="chain_outcome.episode_id")
        for name in ("subtasks", "attempted_subtasks"):
            value = getattr(self, name)
            if isinstance(value, str) or not isinstance(value, tuple):
                raise TypeError(f"chain_outcome.{name} must be a tuple of subtask names")
            for index, item in enumerate(value):
                _non_empty(item, where=f"chain_outcome.{name}[{index}]")
        if not self.subtasks:
            raise ValueError("chain_outcome.subtasks must not be empty")
        _non_negative_int(self.subtasks_completed, where="chain_outcome.subtasks_completed")
        if self.subtasks_completed > len(self.subtasks):
            raise ValueError(
                "chain_outcome.subtasks_completed cannot exceed the chain length "
                f"{len(self.subtasks)}"
            )
        if len(self.attempted_subtasks) > len(self.subtasks):
            raise ValueError("chain_outcome.attempted_subtasks cannot exceed the chain")
        if self.attempted_subtasks != self.subtasks[: len(self.attempted_subtasks)]:
            raise ValueError(
                "chain_outcome.attempted_subtasks must be a prefix of the chain: the "
                "protocol forbids re-ordering or skipping subtasks"
            )
        # Completed + at most the one that failed. Anything else means the
        # backend continued past a failure, which changes the benchmark.
        expected = (
            self.subtasks_completed
            if self.subtasks_completed == len(self.subtasks)
            else self.subtasks_completed + 1
        )
        if len(self.attempted_subtasks) != expected:
            raise ValueError(
                f"chain_outcome attempted {len(self.attempted_subtasks)} subtasks after "
                f"completing {self.subtasks_completed}; the chain must stop at the first "
                "failed subtask"
            )

    @property
    def score(self) -> int:
        """Return the official 0-5 outcome for this chain."""

        return self.subtasks_completed

    @property
    def complete(self) -> bool:
        """Return the boolean the shared episode contract records as success."""

        return self.subtasks_completed == len(self.subtasks)


@dataclass(frozen=True, slots=True)
class ChainTaskMetrics:
    """One subtask's success rate over the chains that actually reached it."""

    task: str
    attempts: int
    successes: int

    @property
    def success_rate(self) -> float | None:
        return self.successes / self.attempts if self.attempts else None

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "task": self.task,
            "attempts": self.attempts,
            "successes": self.successes,
        }
        if self.success_rate is not None:
            result["success_rate"] = self.success_rate
        return result


@dataclass(frozen=True, slots=True)
class LongHorizonChainMetrics:
    """The official LH-MTLC report for one set of chains."""

    chains: int
    chain_length: int
    avg_seq_len: float
    chain_success_rate: tuple[float, ...]
    score_histogram: tuple[int, ...]
    tasks: tuple[ChainTaskMetrics, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "chains": self.chains,
            "chain_length": self.chain_length,
            "avg_seq_len": self.avg_seq_len,
            # chain_success_rate[i - 1] is P(score >= i), the official
            # "i instructions in a row" number.
            "chain_success_rate": {
                str(index + 1): rate for index, rate in enumerate(self.chain_success_rate)
            },
            "score_histogram": {
                str(score): count for score, count in enumerate(self.score_histogram)
            },
            "tasks": {item.task: item.to_json() for item in self.tasks},
        }


def aggregate_chain_metrics(
    outcomes: Sequence[ChainOutcome],
    *,
    chain_length: int = OFFICIAL_CHAIN_LENGTH,
) -> LongHorizonChainMetrics:
    """Report average successful sequence length, chain rates, and per-task rates.

    ``chain_length`` is required to agree with every outcome: mixing chain
    lengths would silently change what ``avg_seq_len`` means.
    """

    if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, Sequence):
        raise TypeError("outcomes must be a sequence")
    records = tuple(outcomes)
    if not records:
        raise ValueError("chain metrics require at least one chain outcome")
    if any(not isinstance(item, ChainOutcome) for item in records):
        raise TypeError("outcomes must contain ChainOutcome values")
    if type(chain_length) is not int or chain_length < 1:
        raise ValueError("chain_length must be a positive int")
    mismatched = {len(item.subtasks) for item in records} - {chain_length}
    if mismatched:
        raise ValueError(
            f"chain metrics expect chains of {chain_length} subtasks, found {sorted(mismatched)}"
        )
    if len({item.episode_id for item in records}) != len(records):
        raise ValueError("chain metrics contain duplicate Episode IDs")

    scores = [item.score for item in records]
    histogram = [0] * (chain_length + 1)
    for score in scores:
        histogram[score] += 1

    # P(score >= i) for i in 1..chain_length, the official "i in a row" rates.
    chain_success_rate = tuple(
        sum(1 for score in scores if score >= threshold) / len(records)
        for threshold in range(1, chain_length + 1)
    )

    attempts: Counter[str] = Counter()
    successes: Counter[str] = Counter()
    for item in records:
        for position, name in enumerate(item.attempted_subtasks):
            attempts[name] += 1
            if position < item.subtasks_completed:
                successes[name] += 1

    return LongHorizonChainMetrics(
        chains=len(records),
        chain_length=chain_length,
        avg_seq_len=sum(scores) / len(records),
        chain_success_rate=chain_success_rate,
        score_histogram=tuple(histogram),
        tasks=tuple(
            ChainTaskMetrics(task=name, attempts=attempts[name], successes=successes[name])
            for name in sorted(attempts)
        ),
    )


def chain_outcome_from_payload(
    *,
    episode_id: str,
    env_payload: Mapping[str, Any],
    attempted: int,
    completed: int,
) -> ChainOutcome:
    """Build an outcome from a prepared row's private chain and a rollout result."""

    subtasks = env_payload.get("subtasks")
    if isinstance(subtasks, str) or not isinstance(subtasks, Sequence):
        raise ValueError("env_payload.subtasks must be a sequence of subtask names")
    names = tuple(str(name) for name in subtasks)
    return ChainOutcome(
        episode_id=episode_id,
        subtasks=names,
        attempted_subtasks=names[:attempted],
        subtasks_completed=completed,
    )
