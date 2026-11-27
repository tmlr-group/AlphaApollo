# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Typed, side-effect-free robotics completeness and score aggregation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.planning.manifests import EvaluationEvidence

__all__ = [
    "EpisodeMetricInput",
    "EpisodeScheduleEntry",
    "InvalidEpisodeMetrics",
    "OverallMetrics",
    "RoboticsMetrics",
    "ScheduleMetrics",
    "SuiteMetrics",
    "TaskMetrics",
    "aggregate_robotics_metrics",
    "normalize_episode_schedule",
    "robotics_schedule_digest",
]


def _non_empty(value: object, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


def _non_negative_int(value: object, *, where: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{where} must be a non-negative int")
    return value


@dataclass(frozen=True, slots=True, order=True)
class EpisodeScheduleEntry:
    """One externally resolved Episode identity in an evaluation schedule."""

    episode_id: str
    suite: str
    task_uid: str
    task_index: int
    rollout_index: int
    initial_state_index: int

    def __post_init__(self) -> None:
        for name in ("episode_id", "suite", "task_uid"):
            _non_empty(getattr(self, name), where=f"schedule.{name}")
        for name in ("task_index", "rollout_index", "initial_state_index"):
            _non_negative_int(getattr(self, name), where=f"schedule.{name}")

    def to_tuple(self) -> tuple[str, str, str, int, int, int]:
        return (
            self.episode_id,
            self.suite,
            self.task_uid,
            self.task_index,
            self.rollout_index,
            self.initial_state_index,
        )

    @classmethod
    def from_tuple(
        cls,
        value: tuple[str, str, str, int, int, int],
    ) -> EpisodeScheduleEntry:
        if not isinstance(value, tuple) or len(value) != 6:
            raise ValueError("schedule entry must be a six-field tuple")
        return cls(*value)


@dataclass(frozen=True, slots=True)
class EpisodeMetricInput:
    """The only Episode fields needed to measure benchmark completeness."""

    episode_id: str
    correct: bool | None
    evaluation: EvaluationEvidence

    def __post_init__(self) -> None:
        _non_empty(self.episode_id, where="episode_id")
        if not isinstance(self.evaluation, EvaluationEvidence):
            raise TypeError("evaluation must be an EvaluationEvidence")
        if self.evaluation.validity == "VALID":
            if type(self.correct) is not bool:
                raise ValueError("a VALID Episode requires a boolean correctness result")
        elif self.correct is not None:
            raise ValueError("an invalid Episode cannot carry a correctness result")

    @property
    def schedule_entry(self) -> EpisodeScheduleEntry:
        evidence = self.evaluation
        return EpisodeScheduleEntry(
            episode_id=self.episode_id,
            suite=evidence.suite,
            task_uid=evidence.task_uid,
            task_index=evidence.task_index,
            rollout_index=evidence.rollout_index,
            initial_state_index=evidence.initial_state_index,
        )


@dataclass(frozen=True, slots=True)
class ScheduleMetrics:
    expected_episodes: int
    observed_episodes: int
    expected_digest: str
    observed_digest: str
    matches: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "expected_episodes": self.expected_episodes,
            "observed_episodes": self.observed_episodes,
            "expected_digest": self.expected_digest,
            "observed_digest": self.observed_digest,
            "matches": self.matches,
        }


@dataclass(frozen=True, slots=True)
class InvalidEpisodeMetrics:
    episode_id: str
    suite: str
    task_uid: str
    task_index: int
    rollout_index: int
    initial_state_index: int
    validity: str
    reason: str
    evidence_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "suite": self.suite,
            "task_uid": self.task_uid,
            "task_index": self.task_index,
            "rollout_index": self.rollout_index,
            "initial_state_index": self.initial_state_index,
            "validity": self.validity,
            "reason": self.reason,
            "evidence_digest": self.evidence_digest,
        }


@dataclass(frozen=True, slots=True)
class TaskMetrics:
    suite: str
    task_uid: str
    task_index: int
    formal_scope: bool
    status: str
    expected_episodes: int
    observed_episodes: int
    valid_episodes: int
    invalid_episodes: int
    successes: int
    failures: int
    success_rate: float | None

    @property
    def score_scope(self) -> str:
        return "FORMAL" if self.formal_scope else "DIAGNOSTIC"

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "suite": self.suite,
            "task_uid": self.task_uid,
            "task_index": self.task_index,
            "formal_scope": self.formal_scope,
            "score_scope": self.score_scope,
            "status": self.status,
            "expected_episodes": self.expected_episodes,
            "observed_episodes": self.observed_episodes,
            "valid_episodes": self.valid_episodes,
            "invalid_episodes": self.invalid_episodes,
            "successes": self.successes,
            "failures": self.failures,
        }
        if self.success_rate is not None:
            result["success_rate"] = self.success_rate
        return result


@dataclass(frozen=True, slots=True)
class SuiteMetrics:
    suite: str
    formal_scope: bool
    status: str
    expected_episodes: int
    observed_episodes: int
    valid_episodes: int
    invalid_episodes: int
    successes: int
    failures: int
    tasks: tuple[str, ...]
    success_rate: float | None

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "formal_scope": self.formal_scope,
            "status": self.status,
            "expected_episodes": self.expected_episodes,
            "observed_episodes": self.observed_episodes,
            "valid_episodes": self.valid_episodes,
            "invalid_episodes": self.invalid_episodes,
            "successes": self.successes,
            "failures": self.failures,
            "tasks": list(self.tasks),
        }
        if self.success_rate is not None:
            result["success_rate"] = self.success_rate
        return result


@dataclass(frozen=True, slots=True)
class OverallMetrics:
    status: str
    formal_suites: tuple[str, ...]
    expected_episodes: int
    successes: int
    success_rate: float | None
    aggregation: str = "unweighted_suite_macro_average"

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "status": self.status,
            "formal_suites": list(self.formal_suites),
            "expected_episodes": self.expected_episodes,
            "successes": self.successes,
            "aggregation": self.aggregation,
        }
        if self.success_rate is not None:
            result["success_rate"] = self.success_rate
        return result


@dataclass(frozen=True, slots=True)
class RoboticsMetrics:
    """Complete domain result ready for a Workflow renderer to serialize."""

    status: str
    profile_id: str
    profile_digest: str
    driver_identity: str
    requested_scope: str
    run_manifest_digest: str
    formal_suites: tuple[str, ...]
    schedule: ScheduleMetrics | None
    suites: tuple[SuiteMetrics, ...]
    tasks: tuple[TaskMetrics, ...]
    invalid_episodes: tuple[InvalidEpisodeMetrics, ...]
    overall: OverallMetrics

    def suite(self, name: str) -> SuiteMetrics:
        try:
            return next(item for item in self.suites if item.suite == name)
        except StopIteration as exc:
            raise KeyError(f"unknown Suite {name!r}") from exc

    def task(self, uid: str) -> TaskMetrics:
        try:
            return next(item for item in self.tasks if item.task_uid == uid)
        except StopIteration as exc:
            raise KeyError(f"unknown Task {uid!r}") from exc

    def to_json(self) -> dict[str, Any]:
        """Return metric content without Workflow provenance or presentation."""

        return {
            "status": self.status,
            "identity": {
                "profile_id": self.profile_id,
                "profile_digest": self.profile_digest,
                "driver_identity": self.driver_identity,
                "requested_scope": self.requested_scope,
                "run_manifest_digest": self.run_manifest_digest,
            },
            **({"schedule": self.schedule.to_json()} if self.schedule is not None else {}),
            "suites": {item.suite: item.to_json() for item in self.suites},
            "tasks": {item.task_uid: item.to_json() for item in self.tasks},
            "invalid_episodes": [item.to_json() for item in self.invalid_episodes],
            "overall": self.overall.to_json(),
        }


ScheduleTuple = tuple[str, str, str, int, int, int]


def normalize_episode_schedule(
    schedule: Sequence[EpisodeScheduleEntry | ScheduleTuple] | None,
) -> tuple[EpisodeScheduleEntry, ...] | None:
    """Validate a caller-owned schedule and return typed immutable entries."""

    if schedule is None:
        return None
    if isinstance(schedule, (str, bytes)) or not isinstance(schedule, Sequence):
        raise TypeError("schedule must be a sequence or None")
    normalized: list[EpisodeScheduleEntry] = []
    for index, identity in enumerate(schedule):
        try:
            entry = (
                identity
                if isinstance(identity, EpisodeScheduleEntry)
                else EpisodeScheduleEntry.from_tuple(identity)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"robotics_schedule[{index}] is invalid: {exc}") from exc
        normalized.append(entry)
    if len({entry.episode_id for entry in normalized}) != len(normalized):
        raise ValueError("robotics_schedule contains duplicate Episode IDs")
    if len(set(normalized)) != len(normalized):
        raise ValueError("robotics_schedule contains duplicate Episode identities")
    return tuple(normalized)


def robotics_schedule_digest(schedule: Sequence[EpisodeScheduleEntry]) -> str:
    """Return the schema-compatible digest of a validated schedule."""

    if any(not isinstance(item, EpisodeScheduleEntry) for item in schedule):
        raise TypeError("schedule must contain EpisodeScheduleEntry values")
    encoded = json.dumps(
        sorted(item.to_tuple() for item in schedule),
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _EvaluationIdentity:
    profile_id: str
    profile_digest: str
    driver_identity: str
    requested_scope: str
    run_manifest_digest: str
    formal_suites: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ScheduleExpectations:
    expected_schedule: tuple[EpisodeScheduleEntry, ...] | None
    metrics: ScheduleMetrics | None
    matches: bool | None
    diagnostic_suite_keys: Mapping[str, set[tuple[int, int]]]
    diagnostic_task_rollouts: Mapping[tuple[str, str, int], set[int]]


def _validate_episode_inputs(
    episodes: Sequence[EpisodeMetricInput],
) -> tuple[tuple[EpisodeMetricInput, ...], _EvaluationIdentity, tuple[EpisodeScheduleEntry, ...]]:
    """Validate input records, confirm a single shared evaluation identity, and check IDs."""
    if isinstance(episodes, (str, bytes)) or not isinstance(episodes, Sequence):
        raise TypeError("episodes must be a sequence")
    records = tuple(episodes)
    if not records:
        raise ValueError("robotics metrics require at least one Episode")
    if any(not isinstance(item, EpisodeMetricInput) for item in records):
        raise TypeError("episodes must contain EpisodeMetricInput values")

    identities = {
        (
            item.evaluation.profile_id,
            item.evaluation.profile_digest,
            item.evaluation.driver_identity,
            item.evaluation.requested_scope,
            item.evaluation.run_manifest_digest,
        )
        for item in records
    }
    if len(identities) != 1:
        raise ValueError("robotics metrics mix Profile or method identities")
    (
        profile_id,
        profile_digest,
        driver_identity,
        requested_scope,
        run_manifest_digest,
    ) = next(iter(identities))
    formal_sets = {item.evaluation.formal_suites for item in records}
    if len(formal_sets) != 1:
        raise ValueError("robotics metrics disagree on formal Suite scope")
    formal_suites = next(iter(formal_sets))
    if requested_scope == "diagnostic" and formal_suites:
        raise ValueError("diagnostic robotics metrics cannot declare formal Suites")
    if requested_scope == "formal" and not formal_suites:
        raise ValueError("formal robotics metrics must declare the formal Suite set")

    observed_schedule = tuple(item.schedule_entry for item in records)
    if len({identity.episode_id for identity in observed_schedule}) != len(observed_schedule):
        raise ValueError("robotics metrics contain duplicate Episode IDs")
    identity = _EvaluationIdentity(
        profile_id=profile_id,
        profile_digest=profile_digest,
        driver_identity=driver_identity,
        requested_scope=requested_scope,
        run_manifest_digest=run_manifest_digest,
        formal_suites=formal_suites,
    )
    return records, identity, observed_schedule


def _resolve_schedule_expectations(
    observed_schedule: tuple[EpisodeScheduleEntry, ...],
    schedule: Sequence[EpisodeScheduleEntry | ScheduleTuple] | None,
    *,
    requested_scope: str,
) -> _ScheduleExpectations:
    """Compare observed episodes against an external schedule and index diagnostic expectations."""
    expected_schedule = normalize_episode_schedule(schedule)
    schedule_metrics = None
    schedule_matches: bool | None = None
    if expected_schedule is not None:
        schedule_matches = set(observed_schedule) == set(expected_schedule)
        schedule_metrics = ScheduleMetrics(
            expected_episodes=len(expected_schedule),
            observed_episodes=len(observed_schedule),
            expected_digest=robotics_schedule_digest(expected_schedule),
            observed_digest=robotics_schedule_digest(observed_schedule),
            matches=schedule_matches,
        )

    diagnostic_suite_keys: dict[str, set[tuple[int, int]]] = defaultdict(set)
    diagnostic_task_rollouts: dict[tuple[str, str, int], set[int]] = defaultdict(set)
    if requested_scope == "diagnostic" and expected_schedule is not None:
        for entry in expected_schedule:
            diagnostic_suite_keys[entry.suite].add((entry.task_index, entry.rollout_index))
            diagnostic_task_rollouts[(entry.suite, entry.task_uid, entry.task_index)].add(
                entry.rollout_index
            )
    return _ScheduleExpectations(
        expected_schedule=expected_schedule,
        metrics=schedule_metrics,
        matches=schedule_matches,
        diagnostic_suite_keys=diagnostic_suite_keys,
        diagnostic_task_rollouts=diagnostic_task_rollouts,
    )


def _partition_episodes_by_suite(
    records: Sequence[EpisodeMetricInput],
) -> tuple[dict[str, list[EpisodeMetricInput]], list[InvalidEpisodeMetrics]]:
    """Group episodes by suite and collect typed records for every invalid episode."""
    by_suite: dict[str, list[EpisodeMetricInput]] = defaultdict(list)
    invalid_episodes: list[InvalidEpisodeMetrics] = []
    for record in records:
        evidence = record.evaluation
        by_suite[evidence.suite].append(record)
        if evidence.validity != "VALID":
            assert evidence.invalid_reason is not None
            invalid_episodes.append(
                InvalidEpisodeMetrics(
                    episode_id=record.episode_id,
                    suite=evidence.suite,
                    task_uid=evidence.task_uid,
                    task_index=evidence.task_index,
                    rollout_index=evidence.rollout_index,
                    initial_state_index=evidence.initial_state_index,
                    validity=evidence.validity,
                    reason=evidence.invalid_reason,
                    evidence_digest=evidence.evidence_digest,
                )
            )
    return by_suite, invalid_episodes


def _aggregate_suite(
    suite_name: str,
    suite_records: Sequence[EpisodeMetricInput],
    *,
    identity: _EvaluationIdentity,
    expectations: _ScheduleExpectations,
) -> tuple[SuiteMetrics, list[TaskMetrics]]:
    """Validate and roll up one suite and its per-task metrics."""
    suite_evidence = suite_records[0].evaluation
    declarations = {
        (item.evaluation.suite_task_count, item.evaluation.rollouts_per_task)
        for item in suite_records
    }
    if len(declarations) != 1:
        raise ValueError(f"Suite {suite_name!r} records disagree on expected coverage")
    formal_scopes = {item.evaluation.formal_scope for item in suite_records}
    if len(formal_scopes) != 1:
        raise ValueError(f"Suite {suite_name!r} records disagree on formal scope")
    if suite_evidence.formal_scope != (suite_name in identity.formal_suites):
        raise ValueError(
            f"Suite {suite_name!r} formal scope disagrees with the declared formal Suites"
        )
    episode_keys = {
        (item.evaluation.task_index, item.evaluation.rollout_index) for item in suite_records
    }
    if len(episode_keys) != len(suite_records):
        raise ValueError(f"Suite {suite_name!r} contains duplicate Episode identities")

    if identity.requested_scope == "diagnostic":
        expected_keys = expectations.diagnostic_suite_keys.get(suite_name, set())
        expected_episodes = len(expected_keys)
    else:
        expected_keys = {
            (task_index, rollout_index)
            for task_index in range(suite_evidence.suite_task_count)
            for rollout_index in range(suite_evidence.rollouts_per_task)
        }
        expected_episodes = suite_evidence.suite_task_count * suite_evidence.rollouts_per_task

    invalid = sum(item.evaluation.validity != "VALID" for item in suite_records)
    complete = episode_keys == expected_keys and invalid == 0
    successes = sum(item.correct is True for item in suite_records)
    failures = sum(item.correct is False for item in suite_records)

    by_task: dict[str, list[EpisodeMetricInput]] = defaultdict(list)
    task_indexes: dict[int, str] = {}
    for item in suite_records:
        evidence = item.evaluation
        previous_uid = task_indexes.setdefault(evidence.task_index, evidence.task_uid)
        if previous_uid != evidence.task_uid:
            raise ValueError(
                f"Suite {suite_name!r} task index {evidence.task_index} maps to multiple Task UIDs"
            )
        by_task[evidence.task_uid].append(item)

    suite_tasks: list[TaskMetrics] = []
    for task_uid, task_records in sorted(
        by_task.items(), key=lambda item: item[1][0].evaluation.task_index
    ):
        evidence = task_records[0].evaluation
        if identity.requested_scope == "diagnostic":
            expected_rollouts = expectations.diagnostic_task_rollouts.get(
                (suite_name, task_uid, evidence.task_index), set()
            )
        else:
            expected_rollouts = set(range(evidence.rollouts_per_task))
        suite_tasks.append(_task_metrics(task_records, expected_rollouts, suite_complete=complete))

    suite_metrics = SuiteMetrics(
        suite=suite_name,
        formal_scope=suite_evidence.formal_scope,
        status="COMPLETE" if complete else "INCOMPLETE_NOT_SCORED",
        expected_episodes=expected_episodes,
        observed_episodes=len(suite_records),
        valid_episodes=len(suite_records) - invalid,
        invalid_episodes=invalid,
        successes=successes,
        failures=failures,
        tasks=tuple(task.task_uid for task in suite_tasks),
        success_rate=successes / expected_episodes if complete and expected_episodes else None,
    )
    return suite_metrics, suite_tasks


def _resolve_overall_metrics(
    suite_results: Mapping[str, SuiteMetrics],
    task_results: Mapping[str, TaskMetrics],
    invalid_episodes: Sequence[InvalidEpisodeMetrics],
    *,
    identity: _EvaluationIdentity,
    expectations: _ScheduleExpectations,
) -> tuple[str, OverallMetrics]:
    """Assemble overall status and macro score for either formal or diagnostic runs."""
    if identity.formal_suites:
        overall = _formal_metrics(
            suite_results,
            identity.formal_suites,
            expectations.expected_schedule,
            schedule_matches=expectations.matches,
        )
        return overall.status, overall

    diagnostic_complete = (
        expectations.matches is True
        and not invalid_episodes
        and bool(expectations.expected_schedule)
        and all(summary.status == "COMPLETE" for summary in task_results.values())
    )
    overall = OverallMetrics(
        status="NOT_APPLICABLE",
        formal_suites=(),
        expected_episodes=0,
        successes=0,
        success_rate=None,
    )
    status = "DIAGNOSTIC_COMPLETE" if diagnostic_complete else "DIAGNOSTIC_INCOMPLETE"
    return status, overall


def aggregate_robotics_metrics(
    episodes: Sequence[EpisodeMetricInput],
    *,
    schedule: Sequence[EpisodeScheduleEntry | ScheduleTuple] | None = None,
) -> RoboticsMetrics:
    """Measure task, suite, and overall completeness without rendering or I/O.

    Episodes must share an evaluation identity and have unique episode IDs.
    Formal overall scores require complete, valid coverage and an exact external
    schedule; the overall score averages suite rates without weighting by size.
    Diagnostic coverage is measured against the supplied schedule and never
    produces a formal overall score. Missing scores remain None, not zero.

    Raises:
        TypeError: An input has an unsupported type.
        ValueError: Episodes are empty or their identities or declarations conflict.
    """
    records, identity, observed_schedule = _validate_episode_inputs(episodes)
    expectations = _resolve_schedule_expectations(
        observed_schedule,
        schedule,
        requested_scope=identity.requested_scope,
    )
    by_suite, invalid_episodes = _partition_episodes_by_suite(records)

    suite_results: dict[str, SuiteMetrics] = {}
    task_results: dict[str, TaskMetrics] = {}
    for suite_name, suite_records in sorted(by_suite.items()):
        suite_metrics, suite_tasks = _aggregate_suite(
            suite_name,
            suite_records,
            identity=identity,
            expectations=expectations,
        )
        for task_metrics in suite_tasks:
            if task_metrics.task_uid in task_results:
                raise ValueError(
                    f"robotics metrics contain duplicate Task UID {task_metrics.task_uid!r}"
                )
            task_results[task_metrics.task_uid] = task_metrics
        suite_results[suite_name] = suite_metrics

    status, overall = _resolve_overall_metrics(
        suite_results,
        task_results,
        invalid_episodes,
        identity=identity,
        expectations=expectations,
    )
    return RoboticsMetrics(
        status=status,
        profile_id=identity.profile_id,
        profile_digest=identity.profile_digest,
        driver_identity=identity.driver_identity,
        requested_scope=identity.requested_scope,
        run_manifest_digest=identity.run_manifest_digest,
        formal_suites=identity.formal_suites,
        schedule=expectations.metrics,
        suites=tuple(suite_results[name] for name in sorted(suite_results)),
        tasks=tuple(
            sorted(
                task_results.values(),
                key=lambda item: (item.suite, item.task_index, item.task_uid),
            )
        ),
        invalid_episodes=tuple(
            sorted(
                invalid_episodes,
                key=lambda item: (item.suite, item.task_index, item.rollout_index),
            )
        ),
        overall=overall,
    )


def _task_metrics(
    episodes: Sequence[EpisodeMetricInput],
    expected_rollouts: set[int],
    *,
    suite_complete: bool,
) -> TaskMetrics:
    """Measure one nonempty task group against its expected rollouts."""

    evidence = episodes[0].evaluation
    observed_rollouts = {item.evaluation.rollout_index for item in episodes}
    invalid = sum(item.evaluation.validity != "VALID" for item in episodes)
    expected = len(expected_rollouts)
    complete = observed_rollouts == expected_rollouts and invalid == 0
    successes = sum(item.correct is True for item in episodes)
    failures = sum(item.correct is False for item in episodes)
    # A complete task is formal only when its entire suite is complete.
    formal_scope = evidence.formal_scope and suite_complete
    return TaskMetrics(
        suite=evidence.suite,
        task_uid=evidence.task_uid,
        task_index=evidence.task_index,
        formal_scope=formal_scope,
        status="COMPLETE" if complete else "INCOMPLETE_NOT_SCORED",
        expected_episodes=expected,
        observed_episodes=len(episodes),
        valid_episodes=len(episodes) - invalid,
        invalid_episodes=invalid,
        successes=successes,
        failures=failures,
        success_rate=successes / expected if complete and expected else None,
    )


def _formal_metrics(
    suites: Mapping[str, SuiteMetrics],
    formal_suites: tuple[str, ...],
    schedule: tuple[EpisodeScheduleEntry, ...] | None,
    *,
    schedule_matches: bool | None,
) -> OverallMetrics:
    """Score a nonempty formal suite set only when coverage and schedule match."""

    complete = schedule_matches is True and all(
        suite in suites and suites[suite].status == "COMPLETE" for suite in formal_suites
    )
    expected = (
        sum(1 for entry in schedule if entry.suite in formal_suites)
        if schedule is not None
        else sum(suites[suite].expected_episodes for suite in formal_suites if suite in suites)
    )
    successes = sum(suites[suite].successes for suite in formal_suites if suite in suites)
    success_rate = None
    if complete:
        rates = [suites[suite].success_rate for suite in formal_suites]
        assert all(rate is not None for rate in rates)
        # Each suite has equal weight, regardless of its episode count.
        success_rate = sum(rate for rate in rates if rate is not None) / len(formal_suites)
    return OverallMetrics(
        status="COMPLETE" if complete else "INCOMPLETE_NOT_SCORED",
        formal_suites=formal_suites,
        expected_episodes=expected,
        successes=successes,
        success_rate=success_rate,
    )
