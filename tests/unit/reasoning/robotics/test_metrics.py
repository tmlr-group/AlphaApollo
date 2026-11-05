from __future__ import annotations

import hashlib
import json

import pytest

from alphaapollo.domains.robotics.planning.manifests import EvaluationEvidence
from alphaapollo.domains.robotics.planning.metrics import (
    EpisodeMetricInput,
    EpisodeScheduleEntry,
    aggregate_robotics_metrics,
    robotics_schedule_digest,
)


def _episode(
    *,
    suite: str,
    task_index: int,
    rollout_index: int,
    correct: bool | None,
    validity: str = "VALID",
    formal_scope: bool = True,
    suite_task_count: int = 1,
    rollouts_per_task: int = 2,
    formal_suites: tuple[str, ...] = ("suite_a", "suite_b"),
    requested_scope: str | None = None,
    driver_identity: str = "method-v1",
) -> EpisodeMetricInput:
    if requested_scope is None:
        requested_scope = "formal" if formal_suites else "diagnostic"
    episode_id = f"{suite}:{task_index}:{rollout_index}"
    return EpisodeMetricInput(
        episode_id=episode_id,
        correct=correct,
        evaluation=EvaluationEvidence(
            profile_id="profile-v1",
            profile_digest="d" * 64,
            suite=suite,
            task_uid=f"{suite}:{task_index}:task",
            task_index=task_index,
            rollout_index=rollout_index,
            initial_state_index=rollout_index,
            driver_identity=driver_identity,
            requested_scope=requested_scope,
            run_manifest_digest="f" * 64,
            validity=validity,
            invalid_reason=None if validity == "VALID" else "protocol",
            formal_scope=formal_scope,
            suite_task_count=suite_task_count,
            rollouts_per_task=rollouts_per_task,
            formal_suites=formal_suites,
            evidence_digest="e" * 64,
        ),
    )


def _schedule(episodes: list[EpisodeMetricInput]) -> list[EpisodeScheduleEntry]:
    return [episode.schedule_entry for episode in episodes]


def test_complete_formal_metrics_use_unweighted_suite_macro_average() -> None:
    episodes = [
        _episode(suite="suite_a", task_index=0, rollout_index=0, correct=True),
        _episode(suite="suite_a", task_index=0, rollout_index=1, correct=False),
        _episode(suite="suite_b", task_index=0, rollout_index=0, correct=True),
        _episode(suite="suite_b", task_index=0, rollout_index=1, correct=True),
    ]

    metrics = aggregate_robotics_metrics(episodes, schedule=_schedule(episodes))

    assert metrics.status == "COMPLETE"
    assert metrics.suite("suite_a").success_rate == 0.5
    assert metrics.suite("suite_b").success_rate == 1.0
    assert metrics.overall.success_rate == 0.75
    assert metrics.overall.aggregation == "unweighted_suite_macro_average"
    assert metrics.task("suite_a:0:task").score_scope == "FORMAL"


def test_formal_average_gives_unequal_suites_equal_weight() -> None:
    episodes = [
        _episode(
            suite=suite,
            task_index=0,
            rollout_index=rollout,
            correct=suite == "suite_a",
            rollouts_per_task=count,
        )
        for suite, count in (("suite_a", 1), ("suite_b", 3))
        for rollout in range(count)
    ]

    metrics = aggregate_robotics_metrics(episodes, schedule=_schedule(episodes))

    assert metrics.overall.status == "COMPLETE"
    assert metrics.overall.expected_episodes == 4
    assert metrics.overall.successes == 1
    assert metrics.overall.success_rate == 0.5


@pytest.mark.parametrize("other_task", ["missing", "invalid"])
def test_complete_task_needs_complete_suite_for_formal_scope(other_task: str) -> None:
    episodes = [
        _episode(
            suite="suite_a",
            task_index=0,
            rollout_index=0,
            correct=True,
            suite_task_count=2,
            rollouts_per_task=1,
            formal_suites=("suite_a",),
        )
    ]
    if other_task == "invalid":
        episodes.append(
            _episode(
                suite="suite_a",
                task_index=1,
                rollout_index=0,
                correct=None,
                validity="PROTOCOL_INVALID",
                suite_task_count=2,
                rollouts_per_task=1,
                formal_suites=("suite_a",),
            )
        )

    metrics = aggregate_robotics_metrics(episodes, schedule=_schedule(episodes))
    task = metrics.task("suite_a:0:task")

    assert task.status == "COMPLETE"
    assert task.success_rate == 1.0
    assert task.score_scope == "DIAGNOSTIC"
    assert metrics.suite("suite_a").status == "INCOMPLETE_NOT_SCORED"
    assert metrics.suite("suite_a").failures == 0
    assert metrics.overall.success_rate is None
    assert "success_rate" not in metrics.overall.to_json()


def test_formal_metrics_fail_closed_without_exact_external_schedule() -> None:
    episodes = [
        _episode(suite=suite, task_index=0, rollout_index=rollout, correct=True)
        for suite in ("suite_a", "suite_b")
        for rollout in range(2)
    ]

    missing_schedule = aggregate_robotics_metrics(
        episodes,
        schedule=_schedule(episodes[:-1]),
    )
    no_schedule = aggregate_robotics_metrics(episodes)

    assert missing_schedule.schedule is not None
    assert missing_schedule.schedule.matches is False
    assert missing_schedule.overall.status == "INCOMPLETE_NOT_SCORED"
    assert missing_schedule.overall.success_rate is None
    assert no_schedule.overall.status == "INCOMPLETE_NOT_SCORED"
    assert no_schedule.schedule is None


def test_diagnostic_subset_is_complete_but_never_formal() -> None:
    episode = _episode(
        suite="suite_a",
        task_index=0,
        rollout_index=1,
        correct=True,
        formal_scope=False,
        rollouts_per_task=4,
        formal_suites=(),
    )

    metrics = aggregate_robotics_metrics([episode], schedule=[episode.schedule_entry])

    assert metrics.status == "DIAGNOSTIC_COMPLETE"
    assert metrics.suite("suite_a").status == "COMPLETE"
    assert metrics.suite("suite_a").expected_episodes == 1
    assert metrics.task("suite_a:0:task").success_rate == 1.0
    assert metrics.overall.status == "NOT_APPLICABLE"
    assert metrics.overall.success_rate is None


def test_invalid_episode_blocks_completeness_and_stays_typed() -> None:
    episodes = [
        _episode(
            suite="suite_a",
            task_index=0,
            rollout_index=0,
            correct=True,
            formal_scope=False,
            formal_suites=(),
        ),
        _episode(
            suite="suite_a",
            task_index=0,
            rollout_index=1,
            correct=None,
            validity="PROTOCOL_INVALID",
            formal_scope=False,
            formal_suites=(),
        ),
    ]

    metrics = aggregate_robotics_metrics(episodes, schedule=_schedule(episodes))

    assert metrics.status == "DIAGNOSTIC_INCOMPLETE"
    assert metrics.suite("suite_a").status == "INCOMPLETE_NOT_SCORED"
    assert metrics.suite("suite_a").success_rate is None
    assert len(metrics.invalid_episodes) == 1
    assert metrics.invalid_episodes[0].validity == "PROTOCOL_INVALID"
    assert "evidence_location" not in metrics.invalid_episodes[0].to_json()


def test_metric_input_rejects_correctness_that_contradicts_validity() -> None:
    valid = _episode(suite="suite_a", task_index=0, rollout_index=0, correct=True)
    with pytest.raises(ValueError, match="requires a boolean"):
        EpisodeMetricInput(
            episode_id=valid.episode_id,
            correct=None,
            evaluation=valid.evaluation,
        )

    invalid_evidence = EvaluationEvidence.from_json(
        {
            **valid.evaluation.to_json(),
            "validity": "SYSTEM_INVALID",
            "invalid_reason": "backend failed",
        }
    )
    with pytest.raises(ValueError, match="cannot carry"):
        EpisodeMetricInput(
            episode_id=valid.episode_id,
            correct=False,
            evaluation=invalid_evidence,
        )


def test_schedule_digest_and_json_shape_remain_schema_compatible() -> None:
    episode = _episode(
        suite="suite_a",
        task_index=0,
        rollout_index=0,
        correct=True,
        formal_scope=False,
        rollouts_per_task=1,
        formal_suites=(),
    )
    schedule = [episode.schedule_entry]
    expected = hashlib.sha256(
        json.dumps(
            sorted(item.to_tuple() for item in schedule),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    metrics = aggregate_robotics_metrics([episode], schedule=schedule)
    payload = metrics.to_json()

    assert robotics_schedule_digest(schedule) == expected
    assert payload["schedule"]["expected_digest"] == expected
    assert payload["suites"]["suite_a"]["success_rate"] == 1.0
    assert payload["overall"]["status"] == "NOT_APPLICABLE"
