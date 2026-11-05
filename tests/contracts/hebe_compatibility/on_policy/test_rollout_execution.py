"""F1-F4 contracts at the real Learning scheduler boundary."""

from __future__ import annotations

import asyncio
import json
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest
from alphahebe.integrations.apollo.on_policy.rollout.compatibility import (
    compare_rollout_batches,
    compare_scheduled_rollouts,
    compare_trajectory_batches,
)
from alphahebe.integrations.apollo.on_policy.rollout.execution import (
    FailureScope,
    GroupDecision,
    OutcomeStatus,
    RolloutAttempt,
    RolloutFailure,
    RolloutGroupAdmission,
    RolloutJob,
    RolloutOutcome,
    RolloutPolicyIdentity,
    decide_group_eligibility,
)
from alphahebe.integrations.apollo.on_policy.rollout.observability import (
    JsonlRolloutObserver,
    RolloutEvent,
    RolloutMetricsObserver,
    emit_event,
)
from alphahebe.integrations.apollo.on_policy.rollout.sequential import (
    RolloutBatchError,
    RolloutCancelledError,
    SequentialRolloutScheduler,
)
from alphahebe.integrations.apollo.rollout_contract import (
    LearningTrajectory,
    LearningTrajectoryBatch,
    LearningTurn,
    RolloutBatch,
)

POLICY = RolloutPolicyIdentity("model", "tok", "step-4", "tfp", "cfp", "policy")


def _job(sample_id: int = 0, *, group_id: str = "group") -> RolloutJob:
    return RolloutJob(f"job-{sample_id}", f"traj-{sample_id}", group_id, sample_id, "step-4")


def _attempt(sample_id: int = 0, *, group_id: str = "group") -> RolloutAttempt:
    return RolloutAttempt(f"attempt-{sample_id}", _job(sample_id, group_id=group_id))


def _turn(provenance=POLICY) -> LearningTurn:
    return LearningTurn(
        original_step_index=0,
        generated_text="answer",
        reasoning_text=None,
        finish_reason="stop",
        tool_calls=(),
        generation_usage={},
        generation_metadata={},
        prompt_token_ids=(1,),
        response_token_ids=(2,),
        rollout_logprobs=(-0.2,),
        executed_action="answer",
        pre_action_observation="question",
        raw_observation="result",
        next_prompt="done",
        raw_env_reward=1.0,
        environment_done=True,
        done=True,
        terminal_success=True,
        termination_reason="success",
        response_format_valid=True,
        env_action_valid=True,
        environment_metadata={},
        provenance=SimpleNamespace(
            **{name: getattr(provenance, name) for name in provenance.__dataclass_fields__}
        ),
    )


def _trajectory(attempt: RolloutAttempt) -> LearningTrajectory:
    job = attempt.job
    return LearningTrajectory(
        task_id=job.trajectory_id,
        trajectory_id=job.trajectory_id,
        group_id=job.group_id,
        sample_id=job.sample_id,
        data_source="test",
        initial_observation="question",
        turns=(_turn(),),
        termination_reason="final",
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        requested_weights_version=job.requested_weights_version,
    )


def _complete(attempt: RolloutAttempt) -> RolloutOutcome:
    return RolloutOutcome(attempt, OutcomeStatus.COMPLETE, _trajectory(attempt), POLICY)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task_id", "other-task"),
        ("trajectory_id", "other-trajectory"),
        ("job_id", "other-job"),
        ("attempt_id", "other-attempt"),
        ("group_id", "other-group"),
        ("sample_id", 9),
        ("requested_weights_version", "step-9"),
    ],
)
def test_complete_outcome_requires_exact_attempt_identity(field: str, value: object) -> None:
    attempt = _attempt()
    trajectory = replace(_trajectory(attempt), **{field: value})

    with pytest.raises(ValueError, match="trajectory identity"):
        RolloutOutcome(attempt, OutcomeStatus.COMPLETE, trajectory, POLICY)


def test_complete_outcome_requires_policy_from_trajectory_provenance() -> None:
    attempt = _attempt()
    mismatched = replace(
        _trajectory(attempt),
        turns=(_turn(replace(POLICY, weights_version="step-5")),),
    )

    with pytest.raises(ValueError, match="exactly match"):
        RolloutOutcome(attempt, OutcomeStatus.COMPLETE, mismatched, POLICY)
    with pytest.raises(TypeError, match="observed_policy"):
        RolloutOutcome(
            attempt,
            OutcomeStatus.COMPLETE,
            _trajectory(attempt),
            "step-4",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="failure"):
        RolloutOutcome(
            attempt,
            OutcomeStatus.TERMINAL_FAILURE,
            failure="timeout",  # type: ignore[arg-type]
        )


def test_identity_is_immutable_and_retry_uses_fresh_attempt_and_job() -> None:
    first = _attempt()
    with pytest.raises(FrozenInstanceError):
        first.attempt_id = "changed"  # type: ignore[misc]

    retry = first.retry(job_id="job-retry", attempt_id="attempt-retry")

    assert retry.job.job_id != first.job.job_id
    assert retry.attempt_id != first.attempt_id
    assert retry.superseded_attempt_id == first.attempt_id
    assert retry.retry_count == 1
    assert retry.job.group_id == first.job.group_id
    assert retry.job.sample_id == first.job.sample_id
    assert retry.job.trajectory_id == first.job.trajectory_id
    with pytest.raises(ValueError, match="new job identity"):
        first.retry(job_id=first.job.job_id, attempt_id="new-attempt")
    with pytest.raises(ValueError, match="new attempt identity"):
        first.retry(job_id="new-job", attempt_id=first.attempt_id)


def test_complete_group_is_trainable_and_policy_mismatch_fails_closed() -> None:
    attempts = (_attempt(0), _attempt(1))
    admission = RolloutGroupAdmission("group", tuple(item.job for item in attempts))

    assert (
        decide_group_eligibility(
            admission, tuple(_complete(item) for item in attempts), max_retries=0
        ).decision
        is GroupDecision.TRAIN
    )

    mismatched_policy = replace(POLICY, weights_version="step-5")
    mismatched = RolloutOutcome(
        attempts[1],
        OutcomeStatus.COMPLETE,
        replace(_trajectory(attempts[1]), turns=(_turn(mismatched_policy),)),
        mismatched_policy,
    )
    result = decide_group_eligibility(
        admission, (_complete(attempts[0]), mismatched), max_retries=0
    )
    assert result == replace(result, decision=GroupDecision.DROP)
    assert result.reasons == ("mixed_policy_identity",)


@pytest.mark.parametrize(
    ("outcomes", "reason"),
    [
        ((), "missing_sample"),
        ((_complete(_attempt(0)), _complete(_attempt(0))), "duplicate_attempt"),
    ],
)
def test_group_rejects_missing_or_duplicate_samples(outcomes, reason: str) -> None:
    admission = RolloutGroupAdmission("group", (_job(0),))
    result = decide_group_eligibility(admission, outcomes, max_retries=0)
    assert result.decision is GroupDecision.DROP
    assert reason in result.reasons


def test_retryable_failure_requires_job_local_scope_and_is_bounded() -> None:
    attempt = _attempt()
    admission = RolloutGroupAdmission("group", (attempt.job,))
    failure = RolloutFailure(FailureScope.JOB_LOCAL, "tool_timeout", "environment_step")
    outcome = RolloutOutcome(attempt, OutcomeStatus.RETRYABLE_FAILURE, failure=failure)

    assert (
        decide_group_eligibility(admission, (outcome,), max_retries=1).decision
        is GroupDecision.RETRY
    )
    assert (
        decide_group_eligibility(admission, (outcome,), max_retries=0).decision
        is GroupDecision.DROP
    )
    with pytest.raises(ValueError, match="only proven job-local"):
        RolloutOutcome(
            attempt,
            OutcomeStatus.RETRYABLE_FAILURE,
            failure=replace(failure, scope=FailureScope.BATCH_FATAL),
        )

    scheduler = SequentialRolloutScheduler(max_retries=1)
    retry = scheduler.retry_attempt(outcome, job_id="retry-job", attempt_id="retry-attempt")
    assert retry.retry_count == 1
    with pytest.raises(ValueError, match="budget is exhausted"):
        scheduler.retry_attempt(
            replace(outcome, attempt=retry),
            job_id="another-job",
            attempt_id="another-attempt",
        )


def test_policy_version_mismatch_is_rejected_even_with_complete_provenance() -> None:
    attempt = _attempt()
    admission = RolloutGroupAdmission("group", (attempt.job,))
    mismatched_policy = replace(POLICY, weights_version="step-5")
    outcome = RolloutOutcome(
        attempt,
        OutcomeStatus.COMPLETE,
        replace(_trajectory(attempt), turns=(_turn(mismatched_policy),)),
        mismatched_policy,
    )
    result = decide_group_eligibility(admission, (outcome,), max_retries=0)
    assert result.decision is GroupDecision.DROP
    assert result.reasons == ("policy_version_mismatch",)


def test_superseded_late_success_is_never_admitted() -> None:
    first = _attempt()
    retry = first.retry(job_id="job-retry", attempt_id="attempt-retry")
    admission = RolloutGroupAdmission("group", (first.job,))
    result = decide_group_eligibility(
        admission,
        (_complete(first), _complete(retry)),
        max_retries=1,
    )
    assert result.decision is GroupDecision.DROP
    assert "superseded_late_success" in result.reasons


def test_valid_retry_lineage_trains_but_orphaned_retry_drops() -> None:
    first = _attempt()
    failure = RolloutOutcome(
        first,
        OutcomeStatus.RETRYABLE_FAILURE,
        failure=RolloutFailure(FailureScope.JOB_LOCAL, "timeout", "environment_step"),
    )
    retry = first.retry(job_id="job-retry", attempt_id="attempt-retry")
    admission = RolloutGroupAdmission("group", (first.job,))

    assert (
        decide_group_eligibility(
            admission,
            (failure, _complete(retry)),
            max_retries=1,
        ).decision
        is GroupDecision.TRAIN
    )
    orphaned = decide_group_eligibility(admission, (_complete(retry),), max_retries=1)
    assert orphaned.decision is GroupDecision.DROP
    assert orphaned.reasons == ("orphaned_retry",)


def test_retry_lineage_rejects_reused_ancestor_job_identity() -> None:
    first = _attempt()
    second = first.retry(job_id="job-second", attempt_id="attempt-second")
    third = second.retry(job_id=first.job.job_id, attempt_id="attempt-third")
    failure = RolloutFailure(FailureScope.JOB_LOCAL, "timeout", "environment_step")
    outcomes = (
        RolloutOutcome(first, OutcomeStatus.RETRYABLE_FAILURE, failure=failure),
        RolloutOutcome(second, OutcomeStatus.RETRYABLE_FAILURE, failure=failure),
        _complete(third),
    )

    result = decide_group_eligibility(
        RolloutGroupAdmission("group", (first.job,)),
        outcomes,
        max_retries=2,
    )

    assert result.decision is GroupDecision.DROP
    assert result.reasons == ("duplicate_job",)


def test_cyclic_retry_lineage_is_rejected_without_hanging() -> None:
    first = _attempt()
    second = RolloutAttempt(
        "attempt-second",
        RolloutJob("job-second", "traj-0", "group", 0, "step-4"),
        retry_count=1,
        superseded_attempt_id="attempt-third",
    )
    third = RolloutAttempt(
        "attempt-third",
        RolloutJob("job-third", "traj-0", "group", 0, "step-4"),
        retry_count=2,
        superseded_attempt_id="attempt-second",
    )
    active = RolloutAttempt(
        "attempt-active",
        RolloutJob("job-active", "traj-0", "group", 0, "step-4"),
        retry_count=3,
        superseded_attempt_id="attempt-second",
    )
    failure = RolloutFailure(FailureScope.JOB_LOCAL, "timeout", "environment_step")
    outcomes = (
        RolloutOutcome(second, OutcomeStatus.RETRYABLE_FAILURE, failure=failure),
        RolloutOutcome(third, OutcomeStatus.RETRYABLE_FAILURE, failure=failure),
        _complete(active),
    )
    result = decide_group_eligibility(
        RolloutGroupAdmission("group", (first.job,)),
        outcomes,
        max_retries=3,
    )
    assert result.decision is GroupDecision.DROP
    assert "invalid_retry_lineage" in result.reasons


def test_sequential_scheduler_reuses_batch_executor_and_emits_measured_events() -> None:
    attempts = (_attempt(0), _attempt(1))
    admission = RolloutGroupAdmission("group", tuple(item.job for item in attempts))
    observer = RolloutMetricsObserver()
    scheduler = SequentialRolloutScheduler(observer=observer)
    calls = []

    scheduled = scheduler.run(
        (admission,),
        attempts,
        execute=lambda active: (
            calls.append(active)
            or [SimpleNamespace(task_id=item.job.trajectory_id) for item in active]
        ),
        evaluate=lambda _results: LearningTrajectoryBatch(
            tuple(_trajectory(item) for item in attempts)
        ),
    )

    assert calls == [attempts]
    assert all(item.status is OutcomeStatus.COMPLETE for item in scheduled.outcomes)
    assert scheduled.eligibility[0].decision is GroupDecision.TRAIN
    metrics = observer.snapshot()
    assert "rollout/stage_seconds/evaluate" in metrics
    assert metrics["rollout/in_flight"] == 0
    assert not any("queue_" in name for name in metrics)


def test_sequential_scheduler_rejects_empty_admission_before_callbacks() -> None:
    execute_called = False
    evaluate_called = False

    def execute(_active):
        nonlocal execute_called
        execute_called = True

    def evaluate(_results):
        nonlocal evaluate_called
        evaluate_called = True

    with pytest.raises(ValueError, match="at least one admitted attempt"):
        SequentialRolloutScheduler().run((), (), execute=execute, evaluate=evaluate)

    assert execute_called is False
    assert evaluate_called is False


def test_admission_rejects_trajectory_identity_shared_across_groups():
    first = _attempt(0, group_id="a")
    second = replace(
        _attempt(1, group_id="b"),
        job=replace(_job(1, group_id="b"), trajectory_id=first.job.trajectory_id),
    )
    groups = tuple(RolloutGroupAdmission(a.job.group_id, (a.job,)) for a in (first, second))
    with pytest.raises(ValueError, match="trajectory identities must be globally unique"):
        SequentialRolloutScheduler().run(
            groups,
            (first, second),
            execute=lambda _: pytest.fail("must reject before Runtime"),
            evaluate=lambda _: pytest.fail("must reject before evaluation"),
        )


def test_batch_failure_cancels_every_attempt_without_fabricating_trajectory() -> None:
    attempt = _attempt()
    admission = RolloutGroupAdmission("group", (attempt.job,))

    with pytest.raises(RolloutBatchError) as captured:
        SequentialRolloutScheduler().run(
            (admission,),
            (attempt,),
            execute=lambda _active: (_ for _ in ()).throw(RuntimeError("shape mismatch")),
            evaluate=lambda _results: pytest.fail("evaluation must not run"),
        )

    error = captured.value
    assert error.failure.scope is FailureScope.BATCH_FATAL
    assert len(error.outcomes) == 1
    assert error.outcomes[0].status is OutcomeStatus.CANCELLED
    assert error.outcomes[0].trajectory is None


def test_scheduler_rejects_trajectory_identity_drift() -> None:
    attempt = _attempt()
    admission = RolloutGroupAdmission("group", (attempt.job,))
    drifted = replace(_trajectory(attempt), attempt_id="different-attempt")

    with pytest.raises(RolloutBatchError) as captured:
        SequentialRolloutScheduler().run(
            (admission,),
            (attempt,),
            execute=lambda _active: (SimpleNamespace(task_id=attempt.job.trajectory_id),),
            evaluate=lambda _results: LearningTrajectoryBatch((drifted,)),
        )

    assert captured.value.failure.scope is FailureScope.BATCH_FATAL


def test_group_local_rejection_preserves_eligibility_decision() -> None:
    attempt = _attempt()
    admission = RolloutGroupAdmission("group", (attempt.job,))
    mismatched_policy = replace(POLICY, weights_version="step-5")
    trajectory = replace(_trajectory(attempt), turns=(_turn(mismatched_policy),))

    with pytest.raises(RolloutBatchError) as captured:
        SequentialRolloutScheduler().run(
            (admission,),
            (attempt,),
            execute=lambda _active: (SimpleNamespace(task_id=attempt.job.trajectory_id),),
            evaluate=lambda _results: LearningTrajectoryBatch((trajectory,)),
        )

    error = captured.value
    assert error.failure.scope is FailureScope.GROUP_LOCAL
    assert error.outcomes[0].status is OutcomeStatus.COMPLETE
    assert error.eligibility[0].decision is GroupDecision.DROP
    assert error.eligibility[0].reasons == ("policy_version_mismatch",)


def test_group_local_rejection_preserves_other_trainable_groups() -> None:
    first = _attempt()
    second_job = RolloutJob(
        job_id="job-2",
        trajectory_id="trajectory-2",
        group_id="group-2",
        sample_id=0,
        requested_weights_version=POLICY.weights_version,
    )
    second = RolloutAttempt(attempt_id="attempt-2", job=second_job)
    groups = (
        RolloutGroupAdmission(first.job.group_id, (first.job,)),
        RolloutGroupAdmission(second.job.group_id, (second.job,)),
    )
    stale = replace(
        _trajectory(first),
        turns=(_turn(replace(POLICY, weights_version="step-5")),),
    )
    trainable = _trajectory(second)

    scheduled = SequentialRolloutScheduler().run(
        groups,
        (first, second),
        execute=lambda _active: (
            SimpleNamespace(task_id=first.job.trajectory_id),
            SimpleNamespace(task_id=second.job.trajectory_id),
        ),
        evaluate=lambda _results: LearningTrajectoryBatch((stale, trainable)),
    )

    assert scheduled.trajectories == LearningTrajectoryBatch((trainable,))
    assert tuple(item.decision for item in scheduled.eligibility) == (
        GroupDecision.DROP,
        GroupDecision.TRAIN,
    )
    assert len(scheduled.outcomes) == 2


def test_cancellation_preserves_cancellation_semantics_and_terminal_accounting() -> None:
    attempt = _attempt()
    admission = RolloutGroupAdmission("group", (attempt.job,))

    with pytest.raises(RolloutCancelledError) as captured:
        SequentialRolloutScheduler().run(
            (admission,),
            (attempt,),
            execute=lambda _active: (_ for _ in ()).throw(KeyboardInterrupt()),
            evaluate=lambda _results: pytest.fail("evaluation must not run"),
        )

    assert captured.value.failure.scope is FailureScope.RUN_FATAL
    assert captured.value.outcomes[0].status is OutcomeStatus.CANCELLED
    assert captured.value.outcomes[0].trajectory is None


def test_observer_is_absent_safe_and_unconditionally_failure_isolated() -> None:
    event = RolloutEvent("j", "a", "t", "g", 0, "init", "v")
    emit_event(None, event)
    emit_event(lambda _event: (_ for _ in ()).throw(RuntimeError("observer")), event)


def test_rollout_event_rejects_unknown_failure_scope() -> None:
    with pytest.raises(TypeError, match="FailureScope"):
        RolloutEvent(
            "j",
            "a",
            "t",
            "g",
            0,
            "generate",
            "v",
            failure_scope="job_local",  # type: ignore[arg-type]
            failure_reason="timeout",
        )


def test_jsonl_baseline_records_raw_available_values_only(tmp_path) -> None:
    path = tmp_path / "baseline.jsonl"
    observer = JsonlRolloutObserver(path)
    observer(RolloutEvent("j", "a", "t", "g", 0, "generate", "v", seconds=0.5))

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["seconds"] == 0.5
    assert "queue_wait_seconds" not in record


def test_in_memory_observer_bounds_raw_events_without_losing_metrics() -> None:
    observer = RolloutMetricsObserver(max_events=1)
    observer(RolloutEvent("j", "a", "t", "g", 0, "init", "v", seconds=0.1))
    observer(RolloutEvent("j", "a", "t", "g", 0, "generate", "v", seconds=0.2))

    assert len(observer.events) == 1
    assert observer.snapshot()["rollout/stage_seconds/init"] == 0.1
    assert observer.snapshot()["rollout/observer_dropped_events"] == 1.0


@pytest.mark.parametrize("failure", [RuntimeError("observer"), asyncio.CancelledError()])
def test_observer_failure_does_not_change_scheduler_results(failure) -> None:
    attempt = _attempt()
    admission = RolloutGroupAdmission("group", (attempt.job,))
    executed = False

    def execute(_active):
        nonlocal executed
        executed = True
        return (SimpleNamespace(task_id=attempt.job.trajectory_id),)

    scheduler = SequentialRolloutScheduler(
        observer=lambda _event: (_ for _ in ()).throw(failure),
    )
    scheduled = scheduler.run(
        (admission,),
        (attempt,),
        execute=execute,
        evaluate=lambda _results: LearningTrajectoryBatch((_trajectory(attempt),)),
    )

    assert executed is True
    assert scheduled.trajectories == LearningTrajectoryBatch((_trajectory(attempt),))
    assert scheduled.outcomes[0].status is OutcomeStatus.COMPLETE


def test_missing_trajectory_drops_only_its_group() -> None:
    attempts = (_attempt(0, group_id="a"), _attempt(1, group_id="b"))
    groups = tuple(RolloutGroupAdmission(a.job.group_id, (a.job,)) for a in attempts)
    observer = RolloutMetricsObserver()
    retained = _trajectory(attempts[0])
    scheduled = SequentialRolloutScheduler(observer=observer).run(
        groups,
        attempts,
        execute=lambda active: [SimpleNamespace(task_id=a.job.trajectory_id) for a in active],
        evaluate=lambda _: LearningTrajectoryBatch((retained,)),
    )
    assert scheduled.trajectories.trajectories == (retained,)
    assert [e.decision for e in scheduled.eligibility] == [GroupDecision.TRAIN, GroupDecision.DROP]
    assert scheduled.outcomes[1].status is OutcomeStatus.TERMINAL_FAILURE
    assert scheduled.outcomes[1].failure.reason == "missing_trajectory"
    assert scheduled.outcomes[1].trajectory is None
    assert observer.snapshot()["rollout/failure_reason/missing_trajectory"] == 1


def test_rejected_group_events_keep_concrete_reasons() -> None:
    attempt = _attempt()
    observer = RolloutMetricsObserver()
    stale = replace(_trajectory(attempt), turns=(_turn(replace(POLICY, weights_version="old")),))
    with pytest.raises(RolloutBatchError) as captured:
        SequentialRolloutScheduler(observer=observer).run(
            (RolloutGroupAdmission("group", (attempt.job,)),),
            (attempt,),
            execute=lambda _: (SimpleNamespace(task_id=attempt.job.trajectory_id),),
            evaluate=lambda _: LearningTrajectoryBatch((stale,)),
        )
    reasons = {e.failure_reason for e in observer.events if e.stage == "eligibility"}
    assert reasons == set(captured.value.eligibility[0].reasons) == {"policy_version_mismatch"}


def test_oracle_compares_trajectories_in_rejected_outcomes() -> None:
    attempt = _attempt()
    outcome = _complete(attempt)
    changed_trajectory = replace(
        outcome.trajectory, turns=(replace(_turn(), raw_env_reward=3, response_token_ids=(7,)),)
    )
    expected = SimpleNamespace(
        trajectories=LearningTrajectoryBatch(()), outcomes=(outcome,), eligibility=()
    )
    actual = SimpleNamespace(
        trajectories=expected.trajectories,
        outcomes=(replace(outcome, trajectory=changed_trajectory),),
        eligibility=(),
    )
    paths = {d.path for d in compare_scheduled_rollouts(expected, actual)}
    assert paths == {
        "outcomes[0].trajectory.turns[0].reward",
        "outcomes[0].trajectory.turns[0].response_token_ids[0]",
    }


def test_compatibility_oracle_reports_identity_and_semantic_changes() -> None:
    attempt = _attempt()
    expected = LearningTrajectoryBatch((_trajectory(attempt),))
    actual = LearningTrajectoryBatch((replace(_trajectory(attempt), job_id="new-job"),))
    assert [item.path for item in compare_trajectory_batches(expected, actual)] == [
        "trajectories[0].job_id"
    ]

    changed_turn = replace(_turn(), raw_env_reward=0.0)
    changed = LearningTrajectoryBatch((replace(_trajectory(attempt), turns=(changed_turn,)),))
    differences = compare_trajectory_batches(expected, changed)
    assert [difference.path for difference in differences] == ["trajectories[0].turns[0].reward"]

    changed_validity = LearningTrajectoryBatch(
        (replace(_trajectory(attempt), turns=(replace(_turn(), env_action_valid=False),)),)
    )
    assert [item.path for item in compare_trajectory_batches(expected, changed_validity)] == [
        "trajectories[0].turns[0].env_action_valid"
    ]


def test_compatibility_oracle_covers_outcomes_and_group_eligibility() -> None:
    attempt = _attempt()
    outcome = _complete(attempt)
    eligibility = decide_group_eligibility(
        RolloutGroupAdmission("group", (attempt.job,)),
        (outcome,),
        max_retries=0,
    )
    expected = SimpleNamespace(
        trajectories=LearningTrajectoryBatch((_trajectory(attempt),)),
        outcomes=(outcome,),
        eligibility=(eligibility,),
    )
    assert compare_scheduled_rollouts(expected, expected) == ()

    changed = replace(eligibility, decision=GroupDecision.DROP, reasons=("x",))
    actual = SimpleNamespace(
        trajectories=expected.trajectories,
        outcomes=expected.outcomes,
        eligibility=(changed,),
    )
    assert [item.path for item in compare_scheduled_rollouts(expected, actual)] == [
        "eligibility[0][1]",
        "eligibility[0][2]",
    ]


def test_compatibility_oracle_ignores_outcome_completion_order() -> None:
    first = _attempt(0, group_id="group-a")
    second = _attempt(1, group_id="group-b")
    outcomes = (_complete(first), _complete(second))
    eligibility = tuple(
        decide_group_eligibility(
            RolloutGroupAdmission(attempt.job.group_id, (attempt.job,)),
            outcomes,
            max_retries=0,
        )
        for attempt in (first, second)
    )
    expected = SimpleNamespace(
        trajectories=LearningTrajectoryBatch((_trajectory(first), _trajectory(second))),
        outcomes=outcomes,
        eligibility=eligibility,
    )
    reordered = SimpleNamespace(
        trajectories=LearningTrajectoryBatch(tuple(reversed(expected.trajectories.trajectories))),
        outcomes=tuple(reversed(outcomes)),
        eligibility=tuple(reversed(eligibility)),
    )

    assert compare_scheduled_rollouts(expected, reordered) == ()


def test_compatibility_oracle_covers_trainer_visible_rollout_batch() -> None:
    tensor_fields = {
        name: np.asarray([[index]])
        for index, name in enumerate(
            (
                "prompts",
                "responses",
                "response_mask",
                "input_ids",
                "attention_mask",
                "position_ids",
                "rollout_log_probs",
            )
        )
    }
    expected = RolloutBatch(
        tensors=tensor_fields,
        non_tensors={"rollout_attempt_id": np.asarray(["attempt"], dtype=object)},
        meta_info={"validate": False},
    )
    assert compare_rollout_batches(expected, expected) == ()

    actual = RolloutBatch(
        tensors={**tensor_fields, "responses": np.asarray([[99]])},
        non_tensors=expected.non_tensors,
        meta_info=expected.meta_info,
    )
    differences = compare_rollout_batches(expected, actual)
    assert [difference.path for difference in differences] == ["tensors.responses"]


@pytest.mark.parametrize("kind", ["tensor", "bfloat16", "object_array"])
def test_oracle_compares_independent_nested_observation_arrays(kind):
    def observation(value):
        if kind == "object_array":
            array = np.empty(1, dtype=object)
            array[0] = {"state": np.asarray([1, value])}
            return {"sensors": array}
        torch = pytest.importorskip("torch")
        dtype = torch.bfloat16 if kind == "bfloat16" else torch.float32
        return {"sensors": [{"state": torch.tensor([1, value], dtype=dtype)}]}

    def batch(value):
        return LearningTrajectoryBatch(
            (replace(_trajectory(_attempt()), initial_observation=observation(value)),)
        )

    assert compare_trajectory_batches(batch(2), batch(2)) == ()
    differences = compare_trajectory_batches(batch(2), batch(3))
    assert len(differences) == 1
    assert differences[0].path == "trajectories[0].initial_observation.sensors[0].state"


def test_oracle_preserves_empty_tensor_shapes():
    torch = pytest.importorskip("torch")
    first = replace(_trajectory(_attempt()), initial_observation=torch.empty((0, 2)))
    second = replace(first, initial_observation=torch.empty((0, 3)))
    differences = compare_trajectory_batches(
        LearningTrajectoryBatch((first,)), LearningTrajectoryBatch((second,))
    )
    assert len(differences) == 1
    assert differences[0].path == "trajectories[0].initial_observation"
