"""Explicit default scheduler for the existing sequential rollout path."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.learning.on_policy.rollout.execution import (
    FailureScope,
    GroupDecision,
    GroupEligibility,
    OutcomeStatus,
    RolloutAttempt,
    RolloutFailure,
    RolloutGroupAdmission,
    RolloutOutcome,
    RolloutPolicyIdentity,
    decide_group_eligibility,
)
from alphaapollo.learning.on_policy.rollout.observability import (
    RolloutObserver,
    emit_event,
    emit_stage_for_attempts,
    event_for_attempt,
)
from alphaapollo.learning.rollout_contract import LearningTrajectoryBatch


@dataclass(frozen=True, slots=True)
class ScheduledRollout:
    trajectories: LearningTrajectoryBatch
    outcomes: tuple[RolloutOutcome, ...]
    eligibility: tuple[GroupEligibility, ...]


class RolloutBatchError(RuntimeError):
    """A shared failure for which no truthful successful subset exists."""

    def __init__(
        self,
        message: str,
        *,
        failure: RolloutFailure,
        outcomes: Sequence[RolloutOutcome],
        eligibility: Sequence[GroupEligibility] = (),
    ) -> None:
        super().__init__(message)
        self.failure = failure
        self.outcomes = tuple(outcomes)
        self.eligibility = tuple(eligibility)


class RolloutCancelledError(asyncio.CancelledError):
    """Cancellation that retains terminal accounting for every admitted attempt."""

    def __init__(self, failure: RolloutFailure, outcomes: Sequence[RolloutOutcome]) -> None:
        super().__init__(failure.message or failure.reason)
        self.failure = failure
        self.outcomes = tuple(outcomes)


class SequentialRolloutScheduler:
    """Run admission, Reasoning, evaluation, and eligibility without overlap."""

    def __init__(
        self,
        *,
        observer: RolloutObserver | None = None,
        observer_fail_closed: bool = False,
        max_retries: int = 0,
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        self.observer = observer
        self.observer_fail_closed = observer_fail_closed
        self.max_retries = max_retries

    def run(
        self,
        groups: Sequence[RolloutGroupAdmission],
        attempts: Sequence[RolloutAttempt],
        *,
        execute: Callable[[tuple[RolloutAttempt, ...]], Sequence[Any]],
        evaluate: Callable[[Sequence[Any]], LearningTrajectoryBatch],
    ) -> ScheduledRollout:
        groups = tuple(groups)
        attempts = tuple(attempts)
        self._validate_admission(groups, attempts)
        current_stage = "admission"
        try:
            self._emit_in_flight(attempts, len(attempts), stage="admission")
            current_stage = "reasoning"
            results = tuple(execute(attempts))
            self._validate_results(attempts, results)
            current_stage = "evaluate"
            started = time.perf_counter()
            trajectories = evaluate(results)
            emit_stage_for_attempts(
                self.observer,
                attempts,
                stage="evaluate",
                seconds=time.perf_counter() - started,
                fail_closed=self.observer_fail_closed,
            )
            outcomes = self._complete_outcomes(attempts, trajectories)
            for outcome in outcomes:
                assert outcome.observed_policy is not None
                emit_event(
                    self.observer,
                    event_for_attempt(
                        outcome.attempt,
                        stage="complete",
                        observed_weights_version=outcome.observed_policy.weights_version,
                    ),
                    fail_closed=self.observer_fail_closed,
                )
            current_stage = "eligibility"
            eligibility = tuple(
                decide_group_eligibility(group, outcomes, max_retries=self.max_retries)
                for group in groups
            )
            rejected = tuple(
                item for item in eligibility if item.decision is not GroupDecision.TRAIN
            )
            if rejected:
                failure = RolloutFailure(
                    scope=FailureScope.GROUP_LOCAL,
                    reason="group_ineligible",
                    stage="eligibility",
                )
                rejected_groups = {item.group_id for item in rejected}
                self._emit_failure(
                    tuple(
                        attempt for attempt in attempts if attempt.job.group_id in rejected_groups
                    ),
                    failure,
                )
                trainable_groups = {
                    item.group_id
                    for item in eligibility
                    if item.decision is GroupDecision.TRAIN
                }
                if not trainable_groups:
                    raise RolloutBatchError(
                        "no rollout group is eligible for deterministic collation",
                        failure=failure,
                        outcomes=outcomes,
                        eligibility=eligibility,
                    )
                trajectories = LearningTrajectoryBatch(
                    tuple(
                        trajectory
                        for trajectory in trajectories.trajectories
                        if trajectory.group_id in trainable_groups
                    )
                )
            return ScheduledRollout(trajectories, outcomes, eligibility)
        except RolloutBatchError:
            raise
        except (KeyboardInterrupt, asyncio.CancelledError) as exc:
            failure, outcomes = self._cancelled_outcomes(attempts, exc, stage=current_stage)
            self._emit_failure(attempts, failure)
            raise RolloutCancelledError(failure, outcomes) from exc
        except Exception as exc:
            failure = RolloutFailure(
                scope=FailureScope.BATCH_FATAL,
                reason=type(exc).__name__,
                stage=current_stage,
                message=str(exc),
            )
            outcomes = self._outcomes_for_failure(attempts, failure)
            self._emit_failure(attempts, failure)
            raise RolloutBatchError(
                "shared rollout batch failed; no successful subset was admitted",
                failure=failure,
                outcomes=outcomes,
            ) from exc
        finally:
            self._emit_in_flight(attempts, 0, stage="complete", fail_closed=False)

    def retry_attempt(
        self,
        outcome: RolloutOutcome,
        *,
        job_id: str,
        attempt_id: str,
    ) -> RolloutAttempt:
        """Create a bounded retry only for a proven job-local failure."""

        if outcome.status is not OutcomeStatus.RETRYABLE_FAILURE:
            raise ValueError("only a retryable terminal outcome may be retried")
        if outcome.attempt.retry_count >= self.max_retries:
            raise ValueError("rollout retry budget is exhausted")
        return outcome.attempt.retry(job_id=job_id, attempt_id=attempt_id)

    def _emit_in_flight(
        self,
        attempts: Sequence[RolloutAttempt],
        count: int,
        *,
        stage: str,
        fail_closed: bool | None = None,
    ) -> None:
        for attempt in attempts:
            emit_event(
                self.observer,
                event_for_attempt(attempt, stage=stage, in_flight=count),
                fail_closed=self.observer_fail_closed if fail_closed is None else fail_closed,
            )

    def _emit_failure(self, attempts: Sequence[RolloutAttempt], failure: RolloutFailure) -> None:
        for attempt in attempts:
            emit_event(
                self.observer,
                event_for_attempt(
                    attempt,
                    stage=failure.stage,
                    failure_scope=failure.scope,
                    failure_reason=failure.reason,
                ),
                fail_closed=False,
            )

    @staticmethod
    def _outcomes_for_failure(
        attempts: Sequence[RolloutAttempt], failure: RolloutFailure
    ) -> tuple[RolloutOutcome, ...]:
        return tuple(
            RolloutOutcome(
                attempt=attempt,
                status=OutcomeStatus.CANCELLED,
                failure=failure,
            )
            for attempt in attempts
        )

    @classmethod
    def _cancelled_outcomes(
        cls,
        attempts: Sequence[RolloutAttempt],
        exc: BaseException,
        *,
        stage: str,
    ) -> tuple[RolloutFailure, tuple[RolloutOutcome, ...]]:
        failure = RolloutFailure(
            scope=FailureScope.RUN_FATAL,
            reason="cancelled",
            stage=stage,
            message=str(exc),
        )
        return failure, cls._outcomes_for_failure(attempts, failure)

    @staticmethod
    def _validate_admission(
        groups: Sequence[RolloutGroupAdmission], attempts: Sequence[RolloutAttempt]
    ) -> None:
        group_ids = [group.group_id for group in groups]
        if len(group_ids) != len(set(group_ids)):
            raise ValueError("group admissions must have unique identities")
        admitted_jobs = [job for group in groups for job in group.jobs]
        admitted = {job.job_id: job for job in admitted_jobs}
        if len(admitted) != len(admitted_jobs):
            raise ValueError("admitted job identities must be globally unique")
        attempt_jobs = [attempt.job.job_id for attempt in attempts]
        if len(attempt_jobs) != len(set(attempt_jobs)) or set(attempt_jobs) != set(admitted):
            raise ValueError("sequential attempts must exactly cover admitted jobs once")
        if any(attempt.job != admitted[attempt.job.job_id] for attempt in attempts):
            raise ValueError("attempt job facts must match the admitted immutable job")
        if len({attempt.attempt_id for attempt in attempts}) != len(attempts):
            raise ValueError("attempt identities must be unique")

    @staticmethod
    def _validate_results(attempts: Sequence[RolloutAttempt], results: Sequence[Any]) -> None:
        if len(results) != len(attempts):
            raise RuntimeError(
                f"Reasoning returned {len(results)} results for {len(attempts)} attempts"
            )
        expected = [attempt.job.trajectory_id for attempt in attempts]
        observed = [getattr(result, "task_id", None) for result in results]
        if observed != expected:
            raise RuntimeError("Reasoning result identities do not match admitted order")

    @staticmethod
    def _complete_outcomes(
        attempts: Sequence[RolloutAttempt], trajectories: LearningTrajectoryBatch
    ) -> tuple[RolloutOutcome, ...]:
        by_id = {trajectory.trajectory_id: trajectory for trajectory in trajectories.trajectories}
        if len(by_id) != len(attempts):
            raise RuntimeError(
                "Learning evaluation did not return exactly one trajectory per attempt"
            )
        outcomes: list[RolloutOutcome] = []
        for attempt in attempts:
            trajectory = by_id.get(attempt.job.trajectory_id)
            if trajectory is None or not trajectory.turns:
                raise RuntimeError("successful rollout requires a non-empty canonical trajectory")
            if (
                trajectory.task_id != attempt.job.trajectory_id
                or trajectory.group_id != attempt.job.group_id
                or trajectory.sample_id != attempt.job.sample_id
                or trajectory.job_id != attempt.job.job_id
                or trajectory.attempt_id != attempt.attempt_id
                or trajectory.requested_weights_version != attempt.job.requested_weights_version
            ):
                raise RuntimeError("Learning trajectory identity does not match its attempt")
            identities = {
                RolloutPolicyIdentity.from_provenance(turn.provenance) for turn in trajectory.turns
            }
            if len(identities) != 1:
                raise RuntimeError("trajectory mixes policy provenance")
            outcomes.append(
                RolloutOutcome(
                    attempt=attempt,
                    status=OutcomeStatus.COMPLETE,
                    trajectory=trajectory,
                    observed_policy=identities.pop(),
                )
            )
        return tuple(outcomes)


__all__ = [
    "RolloutBatchError",
    "RolloutCancelledError",
    "ScheduledRollout",
    "SequentialRolloutScheduler",
]
