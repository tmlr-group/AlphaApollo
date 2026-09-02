"""Typed Learning-owned rollout admission and terminal outcomes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any


def _require_id(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


class FailureScope(str, Enum):
    JOB_LOCAL = "job_local"
    GROUP_LOCAL = "group_local"
    BATCH_FATAL = "batch_fatal"
    RUN_FATAL = "run_fatal"


class OutcomeStatus(str, Enum):
    COMPLETE = "complete"
    RETRYABLE_FAILURE = "retryable_failure"
    TERMINAL_FAILURE = "terminal_failure"
    CANCELLED = "cancelled"


class GroupDecision(str, Enum):
    TRAIN = "train"
    RETRY = "retry"
    DROP = "drop"


@dataclass(frozen=True, slots=True)
class RolloutPolicyIdentity:
    policy_model: str
    tokenizer_id: str
    weights_version: str
    tokenizer_fingerprint: str
    chat_template_fingerprint: str
    actor: str

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _require_id(getattr(self, name), name)

    @classmethod
    def from_provenance(cls, value: Any) -> RolloutPolicyIdentity:
        try:
            return cls(
                policy_model=value.policy_model,
                tokenizer_id=value.tokenizer_id,
                weights_version=value.weights_version,
                tokenizer_fingerprint=value.tokenizer_fingerprint,
                chat_template_fingerprint=value.chat_template_fingerprint,
                actor=value.actor,
            )
        except AttributeError as exc:
            raise ValueError("successful rollout requires complete policy provenance") from exc


@dataclass(frozen=True, slots=True)
class RolloutJob:
    job_id: str
    trajectory_id: str
    group_id: str
    sample_id: int
    requested_weights_version: str

    def __post_init__(self) -> None:
        for name in ("job_id", "trajectory_id", "group_id", "requested_weights_version"):
            _require_id(getattr(self, name), name)
        if (
            isinstance(self.sample_id, bool)
            or not isinstance(self.sample_id, int)
            or self.sample_id < 0
        ):
            raise ValueError("sample_id must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class RolloutAttempt:
    attempt_id: str
    job: RolloutJob
    retry_count: int = 0
    superseded_attempt_id: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.attempt_id, "attempt_id")
        if not isinstance(self.job, RolloutJob):
            raise TypeError("job must be a RolloutJob")
        if (
            isinstance(self.retry_count, bool)
            or not isinstance(self.retry_count, int)
            or self.retry_count < 0
        ):
            raise ValueError("retry_count must be a non-negative integer")
        if self.superseded_attempt_id is not None:
            _require_id(self.superseded_attempt_id, "superseded_attempt_id")
            if self.superseded_attempt_id == self.attempt_id:
                raise ValueError("an attempt cannot supersede itself")

    def retry(self, *, job_id: str, attempt_id: str) -> RolloutAttempt:
        """Create a new identity while preserving group/sample/trajectory identity."""

        if job_id == self.job.job_id:
            raise ValueError("a retry requires a new job identity")
        if attempt_id == self.attempt_id:
            raise ValueError("a retry requires a new attempt identity")
        return RolloutAttempt(
            attempt_id=attempt_id,
            job=RolloutJob(
                job_id=job_id,
                trajectory_id=self.job.trajectory_id,
                group_id=self.job.group_id,
                sample_id=self.job.sample_id,
                requested_weights_version=self.job.requested_weights_version,
            ),
            retry_count=self.retry_count + 1,
            superseded_attempt_id=self.attempt_id,
        )


@dataclass(frozen=True, slots=True)
class RolloutFailure:
    scope: FailureScope
    reason: str
    stage: str
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.scope, FailureScope):
            raise TypeError("scope must be a FailureScope")
        _require_id(self.reason, "failure reason")
        _require_id(self.stage, "failure stage")
        if not isinstance(self.message, str):
            raise TypeError("failure message must be a string")


@dataclass(frozen=True, slots=True)
class RolloutOutcome:
    attempt: RolloutAttempt
    status: OutcomeStatus
    trajectory: Any | None = None
    observed_policy: RolloutPolicyIdentity | None = None
    failure: RolloutFailure | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.attempt, RolloutAttempt):
            raise TypeError("attempt must be a RolloutAttempt")
        if not isinstance(self.status, OutcomeStatus):
            raise TypeError("status must be an OutcomeStatus")
        if self.observed_policy is not None and not isinstance(
            self.observed_policy, RolloutPolicyIdentity
        ):
            raise TypeError("observed_policy must be a RolloutPolicyIdentity when provided")
        if self.failure is not None and not isinstance(self.failure, RolloutFailure):
            raise TypeError("failure must be a RolloutFailure when provided")
        if self.status is OutcomeStatus.COMPLETE:
            if self.trajectory is None or self.observed_policy is None or self.failure is not None:
                raise ValueError("complete outcomes require trajectory and policy, without failure")
            expected_identity = {
                "task_id": self.attempt.job.trajectory_id,
                "trajectory_id": self.attempt.job.trajectory_id,
                "job_id": self.attempt.job.job_id,
                "attempt_id": self.attempt.attempt_id,
                "group_id": self.attempt.job.group_id,
                "sample_id": self.attempt.job.sample_id,
                "requested_weights_version": self.attempt.job.requested_weights_version,
            }
            if any(
                getattr(self.trajectory, name, None) != expected
                for name, expected in expected_identity.items()
            ):
                raise ValueError("outcome trajectory identity does not match its attempt")
            turns = getattr(self.trajectory, "turns", ())
            if not turns:
                raise ValueError("complete outcomes require a non-empty trajectory")
            provenance = {
                RolloutPolicyIdentity.from_provenance(turn.provenance) for turn in turns
            }
            if provenance != {self.observed_policy}:
                raise ValueError(
                    "observed policy must exactly match every trajectory turn's provenance"
                )
        elif (
            self.trajectory is not None or self.observed_policy is not None or self.failure is None
        ):
            raise ValueError("non-complete outcomes require one failure and no trajectory/policy")
        if (
            self.status is OutcomeStatus.RETRYABLE_FAILURE
            and self.failure.scope is not FailureScope.JOB_LOCAL
        ):
            raise ValueError("only proven job-local failures may be retried")


@dataclass(frozen=True, slots=True)
class RolloutGroupAdmission:
    group_id: str
    jobs: tuple[RolloutJob, ...]

    def __post_init__(self) -> None:
        _require_id(self.group_id, "group_id")
        if not isinstance(self.jobs, tuple) or any(
            not isinstance(job, RolloutJob) for job in self.jobs
        ):
            raise TypeError("jobs must be a tuple of RolloutJob records")
        if not self.jobs:
            raise ValueError("a rollout group must admit at least one job")
        if any(job.group_id != self.group_id for job in self.jobs):
            raise ValueError("all admitted jobs must belong to the declared group")
        samples = [job.sample_id for job in self.jobs]
        if len(samples) != len(set(samples)):
            raise ValueError("admitted group samples must be unique")
        if len({job.job_id for job in self.jobs}) != len(self.jobs):
            raise ValueError("admitted job identities must be unique")
        if len({job.trajectory_id for job in self.jobs}) != len(self.jobs):
            raise ValueError("admitted trajectory identities must be unique")
        if len({job.requested_weights_version for job in self.jobs}) != 1:
            raise ValueError("one admitted group must request one weights version")


@dataclass(frozen=True, slots=True)
class GroupEligibility:
    group_id: str
    decision: GroupDecision
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.group_id, "group_id")
        if not isinstance(self.decision, GroupDecision):
            raise TypeError("decision must be a GroupDecision")
        if not isinstance(self.reasons, tuple) or any(
            not isinstance(reason, str) or not reason.strip() for reason in self.reasons
        ):
            raise TypeError("reasons must be a tuple of non-empty strings")


def decide_group_eligibility(
    admission: RolloutGroupAdmission,
    outcomes: Sequence[RolloutOutcome],
    *,
    max_retries: int,
) -> GroupEligibility:
    """Deterministically decide whether a complete group can reach training."""

    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    relevant = tuple(
        outcome for outcome in outcomes if outcome.attempt.job.group_id == admission.group_id
    )
    attempt_ids = [outcome.attempt.attempt_id for outcome in relevant]
    if len(attempt_ids) != len(set(attempt_ids)):
        return GroupEligibility(admission.group_id, GroupDecision.DROP, ("duplicate_attempt",))
    job_ids = [outcome.attempt.job.job_id for outcome in relevant]
    if len(job_ids) != len(set(job_ids)):
        return GroupEligibility(admission.group_id, GroupDecision.DROP, ("duplicate_job",))

    by_sample: dict[int, list[RolloutOutcome]] = {}
    for outcome in relevant:
        by_sample.setdefault(outcome.attempt.job.sample_id, []).append(outcome)
    expected = {job.sample_id for job in admission.jobs}
    reasons: list[str] = []
    if set(by_sample) - expected:
        reasons.append("unexpected_sample")
    missing = expected - set(by_sample)
    if missing:
        reasons.append("missing_sample")

    active: list[RolloutOutcome] = []
    retryable = False
    for sample_id in sorted(expected & set(by_sample)):
        sample_outcomes = by_sample[sample_id]
        by_attempt_id = {outcome.attempt.attempt_id: outcome for outcome in sample_outcomes}
        superseded = {
            outcome.attempt.superseded_attempt_id
            for outcome in sample_outcomes
            if outcome.attempt.superseded_attempt_id is not None
        }
        latest = [
            outcome for outcome in sample_outcomes if outcome.attempt.attempt_id not in superseded
        ]
        if len(latest) != 1:
            reasons.append("duplicate_active_sample")
            continue
        current = latest[0]
        admitted_job = next(job for job in admission.jobs if job.sample_id == sample_id)
        lineage_error = _retry_lineage_error(current, by_attempt_id, admitted_job)
        if lineage_error is not None:
            reasons.append(lineage_error)
        for old in sample_outcomes:
            if old.attempt.attempt_id in superseded and old.status is OutcomeStatus.COMPLETE:
                reasons.append("superseded_late_success")
        active.append(current)
        if current.attempt.retry_count > max_retries:
            reasons.append("retry_budget_exceeded")
        elif (
            current.status is OutcomeStatus.RETRYABLE_FAILURE
            and current.attempt.retry_count < max_retries
        ):
            retryable = True
        elif current.status is not OutcomeStatus.COMPLETE:
            reasons.append("terminal_or_exhausted_failure")

    if reasons:
        return GroupEligibility(admission.group_id, GroupDecision.DROP, tuple(sorted(set(reasons))))
    if retryable:
        return GroupEligibility(admission.group_id, GroupDecision.RETRY, ("retryable_failure",))
    if len(active) != len(expected):
        return GroupEligibility(admission.group_id, GroupDecision.DROP, ("incomplete_group",))

    identities = {outcome.observed_policy for outcome in active}
    if None in identities or len(identities) != 1:
        return GroupEligibility(admission.group_id, GroupDecision.DROP, ("mixed_policy_identity",))
    for outcome in active:
        assert outcome.observed_policy is not None
        if outcome.observed_policy.weights_version != outcome.attempt.job.requested_weights_version:
            return GroupEligibility(
                admission.group_id, GroupDecision.DROP, ("policy_version_mismatch",)
            )
    return GroupEligibility(admission.group_id, GroupDecision.TRAIN)


def _retry_lineage_error(
    current: RolloutOutcome,
    outcomes_by_attempt: dict[str, RolloutOutcome],
    admitted_job: RolloutJob,
) -> str | None:
    """Verify that the active attempt descends exactly from the admitted job."""

    cursor = current
    visited: set[str] = set()
    while cursor.attempt.superseded_attempt_id is not None:
        if cursor.attempt.attempt_id in visited:
            return "cyclic_retry_lineage"
        visited.add(cursor.attempt.attempt_id)
        parent = outcomes_by_attempt.get(cursor.attempt.superseded_attempt_id)
        if parent is None:
            return "orphaned_retry"
        child_job = cursor.attempt.job
        parent_job = parent.attempt.job
        if (
            parent.status is not OutcomeStatus.RETRYABLE_FAILURE
            or child_job.job_id == parent_job.job_id
            or child_job.trajectory_id != parent_job.trajectory_id
            or child_job.group_id != parent_job.group_id
            or child_job.sample_id != parent_job.sample_id
            or child_job.requested_weights_version != parent_job.requested_weights_version
            or cursor.attempt.retry_count != parent.attempt.retry_count + 1
        ):
            return "invalid_retry_lineage"
        cursor = parent
    if cursor.attempt.retry_count != 0 or cursor.attempt.job != admitted_job:
        return "unadmitted_attempt"
    return None


__all__ = [
    "FailureScope",
    "GroupDecision",
    "GroupEligibility",
    "OutcomeStatus",
    "RolloutAttempt",
    "RolloutFailure",
    "RolloutGroupAdmission",
    "RolloutJob",
    "RolloutOutcome",
    "RolloutPolicyIdentity",
    "decide_group_eligibility",
]
