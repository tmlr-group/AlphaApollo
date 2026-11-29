# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Immutable data contracts for robotics evaluation evidence and episode projections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from alphaapollo.domains.robotics.planning._manifests.schema import (
    REQUESTED_SCOPES,
    VALIDITIES,
    is_non_empty_string,
    is_non_negative_int,
    is_positive_int,
    is_sha256,
)


@dataclass(frozen=True, slots=True)
class EvaluationEvidence:
    """Benchmark identity and completeness evidence attached to one Episode."""

    profile_id: str
    profile_digest: str
    suite: str
    task_uid: str
    task_index: int
    rollout_index: int
    initial_state_index: int
    driver_identity: str
    requested_scope: str
    run_manifest_digest: str
    validity: str
    invalid_reason: str | None
    formal_scope: bool
    suite_task_count: int
    rollouts_per_task: int
    formal_suites: tuple[str, ...]
    evidence_digest: str

    def __post_init__(self) -> None:
        for name in (
            "profile_id",
            "profile_digest",
            "suite",
            "task_uid",
            "driver_identity",
            "validity",
        ):
            if not is_non_empty_string(getattr(self, name)):
                raise ValueError(f"evaluation.{name} must be a non-empty string")
        if self.requested_scope not in REQUESTED_SCOPES:
            raise ValueError("evaluation.requested_scope must be 'diagnostic' or 'formal'")
        if not is_sha256(self.run_manifest_digest):
            raise ValueError("evaluation.run_manifest_digest must be a lowercase SHA-256 digest")
        if self.formal_scope and self.requested_scope != "formal":
            raise ValueError("evaluation.formal_scope requires requested_scope='formal'")
        if self.validity not in VALIDITIES:
            raise ValueError(f"unsupported evaluation validity {self.validity!r}")
        if self.validity == "VALID" and self.invalid_reason is not None:
            raise ValueError("valid evaluation evidence cannot declare invalid_reason")
        if self.validity != "VALID" and not is_non_empty_string(self.invalid_reason):
            raise ValueError("invalid evaluation evidence requires invalid_reason")
        for name in ("task_index", "rollout_index", "initial_state_index"):
            if not is_non_negative_int(getattr(self, name)):
                raise ValueError(f"evaluation.{name} must be a non-negative int")
        for name in ("suite_task_count", "rollouts_per_task"):
            if not is_positive_int(getattr(self, name)):
                raise ValueError(f"evaluation.{name} must be a positive int")
        if not isinstance(self.formal_scope, bool):
            raise TypeError("evaluation.formal_scope must be a bool")
        if isinstance(self.formal_suites, (str, bytes)) or not isinstance(
            self.formal_suites, Sequence
        ):
            raise TypeError("evaluation.formal_suites must be a sequence")
        suites = tuple(self.formal_suites)
        if any(not is_non_empty_string(item) for item in suites):
            raise ValueError("evaluation.formal_suites must contain non-empty strings")
        if len(set(suites)) != len(suites):
            raise ValueError("evaluation.formal_suites must be unique")
        if self.requested_scope == "diagnostic" and suites:
            raise ValueError("diagnostic evaluation evidence cannot declare formal Suites")
        if self.requested_scope == "formal" and not suites:
            raise ValueError("formal evaluation evidence requires the formal Suite set")
        if not is_sha256(self.evidence_digest):
            raise ValueError("evaluation.evidence_digest must be a lowercase SHA-256 digest")
        object.__setattr__(self, "formal_suites", suites)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> EvaluationEvidence:
        """Validate the established JSON field names at the Reasoning boundary."""

        if not isinstance(value, Mapping):
            raise TypeError("evaluation evidence must be a mapping")
        return cls(
            profile_id=value["profile_id"],
            profile_digest=value["profile_digest"],
            suite=value["suite"],
            task_uid=value["task_uid"],
            task_index=value["task_index"],
            rollout_index=value["rollout_index"],
            initial_state_index=value["initial_state_index"],
            driver_identity=value["driver_identity"],
            requested_scope=value["requested_scope"],
            run_manifest_digest=value["run_manifest_digest"],
            validity=value["validity"],
            invalid_reason=value.get("invalid_reason"),
            formal_scope=value["formal_scope"],
            suite_task_count=value["suite_task_count"],
            rollouts_per_task=value["rollouts_per_task"],
            formal_suites=tuple(value["formal_suites"]),
            evidence_digest=value["evidence_digest"],
        )


@dataclass(frozen=True, slots=True)
class EpisodeProjection:
    """Typed values that an Episode result contributes to scoring and resume."""

    episode_id: str
    reset_seed: int
    profile_id: str
    profile_digest: str
    suite: str
    task_uid: str
    task_index: int
    rollout_index: int
    initial_state_index: int
    driver_identity: str
    requested_scope: str
    run_manifest_digest: str
    formal_scope: bool
    validity: str
    invalid_reason: str | None
    outcome: str | None
    failure_stage: str | None
    terminal_reason: str
    error: str | None
    correct: bool | None
    policy_steps: int
    driver_calls: int
    action_calls: int
    action_failures: int
    prompt_tokens: int
    completion_tokens: int

    @property
    def verdict(self) -> str:
        return self.outcome.lower() if self.outcome is not None else "invalid"

    @property
    def repeated_driver_calls(self) -> int:
        return max(0, self.driver_calls - 1)

    def evaluation_evidence(
        self,
        *,
        suite_task_count: int,
        rollouts_per_task: int,
        formal_suites: Sequence[str],
        evidence_digest: str,
    ) -> EvaluationEvidence:
        """Bind this result projection to externally resolved coverage evidence."""

        return EvaluationEvidence(
            profile_id=self.profile_id,
            profile_digest=self.profile_digest,
            suite=self.suite,
            task_uid=self.task_uid,
            task_index=self.task_index,
            rollout_index=self.rollout_index,
            initial_state_index=self.initial_state_index,
            driver_identity=self.driver_identity,
            requested_scope=self.requested_scope,
            run_manifest_digest=self.run_manifest_digest,
            validity=self.validity,
            invalid_reason=self.invalid_reason,
            formal_scope=self.formal_scope,
            suite_task_count=suite_task_count,
            rollouts_per_task=rollouts_per_task,
            formal_suites=tuple(formal_suites),
            evidence_digest=evidence_digest,
        )


@dataclass(frozen=True, slots=True)
class EpisodeEvidenceRejection:
    """First failed validation boundary; never retain untrusted payload values."""

    code: str
    path: str
