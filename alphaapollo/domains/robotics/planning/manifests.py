# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Immutable robotics manifests and pure Episode resume validation.

Reasoning owns the meaning of a robot Episode trace.  This module therefore
builds the JSON-shaped evidence payload and verifies that a resumed payload
still projects to the same typed result.  Reading, writing, and hashing files
remain Workflow responsibilities.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from alphacore.environments.robotics.schemas import (
    PublicRobotObservation,
    RobotObservation,
    to_public_robot_observation,
)

from alphaapollo.domains.robotics.planning.controller import (
    DriverRequest,
    EpisodeResult,
    EpisodeValidity,
)
from alphaapollo.reasoning._immutable import _freeze_json_mapping, _thaw_json

__all__ = [
    "EvaluationEvidence",
    "EpisodeProjection",
    "EpisodeEvidenceRejection",
    "ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION",
    "ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION",
    "RoboticsRunManifest",
    "build_episode_evidence_payload",
    "project_episode_evidence",
    "project_episode_result",
    "robot_episode_fingerprint",
    "validate_episode_projection",
    "validate_episode_evidence",
    "validate_location_free_identity",
]

logger = logging.getLogger(__name__)


# v5 binds scope and RunManifest identity, preserves complete Driver evidence,
# and records controller-interactive execution semantics.
ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION = 5
ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION = 1

_VALIDITIES = frozenset({"VALID", "EVIDENCE_INVALID", "PROTOCOL_INVALID", "SYSTEM_INVALID"})
_FAILURE_STAGES = frozenset({"reset", "settling", "driver", "policy", "horizon", "finalization"})
_MANIFEST_SECTIONS = (
    "profile",
    "dataset",
    "evaluator",
    "schedule",
    "adapter",
    "deployment",
    "backend",
    "method",
)
_MANIFEST_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "api_key_env",
        "artifact_root",
        "base_url",
        "checkpoint",
        "checkpoint_locator",
        "credential",
        "credentials",
        "cwd",
        "directory",
        "endpoint",
        "host",
        "hostname",
        "location",
        "output_directory",
        "password",
        "path",
        "port",
        "secret",
        "token",
        "uri",
        "url",
        "workdir",
        "working_directory",
    }
)
_MANIFEST_FORBIDDEN_KEY_SUFFIXES = (
    "_credential",
    "_credentials",
    "_directory",
    "_endpoint",
    "_host",
    "_location",
    "_locator",
    "_password",
    "_path",
    "_port",
    "_secret",
    "_token",
    "_uri",
    "_url",
)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_location_free_identity(value: object, *, path: str) -> None:
    """Reject fields and values that cannot enter a persisted run identity."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized_key = key.strip().lower().replace("-", "_")
            if normalized_key in _MANIFEST_FORBIDDEN_KEYS or normalized_key.endswith(
                _MANIFEST_FORBIDDEN_KEY_SUFFIXES
            ):
                raise ValueError(
                    f"RunManifest must not persist location or credential field {path}.{key}"
                )
            validate_location_free_identity(item, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            validate_location_free_identity(item, path=f"{path}[{index}]")
    elif isinstance(value, str) and (
        value.startswith(("/", "~/", "file://"))
        or "://" in value
        or (len(value) >= 3 and value[1] == ":" and value[2] in {"/", "\\"})
    ):
        raise ValueError(f"RunManifest must not persist location value {path}")


@dataclass(frozen=True, slots=True)
class RoboticsRunManifest:
    """Resolved, location-free identity fixed before the first robot reset."""

    requested_scope: str
    profile: Mapping[str, Any]
    dataset: Mapping[str, Any]
    evaluator: Mapping[str, Any]
    schedule: Mapping[str, Any]
    adapter: Mapping[str, Any]
    deployment: Mapping[str, Any]
    backend: Mapping[str, Any]
    method: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.requested_scope not in {"diagnostic", "formal"}:
            raise ValueError("RunManifest requested_scope must be 'diagnostic' or 'formal'")
        for name in _MANIFEST_SECTIONS:
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"RunManifest {name} must be a mapping")
            frozen = _freeze_json_mapping(value, where=f"RunManifest.{name}")
            validate_location_free_identity(frozen, path=f"$.{name}")
            object.__setattr__(self, name, frozen)

    @property
    def method_identity(self) -> str:
        payload = {
            "profile": _thaw_json(self.profile),
            "dataset": _thaw_json(self.dataset),
            "adapter": _thaw_json(self.adapter),
            "deployment": _thaw_json(self.deployment),
            "backend": _thaw_json(self.backend),
            "method": _thaw_json(self.method),
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def to_json(self) -> dict[str, Any]:
        return {
            "run_manifest_schema_version": ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION,
            "requested_scope": self.requested_scope,
            **{name: _thaw_json(getattr(self, name)) for name in _MANIFEST_SECTIONS},
            "method_identity": self.method_identity,
        }

    @property
    def digest(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_json()).encode("utf-8")).hexdigest()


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
            if not _is_non_empty_string(getattr(self, name)):
                raise ValueError(f"evaluation.{name} must be a non-empty string")
        if self.requested_scope not in {"diagnostic", "formal"}:
            raise ValueError("evaluation.requested_scope must be 'diagnostic' or 'formal'")
        if not _is_sha256(self.run_manifest_digest):
            raise ValueError("evaluation.run_manifest_digest must be a lowercase SHA-256 digest")
        if self.formal_scope and self.requested_scope != "formal":
            raise ValueError("evaluation.formal_scope requires requested_scope='formal'")
        if self.validity not in _VALIDITIES:
            raise ValueError(f"unsupported evaluation validity {self.validity!r}")
        if self.validity == "VALID" and self.invalid_reason is not None:
            raise ValueError("valid evaluation evidence cannot declare invalid_reason")
        if self.validity != "VALID" and not _is_non_empty_string(self.invalid_reason):
            raise ValueError("invalid evaluation evidence requires invalid_reason")
        for name in ("task_index", "rollout_index", "initial_state_index"):
            if not _is_non_negative_int(getattr(self, name)):
                raise ValueError(f"evaluation.{name} must be a non-negative int")
        for name in ("suite_task_count", "rollouts_per_task"):
            if not _is_positive_int(getattr(self, name)):
                raise ValueError(f"evaluation.{name} must be a positive int")
        if not isinstance(self.formal_scope, bool):
            raise TypeError("evaluation.formal_scope must be a bool")
        if isinstance(self.formal_suites, (str, bytes)) or not isinstance(
            self.formal_suites, Sequence
        ):
            raise TypeError("evaluation.formal_suites must be a sequence")
        suites = tuple(self.formal_suites)
        if any(not _is_non_empty_string(item) for item in suites):
            raise ValueError("evaluation.formal_suites must contain non-empty strings")
        if len(set(suites)) != len(suites):
            raise ValueError("evaluation.formal_suites must be unique")
        if self.requested_scope == "diagnostic" and suites:
            raise ValueError("diagnostic evaluation evidence cannot declare formal Suites")
        if self.requested_scope == "formal" and not suites:
            raise ValueError("formal evaluation evidence requires the formal Suite set")
        if not _is_sha256(self.evidence_digest):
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


def build_episode_evidence_payload(
    result: EpisodeResult,
    *,
    evaluator_identity: str,
) -> dict[str, Any]:
    """Project one in-memory Episode into the established schema-v5 payload."""

    if not isinstance(result, EpisodeResult):
        raise TypeError("result must be an EpisodeResult")
    if not _is_non_empty_string(evaluator_identity):
        raise ValueError("evaluator_identity must be a non-empty string")
    return {
        "episode_evidence_schema_version": ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
        "evaluator_identity": evaluator_identity,
        "execution": {
            "schema_version": 2 if result.execution_evidence else 1,
            "episode_execution_id": result.episode_execution_id,
            "retry_ordinal": result.retry_ordinal,
            "coverage": "partial" if result.episode_execution_id else "unavailable",
            "unavailable": [
                "unreported_remote_model_execution",
                "earlier_retries",
                "external_ingress",
            ],
            "boundaries": _thaw_json(result.execution_evidence),
        },
        "episode": result.spec.to_dict(),
        "reset": None if result.reset is None else result.reset.to_dict(),
        "result": {
            "validity": result.validity.value,
            "outcome": None if result.outcome is None else result.outcome.value,
            "correct": result.correct,
            "failure_stage": (None if result.failure_stage is None else result.failure_stage.value),
            "terminal_reason": result.terminal_reason,
            "policy_steps": result.policy_steps,
            "error": result.error,
        },
        "actions": [
            {
                "phase": action.phase.value,
                "phase_index": action.phase_index,
                "action": action.action.to_dict(),
                "steps_before": action.steps_before,
                "transition": action.transition.to_dict(),
            }
            for action in result.actions
        ],
        "action_attempts": [
            {
                "phase": attempt.phase.value,
                "phase_index": attempt.phase_index,
                "action": attempt.action.to_dict(),
                "steps_before": attempt.steps_before,
                "steps_after": attempt.steps_after,
                "consumed": attempt.consumed,
                "transition": (
                    None if attempt.transition is None else attempt.transition.to_dict()
                ),
                "error": attempt.error,
                "backend_entered": attempt.backend_entered,
                "failure_stage": attempt.failure_stage,
                "action_attempt_id": (
                    f"{result.episode_execution_id}/action/{index}"
                    if result.episode_execution_id is not None
                    else None
                ),
            }
            for index, attempt in enumerate(result.action_attempts)
        ],
        "driver_attempts": [
            {
                "request": _driver_request_payload(attempt.request),
                "execution": {
                    "episode_execution_id": attempt.request.episode_execution_id,
                    "driver_call_id": (
                        f"{attempt.request.episode_execution_id}/driver/{attempt.request.call_index}"
                        if attempt.request.episode_execution_id is not None
                        else None
                    ),
                },
                "decision": (
                    None
                    if attempt.decision is None
                    else {
                        "actions": [action.to_dict() for action in attempt.decision.actions],
                        "stop_reason": (
                            None
                            if attempt.decision.stop_reason is None
                            else attempt.decision.stop_reason.value
                        ),
                        "usage": dict(attempt.decision.usage),
                        "evidence": _thaw_json(attempt.decision.evidence),
                    }
                ),
                "executed_actions": attempt.executed_actions,
                "discarded_actions": _driver_discarded_actions(attempt),
                "error": attempt.error,
            }
            for attempt in result.driver_attempts
        ],
    }


def project_episode_result(result: EpisodeResult) -> EpisodeProjection:
    """Return the scoring projection of a validated in-memory Episode result."""

    if not isinstance(result, EpisodeResult):
        raise TypeError("result must be an EpisodeResult")
    usage: dict[str, int] = {}
    for attempt in result.driver_attempts:
        if attempt.decision is None:
            continue
        for key, value in attempt.decision.usage.items():
            usage[key] = usage.get(key, 0) + value
    invalid_reason = None
    if result.validity is not EpisodeValidity.VALID:
        invalid_reason = result.error or result.terminal_reason
    spec = result.spec
    return EpisodeProjection(
        episode_id=spec.episode_id,
        reset_seed=spec.reset_seed,
        profile_id=spec.profile_id,
        profile_digest=spec.profile_digest,
        suite=spec.suite,
        task_uid=spec.task_uid,
        task_index=spec.task_index,
        rollout_index=spec.rollout_index,
        initial_state_index=spec.initial_state_index,
        driver_identity=spec.driver_identity,
        requested_scope=spec.requested_scope,
        run_manifest_digest=spec.run_manifest_digest,
        formal_scope=spec.formal_scope,
        validity=result.validity.value,
        invalid_reason=invalid_reason,
        outcome=None if result.outcome is None else result.outcome.value,
        failure_stage=None if result.failure_stage is None else result.failure_stage.value,
        terminal_reason=result.terminal_reason,
        error=result.error,
        correct=result.correct,
        policy_steps=result.policy_steps,
        driver_calls=len(result.driver_attempts),
        action_calls=len(result.action_attempts),
        action_failures=sum(attempt.error is not None for attempt in result.action_attempts),
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
    )


def robot_episode_fingerprint(episode: Mapping[str, Any]) -> str | None:
    """Hash a complete private Episode mapping in its historical JSON form."""

    if not isinstance(episode, Mapping):
        return None
    try:
        encoded = json.dumps(
            episode,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def project_episode_evidence(
    evidence: Mapping[str, Any],
    *,
    expected_fingerprint: str,
    evaluator_identity: str | None = None,
) -> EpisodeProjection | None:
    """Validate a schema-v5 payload and return its canonical typed projection.

    ``None`` deliberately represents a cache miss: resume callers can rerun the
    Episode without turning malformed or tampered persisted data into a score.
    DEBUG logging names the first rejected boundary without exposing payload
    values. Nested ledger checks report their boundary, not a guessed leaf.
    """

    projection = validate_episode_evidence(
        evidence,
        expected_fingerprint=expected_fingerprint,
        evaluator_identity=evaluator_identity,
    )
    if isinstance(projection, EpisodeEvidenceRejection):
        logger.debug(
            "robotics episode evidence rejected: %s at %s",
            projection.code,
            projection.path,
            extra={
                "evidence_rejection_code": projection.code,
                "evidence_rejection_path": projection.path,
            },
        )
        return None
    return projection


@dataclass(frozen=True, slots=True)
class EpisodeEvidenceRejection:
    """First failed validation boundary; never retain untrusted payload values."""

    code: str
    path: str


def validate_episode_evidence(
    evidence: Mapping[str, Any],
    *,
    expected_fingerprint: str,
    evaluator_identity: str | None = None,
) -> EpisodeProjection | EpisodeEvidenceRejection:
    """Validate stored evidence and return its projection or first rejected boundary.

    Unlike the cache-oriented project_episode_evidence wrapper, this function
    preserves a safe rejection code/path and emits no log message. It performs
    the same checks; file I/O, JSON decoding and digest verification remain with
    the caller. Live EpisodeResult serialization does not pass through it.
    """

    if not isinstance(evidence, Mapping):
        return EpisodeEvidenceRejection("invalid_shape", "$")
    if not _is_sha256(expected_fingerprint):
        raise ValueError("expected_fingerprint must be a lowercase SHA-256 digest")
    if evaluator_identity is not None and not _is_non_empty_string(evaluator_identity):
        raise ValueError("evaluator_identity must be a non-empty string or None")
    stored_evaluator = evidence.get("evaluator_identity")
    if evidence.get("episode_evidence_schema_version") != ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION:
        return EpisodeEvidenceRejection("unsupported_schema", "$.episode_evidence_schema_version")
    if not _is_non_empty_string(stored_evaluator):
        return EpisodeEvidenceRejection("invalid_field", "$.evaluator_identity")
    if evaluator_identity is not None and stored_evaluator != evaluator_identity:
        return EpisodeEvidenceRejection("identity_mismatch", "$.evaluator_identity")

    episode = evidence.get("episode")
    reset = evidence.get("reset")
    result = evidence.get("result")
    actions = evidence.get("actions")
    action_attempts = evidence.get("action_attempts")
    driver_attempts = evidence.get("driver_attempts")
    for field, value, expected_type in (
        ("episode", episode, Mapping),
        ("result", result, Mapping),
        ("actions", actions, list),
        ("action_attempts", action_attempts, list),
        ("driver_attempts", driver_attempts, list),
    ):
        if not isinstance(value, expected_type):
            return EpisodeEvidenceRejection("invalid_shape", f"$.{field}")
    if robot_episode_fingerprint(episode) != expected_fingerprint:
        return EpisodeEvidenceRejection("identity_mismatch", "$.episode")

    episode_strings = (
        "episode_id",
        "profile_id",
        "profile_digest",
        "suite",
        "task_uid",
        "requested_scope",
        "run_manifest_digest",
        "driver_identity",
    )
    episode_indexes = (
        "task_index",
        "rollout_index",
        "initial_state_index",
        "reset_seed",
    )
    for key in episode_strings:
        if not _is_non_empty_string(episode.get(key)):
            return EpisodeEvidenceRejection("invalid_field", f"$.episode.{key}")
    for key in episode_indexes:
        if not _is_non_negative_int(episode.get(key)):
            return EpisodeEvidenceRejection("invalid_field", f"$.episode.{key}")
    if episode.get("requested_scope") not in {"diagnostic", "formal"}:
        return EpisodeEvidenceRejection("invalid_field", "$.episode.requested_scope")
    if episode.get("episode_timeout_s") is not None and not _is_positive_int(
        episode["episode_timeout_s"]
    ):
        return EpisodeEvidenceRejection("invalid_field", "$.episode.episode_timeout_s")
    if "episode_timeout_excludes_model_calls" in episode and (
        episode["episode_timeout_excludes_model_calls"] is not True
        or episode.get("episode_timeout_s") is None
    ):
        # Only the enabled form is serialized; absence means the default.
        return EpisodeEvidenceRejection(
            "invalid_field", "$.episode.episode_timeout_excludes_model_calls"
        )
    if not _is_sha256(episode.get("run_manifest_digest")):
        return EpisodeEvidenceRejection("invalid_field", "$.episode.run_manifest_digest")
    if type(episode.get("formal_scope")) is not bool or (
        episode.get("formal_scope") is True and episode.get("requested_scope") != "formal"
    ):
        return EpisodeEvidenceRejection("inconsistent_scope", "$.episode.formal_scope")

    required_result_fields = {
        "validity",
        "outcome",
        "correct",
        "failure_stage",
        "terminal_reason",
        "policy_steps",
        "error",
    }
    if not required_result_fields.issubset(result):
        return EpisodeEvidenceRejection("missing_result_fields", "$.result")
    validity = result["validity"]
    outcome = result["outcome"]
    failure_stage = result["failure_stage"]
    terminal_reason = result["terminal_reason"]
    error = result["error"]
    if not isinstance(validity, str) or validity not in _VALIDITIES:
        return EpisodeEvidenceRejection("invalid_field", "$.result.validity")
    if not _is_non_empty_string(terminal_reason):
        return EpisodeEvidenceRejection("invalid_field", "$.result.terminal_reason")
    if failure_stage is not None and (
        not isinstance(failure_stage, str) or failure_stage not in _FAILURE_STAGES
    ):
        return EpisodeEvidenceRejection("invalid_field", "$.result.failure_stage")
    if error is not None and not _is_non_empty_string(error):
        return EpisodeEvidenceRejection("invalid_field", "$.result.error")
    if validity == "VALID":
        if (
            not isinstance(outcome, str)
            or outcome not in {"SUCCESS", "FAILURE"}
            or error is not None
        ):
            return EpisodeEvidenceRejection("inconsistent_outcome", "$.result")
        correct: bool | None = outcome == "SUCCESS"
        invalid_reason = None
    else:
        if outcome is not None or result["correct"] is not None:
            return EpisodeEvidenceRejection("inconsistent_outcome", "$.result")
        correct = None
        invalid_reason = error or terminal_reason
    if not _projection_value_matches(result["correct"], correct):
        return EpisodeEvidenceRejection("projection_mismatch", "$.result.correct")

    action_metrics = _action_attempt_metrics(action_attempts)
    if action_metrics is None:
        return EpisodeEvidenceRejection("invalid_action_ledger", "$.action_attempts")
    policy_steps, action_calls, action_failures = action_metrics
    if not _projection_value_matches(result["policy_steps"], policy_steps):
        return EpisodeEvidenceRejection("projection_mismatch", "$.result.policy_steps")

    driver_metrics = _driver_attempt_metrics(driver_attempts, episode, action_attempts, reset)
    if driver_metrics is None:
        return EpisodeEvidenceRejection("invalid_driver_ledger", "$.driver_attempts")
    if not _driver_observations_match(
        driver_attempts,
        episode=episode,
        reset=reset,
        actions=actions,
    ):
        return EpisodeEvidenceRejection("inconsistent_observations", "$.driver_attempts")
    execution = evidence.get("execution")
    boundaries = execution.get("boundaries") if isinstance(execution, Mapping) else None
    wall_time_budget = (
        boundaries.get("wall_time_budget") if isinstance(boundaries, Mapping) else None
    )
    if not _driver_stop_semantics_match(
        driver_attempts,
        result,
        episode=episode,
        actions=actions,
        wall_time_budget=wall_time_budget,
    ):
        return EpisodeEvidenceRejection("inconsistent_stop", "$.result.terminal_reason")
    driver_calls, prompt_tokens, completion_tokens = driver_metrics

    return EpisodeProjection(
        episode_id=episode["episode_id"],
        reset_seed=episode["reset_seed"],
        profile_id=episode["profile_id"],
        profile_digest=episode["profile_digest"],
        suite=episode["suite"],
        task_uid=episode["task_uid"],
        task_index=episode["task_index"],
        rollout_index=episode["rollout_index"],
        initial_state_index=episode["initial_state_index"],
        driver_identity=episode["driver_identity"],
        requested_scope=episode["requested_scope"],
        run_manifest_digest=episode["run_manifest_digest"],
        formal_scope=episode["formal_scope"],
        validity=validity,
        invalid_reason=invalid_reason,
        outcome=outcome,
        failure_stage=failure_stage,
        terminal_reason=terminal_reason,
        error=error,
        correct=correct,
        policy_steps=policy_steps,
        driver_calls=driver_calls,
        action_calls=action_calls,
        action_failures=action_failures,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def validate_episode_projection(
    expected: EpisodeProjection,
    evidence: Mapping[str, Any],
    *,
    expected_fingerprint: str,
    evaluator_identity: str | None = None,
) -> bool:
    """Return whether persisted evidence exactly matches an expected projection."""

    if not isinstance(expected, EpisodeProjection):
        raise TypeError("expected must be an EpisodeProjection")
    return (
        project_episode_evidence(
            evidence,
            expected_fingerprint=expected_fingerprint,
            evaluator_identity=evaluator_identity,
        )
        == expected
    )


def _driver_discarded_actions(attempt: object) -> int | None:
    decision = getattr(attempt, "decision", None)
    if decision is None:
        return None
    if decision.evidence.get("execution_mode") == "interactive":
        return 0
    return len(decision.actions) - attempt.executed_actions


def _driver_request_payload(request: DriverRequest) -> dict[str, Any]:
    if not isinstance(request, DriverRequest):
        raise TypeError("Driver evidence request must be a DriverRequest")
    return {
        "episode_id": request.episode_id,
        "instruction": request.instruction,
        "suite": request.suite,
        "task_index": request.task_index,
        "rollout_index": request.rollout_index,
        "initial_state_index": request.initial_state_index,
        "observation": _public_observation_payload(request.observation),
        "prediction_horizon": request.prediction_horizon,
        "remaining_policy_steps": request.remaining_policy_steps,
        "call_index": request.call_index,
    }


def _public_observation_payload(observation: PublicRobotObservation) -> dict[str, Any]:
    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    proprioception = observation.proprioception
    proprioception_payload = None
    if proprioception is not None:
        proprioception_payload = {
            name: list(value)
            for name in (
                "joint_positions_rad",
                "gripper_joint_positions_m",
                "end_effector_position_m",
                "end_effector_quaternion_xyzw",
            )
            if (value := getattr(proprioception, name)) is not None
        }
        proprioception_payload["end_effector_frame"] = proprioception.end_effector_frame
        if proprioception.gripper_closed is not None:
            proprioception_payload["gripper_closed"] = proprioception.gripper_closed
    return {
        "rgb_views": [
            {
                "name": view.name,
                "role": view.role.value,
                "orientation": None if view.orientation is None else view.orientation.value,
                "image_handle": {
                    "artifact_id": view.artifact_ref.id,
                    "media_type": view.artifact_ref.type,
                },
            }
            for view in observation.rgb_views
        ],
        "proprioception": proprioception_payload,
    }


def _action_attempt_metrics(attempts: list[object]) -> tuple[int, int, int] | None:
    policy_steps = 0
    failures = 0
    for attempt in attempts:
        if not isinstance(attempt, Mapping):
            return None
        phase = attempt.get("phase")
        consumed = attempt.get("consumed")
        error = attempt.get("error")
        if (
            not isinstance(phase, str)
            or phase not in {"settling", "policy"}
            or type(consumed) is not bool
            or (error is not None and not _is_non_empty_string(error))
        ):
            return None
        policy_steps += phase == "policy" and consumed
        failures += error is not None
    return policy_steps, len(attempts), failures


def _settling(episode: Mapping[str, Any]) -> bool:
    value = episode.get("settling_steps")
    task = episode.get("task")
    if isinstance(task, Mapping) and task.get("benchmark") in {"robocasa", "robodojo", "vlabench"}:
        return type(value) is int and value == 0
    return _is_positive_int(value)


def _driver_attempt_metrics(
    attempts: list[object],
    episode: Mapping[str, Any],
    action_attempts: list[object],
    reset: object = None,
) -> tuple[int, int, int] | None:
    task = episode.get("task")
    policy_horizon = episode.get("policy_horizon")
    settling_steps = episode.get("settling_steps")
    if (
        not isinstance(task, Mapping)
        or not _is_positive_int(policy_horizon)
        or not _settling(episode)
    ):
        return None
    instruction = task.get("instruction")
    if task.get("benchmark") in {"robocasa", "robodojo", "vlabench"} and isinstance(reset, Mapping):
        observation = reset.get("observation")
        state = observation.get("state") if isinstance(observation, Mapping) else None
        instruction = state.get("instruction") if isinstance(state, Mapping) else None
        if not _is_non_empty_string(instruction):
            return None
    expected_request = {
        "episode_id": episode.get("episode_id"),
        "instruction": instruction,
        "suite": episode.get("suite"),
        "task_index": episode.get("task_index"),
        "rollout_index": episode.get("rollout_index"),
        "initial_state_index": episode.get("initial_state_index"),
        "prediction_horizon": episode.get("prediction_horizon"),
    }
    request_fields = {*expected_request, "observation", "remaining_policy_steps", "call_index"}
    prompt_tokens = 0
    completion_tokens = 0
    policy_steps_before = 0
    interactive_calls = 0
    for call_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            return None
        request = attempt.get("request")
        decision = attempt.get("decision")
        error = attempt.get("error")
        executed_actions = attempt.get("executed_actions")
        if (
            not isinstance(request, Mapping)
            or set(request) != request_fields
            or any(
                not _projection_value_matches(request.get(key), expected)
                for key, expected in expected_request.items()
            )
            or not _projection_value_matches(request.get("call_index"), call_index)
            or not _projection_value_matches(
                request.get("remaining_policy_steps"),
                policy_horizon - policy_steps_before,
            )
            or not _is_non_negative_int(executed_actions)
            or executed_actions > policy_horizon - policy_steps_before
            or (error is not None and not _is_non_empty_string(error))
        ):
            return None
        if decision is None:
            if executed_actions != 0 or attempt.get("discarded_actions") is not None:
                return None
            continue
        if not isinstance(decision, Mapping) or set(decision) != {
            "actions",
            "stop_reason",
            "usage",
            "evidence",
        }:
            return None
        decision_actions = decision.get("actions")
        stop_reason = decision.get("stop_reason")
        usage = decision.get("usage")
        decision_evidence = decision.get("evidence")
        if (
            not isinstance(decision_actions, list)
            or (
                stop_reason is not None
                and (
                    not isinstance(stop_reason, str)
                    or stop_reason not in {"completed", "method_budget_exhausted", "unrecoverable"}
                )
            )
            or bool(decision_actions) == (stop_reason is not None)
            or not isinstance(usage, Mapping)
            or not isinstance(decision_evidence, Mapping)
        ):
            return None
        interactive = decision_evidence.get("execution_mode") == "interactive"
        if interactive:
            interactive_calls += 1
            action_attempt_start = decision_evidence.get("action_attempt_start")
            action_attempt_end = decision_evidence.get("action_attempt_end")
            if (
                decision_actions
                or stop_reason is None
                or attempt.get("discarded_actions") != 0
                or not _is_non_negative_int(action_attempt_start)
                or not _is_non_negative_int(action_attempt_end)
                or action_attempt_end < action_attempt_start
                or action_attempt_start != settling_steps + policy_steps_before
                or action_attempt_end > len(action_attempts)
                or not _interactive_action_attempts_match(
                    action_attempts[action_attempt_start:action_attempt_end],
                    policy_steps_before=policy_steps_before,
                    executed_actions=executed_actions,
                    driver_error=error,
                )
            ):
                return None
        elif executed_actions > len(decision_actions) or not _projection_value_matches(
            attempt.get("discarded_actions"), len(decision_actions) - executed_actions
        ):
            return None
        for key, value in usage.items():
            if not _is_non_empty_string(key) or not _is_non_negative_int(value):
                return None
        prompt_tokens += usage.get("prompt_tokens", 0)
        completion_tokens += usage.get("completion_tokens", 0)
        policy_steps_before += executed_actions
    if interactive_calls and (interactive_calls != 1 or len(attempts) != 1):
        return None
    return len(attempts), prompt_tokens, completion_tokens


def _interactive_action_attempts_match(
    attempts: list[object],
    *,
    policy_steps_before: int,
    executed_actions: int,
    driver_error: object,
) -> bool:
    if len(attempts) < executed_actions or len(attempts) > executed_actions + 1:
        return False
    if driver_error is None and len(attempts) != executed_actions:
        return False
    consumed = 0
    for offset, attempt in enumerate(attempts):
        if (
            not isinstance(attempt, Mapping)
            or attempt.get("phase") != "policy"
            or not _projection_value_matches(
                attempt.get("phase_index"), policy_steps_before + consumed
            )
        ):
            return False
        if attempt.get("consumed") is True:
            consumed += 1
            continue
        if (
            attempt.get("consumed") is not False
            or offset != len(attempts) - 1
            or driver_error is None
            or not _is_non_empty_string(attempt.get("error"))
        ):
            return False
    return consumed == executed_actions


def _driver_observations_match(
    attempts: list[object],
    *,
    episode: Mapping[str, Any],
    reset: object,
    actions: list[object],
) -> bool:
    if not attempts:
        return True
    settling_steps = episode.get("settling_steps")
    if not _settling(episode) or not isinstance(reset, Mapping):
        return False
    private_observation = reset.get("observation")
    if not isinstance(private_observation, Mapping):
        return False

    action_index = 0
    for settling_index in range(settling_steps):
        if action_index >= len(actions):
            return False
        private_observation = _action_observation(
            actions[action_index], phase="settling", phase_index=settling_index
        )
        if private_observation is None:
            return False
        action_index += 1

    policy_index = 0
    final_attempt_index = len(attempts) - 1
    for attempt_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            return False
        request = attempt.get("request")
        executed_actions = attempt.get("executed_actions")
        if not isinstance(request, Mapping) or not _is_non_negative_int(executed_actions):
            return False
        projected = _project_public_observation(private_observation)
        if projected is None or not _projection_value_matches(
            request.get("observation"), projected
        ):
            return False

        available_actions = 0
        while available_actions < executed_actions and action_index < len(actions):
            candidate = _action_observation(
                actions[action_index], phase="policy", phase_index=policy_index
            )
            if candidate is None:
                return False
            private_observation = candidate
            action_index += 1
            policy_index += 1
            available_actions += 1

        is_final_error = attempt_index == final_attempt_index and attempt.get("error") is not None
        if is_final_error:
            if available_actions not in {executed_actions, max(0, executed_actions - 1)}:
                return False
        elif available_actions != executed_actions:
            return False
        if attempt_index < final_attempt_index and attempt.get("error") is not None:
            return False
    return action_index == len(actions)


def _action_observation(
    action: object,
    *,
    phase: str,
    phase_index: int,
) -> Mapping[str, Any] | None:
    if (
        not isinstance(action, Mapping)
        or action.get("phase") != phase
        or not _projection_value_matches(action.get("phase_index"), phase_index)
    ):
        return None
    transition = action.get("transition")
    if not isinstance(transition, Mapping):
        return None
    observation = transition.get("observation")
    return observation if isinstance(observation, Mapping) else None


def _project_public_observation(value: Mapping[str, Any]) -> dict[str, Any] | None:
    if set(value) != {"state", "artifact_refs", "timestamp", "backend_metadata"}:
        return None
    try:
        private = RobotObservation(
            state=value["state"],
            artifact_refs=value["artifact_refs"],
            timestamp=value["timestamp"],
            backend_metadata=value["backend_metadata"],
        )
        public = to_public_robot_observation(private)
    except (KeyError, TypeError, ValueError):
        return None
    return _public_observation_payload(public)


# Pausing and re-arming the episode alarm around each model call is exact only
# to scheduling jitter, so charged and excluded time reconcile within this slack.
_WALL_TIME_TOLERANCE_S = 0.1
_MODEL_CALL_BUDGET_KEYS = ("excluded_model_call_s", "charged_s", "model_calls")


def _charged_wall_time_reaches_limit(
    budget: Mapping[str, Any], episode: Mapping[str, Any], limit: int, elapsed: float
) -> bool:
    """Ground an exhausted budget in charged time when model calls are excluded."""

    excludes = episode.get("episode_timeout_excludes_model_calls") is True
    if not excludes:
        # Records without exclusion keep the original elapsed-time contract.
        return not any(key in budget for key in _MODEL_CALL_BUDGET_KEYS)
    excluded = budget.get("excluded_model_call_s")
    charged = budget.get("charged_s")
    calls = budget.get("model_calls")
    return (
        all(type(value) in (int, float) for value in (excluded, charged))
        and all(math.isfinite(value) and value >= 0 for value in (excluded, charged))
        and type(calls) is int
        and calls >= 0
        and (calls > 0 or excluded == 0)
        and abs(charged + excluded - elapsed) <= _WALL_TIME_TOLERANCE_S
        and charged >= limit - _WALL_TIME_TOLERANCE_S
    )


def _driver_stop_semantics_match(
    attempts: list[object],
    result: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    actions: list[object],
    wall_time_budget: object = None,
) -> bool:
    terminal_reason = result.get("terminal_reason")
    stop_attempts: list[tuple[int, Mapping[str, Any], str]] = []
    interactive_attempts: list[tuple[int, Mapping[str, Any]]] = []
    for attempt_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            return False
        decision = attempt.get("decision")
        if not isinstance(decision, Mapping):
            continue
        decision_evidence = decision.get("evidence")
        if (
            isinstance(decision_evidence, Mapping)
            and decision_evidence.get("execution_mode") == "interactive"
        ):
            interactive_attempts.append((attempt_index, attempt))
        if decision.get("stop_reason") is None:
            continue
        stop_reason = decision.get("stop_reason")
        if not isinstance(stop_reason, str):
            return False
        stop_attempts.append((attempt_index, attempt, stop_reason))
    if any(index != len(attempts) - 1 for index, _attempt, _reason in stop_attempts):
        return False

    if terminal_reason == "episode_wall_time_exhausted":
        limit = episode.get("episode_timeout_s")
        if not isinstance(wall_time_budget, Mapping):
            return False
        elapsed = wall_time_budget.get("elapsed_s")
        return (
            type(limit) is int
            and limit > 0
            and type(wall_time_budget.get("limit_s")) is int
            and wall_time_budget["limit_s"] == limit
            and wall_time_budget.get("exhausted") is True
            and type(elapsed) in (int, float)
            and math.isfinite(elapsed)
            and elapsed >= limit
            and _charged_wall_time_reaches_limit(wall_time_budget, episode, limit, elapsed)
            and result.get("validity") == "VALID"
            and result.get("outcome") == "FAILURE"
            and result.get("failure_stage") in {"reset", "settling", "driver", "policy", "horizon"}
            and result.get("error") is None
        )

    if result.get("failure_stage") == "finalization":
        # A resource owner can invalidate an otherwise completed controller
        # result after flushing native evidence. That is not a Driver failure.
        return (
            result.get("validity") != "VALID"
            and _is_non_empty_string(result.get("error"))
            and not str(terminal_reason).startswith("driver_stop:")
        )

    expected_stop_reason = {
        "driver_stop:completed": "completed",
        "driver_stop:method_budget_exhausted": "method_budget_exhausted",
        "driver_stop:unrecoverable": "unrecoverable",
    }.get(terminal_reason)
    if expected_stop_reason is None:
        if interactive_attempts:
            return (
                len(interactive_attempts) == 1
                and interactive_attempts[0][0] == len(attempts) - 1
                and len(stop_attempts) == 1
                and _interactive_terminal_result_is_grounded(
                    result, episode=episode, actions=actions
                )
                and (
                    result.get("validity") == "VALID"
                    or (
                        _is_non_empty_string(interactive_attempts[0][1].get("error"))
                        and interactive_attempts[0][1].get("error") == result.get("error")
                    )
                )
                and not (
                    isinstance(terminal_reason, str) and terminal_reason.startswith("driver_stop:")
                )
            )
        return not stop_attempts and not (
            isinstance(terminal_reason, str) and terminal_reason.startswith("driver_stop:")
        )
    if len(stop_attempts) != 1:
        return False
    _attempt_index, final_attempt, stop_reason = stop_attempts[0]
    if stop_reason != expected_stop_reason:
        return False
    final_decision = final_attempt.get("decision")
    final_evidence = final_decision.get("evidence") if isinstance(final_decision, Mapping) else None
    interactive = (
        isinstance(final_evidence, Mapping)
        and final_evidence.get("execution_mode") == "interactive"
    )
    if terminal_reason == "driver_stop:completed" or (
        interactive and terminal_reason == "driver_stop:method_budget_exhausted"
    ):
        return (
            final_attempt.get("error") is None
            and result.get("validity") == "VALID"
            and result.get("outcome") == "FAILURE"
            and result.get("failure_stage") == "driver"
            and result.get("error") is None
        )
    expected_validity = (
        "EVIDENCE_INVALID"
        if terminal_reason == "driver_stop:method_budget_exhausted"
        else "SYSTEM_INVALID"
    )
    return (
        _is_non_empty_string(final_attempt.get("error"))
        and final_attempt.get("error") == result.get("error")
        and result.get("validity") == expected_validity
        and result.get("outcome") is None
        and result.get("failure_stage") == "driver"
    )


def _interactive_terminal_result_is_grounded(
    result: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    actions: list[object],
) -> bool:
    if result.get("validity") != "VALID":
        return True
    outcome = result.get("outcome")
    if outcome == "SUCCESS":
        policy_actions = [
            action
            for action in actions
            if isinstance(action, Mapping) and action.get("phase") == "policy"
        ]
        if not policy_actions:
            return False
        transition = policy_actions[-1].get("transition")
        return isinstance(transition, Mapping) and transition.get("success") is True
    if outcome == "FAILURE" and result.get("terminal_reason") == "policy_horizon_exhausted":
        return _projection_value_matches(result.get("policy_steps"), episode.get("policy_horizon"))
    benchmark = episode.get("task", {}).get("benchmark")
    # Keep historical VLABench evidence readable. The current protocol scores
    # native last() as success and no longer produces this legacy failure reason.
    if outcome == "FAILURE" and benchmark in {"robodojo", "vlabench"}:
        transition = actions[-1].get("transition") if actions else None
        return (
            isinstance(transition, Mapping)
            and (
                benchmark == "robodojo"
                or (
                    result.get("terminal_reason") == "environment_last_without_success"
                    and transition.get("truncated") is True
                    and transition.get("terminated") is False
                )
            )
            and transition.get("success") is False
            and (transition.get("terminated") is True or transition.get("truncated") is True)
            and transition.get("termination_reason") == result.get("terminal_reason")
        )
    return False


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_non_negative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _projection_value_matches(actual: object, expected: object) -> bool:
    return type(actual) is type(expected) and actual == expected


def robot_episode_plan_digest(episodes: Sequence[Mapping[str, Any]]) -> str:
    """Bind planned inputs before deployment resolves runtime identities."""
    payload = [
        {
            key: value
            for key, value in episode.items()
            if key not in {"run_manifest_digest", "driver_identity", "formal_scope"}
        }
        for episode in episodes
    ]
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
