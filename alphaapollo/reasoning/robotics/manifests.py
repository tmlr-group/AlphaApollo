# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Immutable Robotics identities, serialization and trusted result projection.

Untrusted storage validation lives in episode_validation. The established
project_episode_evidence entry delegates to it, retaining cache-miss and logging
behavior. Reading, writing, and hashing files remain Workflow responsibilities.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from alphaapollo.common.execution.robotics.schemas import (
    PublicRobotObservation,
)
from alphaapollo.reasoning._immutable import _freeze_json_mapping, _thaw_json
from alphaapollo.reasoning.robotics.controller import (
    DriverRequest,
    EpisodeResult,
)

from .result_semantics import episode_invalid_reason

__all__ = [
    "EvaluationEvidence",
    "EpisodeProjection",
    "ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION",
    "ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION",
    "RoboticsRunManifest",
    "build_episode_evidence_payload",
    "project_episode_evidence",
    "project_episode_result",
    "robot_episode_fingerprint",
    "validate_episode_projection",
    "validate_location_free_identity",
]

logger = logging.getLogger(__name__)


# v5 binds scope and RunManifest identity, preserves complete Driver evidence,
# and records controller-interactive execution semantics.
ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION = 5
ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION = 1

_VALIDITIES = frozenset({"VALID", "EVIDENCE_INVALID", "PROTOCOL_INVALID", "SYSTEM_INVALID"})
_FAILURE_STAGES = frozenset({"reset", "settling", "driver", "policy", "horizon"})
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
            "schema_version": 1,
            "episode_execution_id": result.episode_execution_id,
            "retry_ordinal": result.retry_ordinal,
            "coverage": "partial" if result.episode_execution_id else "unavailable",
            "unavailable": [
                "b_handler_entries",
                "b_inference_snapshots",
                "external_ingress",
                "request_action_parent_links",
                "pending_backend_entries",
            ],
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
    invalid_reason = episode_invalid_reason(
        result.validity.value, result.error, result.terminal_reason
    )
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

    from .episode_validation import EpisodeEvidenceRejection, validate_episode_evidence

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


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_non_negative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _projection_value_matches(actual: object, expected: object) -> bool:
    return type(actual) is type(expected) and actual == expected
