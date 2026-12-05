# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Persisted schema-v5 episode evidence validation and cache projection."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, NamedTuple

from alphaapollo.domains.robotics.planning._manifests.identity import robot_episode_fingerprint
from alphaapollo.domains.robotics.planning._manifests.ledgers import (
    action_attempt_metrics,
    driver_attempt_metrics,
    driver_observations_match,
)
from alphaapollo.domains.robotics.planning._manifests.models import (
    EpisodeEvidenceRejection,
    EpisodeProjection,
)
from alphaapollo.domains.robotics.planning._manifests.schema import (
    FAILURE_STAGES,
    REQUESTED_SCOPES,
    ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
    VALIDITIES,
    is_non_empty_string,
    is_non_negative_int,
    is_positive_int,
    is_sha256,
    projection_value_matches,
)
from alphaapollo.domains.robotics.planning._manifests.stop_semantics import (
    driver_stop_semantics_match,
)

# Keep the public facade logger name so existing log-capture filters keep working.
logger = logging.getLogger("alphaapollo.domains.robotics.planning.manifests")

_EPISODE_STRING_FIELDS = (
    "episode_id",
    "profile_id",
    "profile_digest",
    "suite",
    "task_uid",
    "requested_scope",
    "run_manifest_digest",
    "driver_identity",
)
_EPISODE_INDEX_FIELDS = (
    "task_index",
    "rollout_index",
    "initial_state_index",
    "reset_seed",
)
_REQUIRED_RESULT_FIELDS = frozenset(
    {
        "validity",
        "outcome",
        "correct",
        "failure_stage",
        "terminal_reason",
        "policy_steps",
        "error",
    }
)


def _validate_episode_fields(episode: Mapping[str, Any]) -> EpisodeEvidenceRejection | None:
    for key in _EPISODE_STRING_FIELDS:
        if not is_non_empty_string(episode.get(key)):
            return EpisodeEvidenceRejection("invalid_field", f"$.episode.{key}")
    for key in _EPISODE_INDEX_FIELDS:
        if not is_non_negative_int(episode.get(key)):
            return EpisodeEvidenceRejection("invalid_field", f"$.episode.{key}")
    if episode.get("requested_scope") not in REQUESTED_SCOPES:
        return EpisodeEvidenceRejection("invalid_field", "$.episode.requested_scope")
    if episode.get("episode_timeout_s") is not None and not is_positive_int(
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
    if not is_sha256(episode.get("run_manifest_digest")):
        return EpisodeEvidenceRejection("invalid_field", "$.episode.run_manifest_digest")
    if type(episode.get("formal_scope")) is not bool or (
        episode.get("formal_scope") is True and episode.get("requested_scope") != "formal"
    ):
        return EpisodeEvidenceRejection("inconsistent_scope", "$.episode.formal_scope")
    return None


class _ValidatedResult(NamedTuple):
    validity: str
    outcome: str | None
    failure_stage: str | None
    terminal_reason: str
    error: str | None
    correct: bool | None
    invalid_reason: str | None


def _validate_result_fields(
    result: Mapping[str, Any],
) -> _ValidatedResult | EpisodeEvidenceRejection:
    if not _REQUIRED_RESULT_FIELDS.issubset(result):
        return EpisodeEvidenceRejection("missing_result_fields", "$.result")
    validity = result["validity"]
    outcome = result["outcome"]
    failure_stage = result["failure_stage"]
    terminal_reason = result["terminal_reason"]
    error = result["error"]
    if not isinstance(validity, str) or validity not in VALIDITIES:
        return EpisodeEvidenceRejection("invalid_field", "$.result.validity")
    if not is_non_empty_string(terminal_reason):
        return EpisodeEvidenceRejection("invalid_field", "$.result.terminal_reason")
    if failure_stage is not None and (
        not isinstance(failure_stage, str) or failure_stage not in FAILURE_STAGES
    ):
        return EpisodeEvidenceRejection("invalid_field", "$.result.failure_stage")
    if error is not None and not is_non_empty_string(error):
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
    if not projection_value_matches(result["correct"], correct):
        return EpisodeEvidenceRejection("projection_mismatch", "$.result.correct")
    return _ValidatedResult(
        validity=validity,
        outcome=outcome,
        failure_stage=failure_stage,
        terminal_reason=terminal_reason,
        error=error,
        correct=correct,
        invalid_reason=invalid_reason,
    )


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
    if not is_sha256(expected_fingerprint):
        raise ValueError("expected_fingerprint must be a lowercase SHA-256 digest")
    if evaluator_identity is not None and not is_non_empty_string(evaluator_identity):
        raise ValueError("evaluator_identity must be a non-empty string or None")
    stored_evaluator = evidence.get("evaluator_identity")
    if evidence.get("episode_evidence_schema_version") != ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION:
        return EpisodeEvidenceRejection("unsupported_schema", "$.episode_evidence_schema_version")
    if not is_non_empty_string(stored_evaluator):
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

    episode_rejection = _validate_episode_fields(episode)
    if episode_rejection is not None:
        return episode_rejection

    validated_result = _validate_result_fields(result)
    if isinstance(validated_result, EpisodeEvidenceRejection):
        return validated_result
    validity, outcome, failure_stage, terminal_reason, error, correct, invalid_reason = (
        validated_result
    )

    action_metrics = action_attempt_metrics(action_attempts)
    if action_metrics is None:
        return EpisodeEvidenceRejection("invalid_action_ledger", "$.action_attempts")
    policy_steps, action_calls, action_failures = action_metrics
    if not projection_value_matches(result["policy_steps"], policy_steps):
        return EpisodeEvidenceRejection("projection_mismatch", "$.result.policy_steps")

    driver_metrics = driver_attempt_metrics(driver_attempts, episode, action_attempts, reset)
    if driver_metrics is None:
        return EpisodeEvidenceRejection("invalid_driver_ledger", "$.driver_attempts")
    if not driver_observations_match(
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
    if not driver_stop_semantics_match(
        driver_attempts,
        result,
        episode=episode,
        actions=actions,
        wall_time_budget=wall_time_budget,
        drawing_verdict=boundaries.get("robopaint_deadline")
        if isinstance(boundaries, Mapping)
        else None,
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
