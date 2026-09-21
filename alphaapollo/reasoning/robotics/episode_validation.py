"""Untrusted Episode format and ledger validation, with structured rejection.

Live results use manifests.project_episode_result without passing through this
storage boundary. Invalid traces may still be persisted for diagnosis.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.common.execution.robotics.schemas import (
    RobotObservation,
    to_public_robot_observation,
)

from .manifests import (
    _FAILURE_STAGES,
    _VALIDITIES,
    ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
    EpisodeProjection,
    _is_non_empty_string,
    _is_non_negative_int,
    _is_positive_int,
    _is_sha256,
    _projection_value_matches,
    _public_observation_payload,
    robot_episode_fingerprint,
)
from .result_semantics import episode_correct, episode_invalid_reason

__all__ = ["EpisodeEvidenceRejection", "parse_episode_evidence", "validate_episode_evidence"]


def parse_episode_evidence(
    content: str | bytes, *, expected_fingerprint: str, evaluator_identity: str | None = None
) -> EpisodeProjection | EpisodeEvidenceRejection:
    """Parse a stored document without hiding syntax or semantic rejections."""
    try:
        payload = json.loads(content)
    except (ValueError, UnicodeError):
        return EpisodeEvidenceRejection("invalid_json", "$")
    return validate_episode_evidence(
        payload, expected_fingerprint=expected_fingerprint, evaluator_identity=evaluator_identity
    )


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
    """Validate once, preserving the first rejection for resume diagnostics."""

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
    else:
        if outcome is not None or result["correct"] is not None:
            return EpisodeEvidenceRejection("inconsistent_outcome", "$.result")
    correct = episode_correct(validity, outcome)
    invalid_reason = episode_invalid_reason(validity, error, terminal_reason)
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
    if not _driver_stop_semantics_match(
        driver_attempts,
        result,
        episode=episode,
        actions=actions,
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
    if isinstance(task, Mapping) and task.get("benchmark") == "robocasa":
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
    if task.get("benchmark") == "robocasa" and isinstance(reset, Mapping):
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


def _driver_stop_semantics_match(
    attempts: list[object],
    result: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    actions: list[object],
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
    return False
