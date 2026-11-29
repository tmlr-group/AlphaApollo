# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Action/driver ledger verification and observation replay consistency checks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alphacore.environments.robotics.schemas import (
    RobotObservation,
    to_public_robot_observation,
)

from alphaapollo.domains.robotics.planning._manifests.payload import public_observation_payload
from alphaapollo.domains.robotics.planning._manifests.schema import (
    DRIVER_STOP_REASONS,
    ZERO_SETTLING_BENCHMARKS,
    has_valid_settling_steps,
    is_non_empty_string,
    is_non_negative_int,
    is_positive_int,
    projection_value_matches,
)


def action_attempt_metrics(attempts: list[object]) -> tuple[int, int, int] | None:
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
            or (error is not None and not is_non_empty_string(error))
        ):
            return None
        policy_steps += phase == "policy" and consumed
        failures += error is not None
    return policy_steps, len(attempts), failures


def driver_attempt_metrics(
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
        or not is_positive_int(policy_horizon)
        or not has_valid_settling_steps(episode)
    ):
        return None
    instruction = task.get("instruction")
    if task.get("benchmark") in ZERO_SETTLING_BENCHMARKS and isinstance(reset, Mapping):
        observation = reset.get("observation")
        state = observation.get("state") if isinstance(observation, Mapping) else None
        instruction = state.get("instruction") if isinstance(state, Mapping) else None
        if not is_non_empty_string(instruction):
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
                not projection_value_matches(request.get(key), expected)
                for key, expected in expected_request.items()
            )
            or not projection_value_matches(request.get("call_index"), call_index)
            or not projection_value_matches(
                request.get("remaining_policy_steps"),
                policy_horizon - policy_steps_before,
            )
            or not is_non_negative_int(executed_actions)
            or executed_actions > policy_horizon - policy_steps_before
            or (error is not None and not is_non_empty_string(error))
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
                and (not isinstance(stop_reason, str) or stop_reason not in DRIVER_STOP_REASONS)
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
                or not is_non_negative_int(action_attempt_start)
                or not is_non_negative_int(action_attempt_end)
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
        elif executed_actions > len(decision_actions) or not projection_value_matches(
            attempt.get("discarded_actions"), len(decision_actions) - executed_actions
        ):
            return None
        for key, value in usage.items():
            if not is_non_empty_string(key) or not is_non_negative_int(value):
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
            or not projection_value_matches(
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
            or not is_non_empty_string(attempt.get("error"))
        ):
            return False
    return consumed == executed_actions


def driver_observations_match(
    attempts: list[object],
    *,
    episode: Mapping[str, Any],
    reset: object,
    actions: list[object],
) -> bool:
    if not attempts:
        return True
    settling_steps = episode.get("settling_steps")
    if not has_valid_settling_steps(episode) or not isinstance(reset, Mapping):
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
        if not isinstance(request, Mapping) or not is_non_negative_int(executed_actions):
            return False
        projected = _project_public_observation(private_observation)
        if projected is None or not projection_value_matches(request.get("observation"), projected):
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
        or not projection_value_matches(action.get("phase_index"), phase_index)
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
    return public_observation_payload(public)
