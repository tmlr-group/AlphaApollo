# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Wall-time budget accounting and driver/interactive stop-semantics validation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from alphaapollo.domains.robotics.planning._manifests.schema import (
    DRIVER_STOP_REASONS,
    PRE_FINALIZATION_FAILURE_STAGES,
    is_non_empty_string,
    projection_value_matches,
)

# Pausing and re-arming the episode alarm around each model call is exact only
# to scheduling jitter, so charged and excluded time reconcile within this slack.
_WALL_TIME_TOLERANCE_S = 0.1
_MODEL_CALL_BUDGET_KEYS = ("excluded_model_call_s", "charged_s", "model_calls")
_TERMINAL_REASON_TO_STOP_REASON = {
    f"driver_stop:{reason}": reason for reason in DRIVER_STOP_REASONS
}


def _is_interactive_decision(decision: object) -> bool:
    evidence = decision.get("evidence") if isinstance(decision, Mapping) else None
    return isinstance(evidence, Mapping) and evidence.get("execution_mode") == "interactive"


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


def driver_stop_semantics_match(
    attempts: list[object],
    result: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    actions: list[object],
    wall_time_budget: object = None,
    drawing_verdict: object = None,
) -> bool:
    if drawing_verdict is not None:
        # The idle deadline has no action transition. Check the independent verdict,
        # then validate the driver stop or watchdog evidence that preceded collection.
        if not isinstance(drawing_verdict, Mapping):
            return False
        success = drawing_verdict.get("success")
        stop = drawing_verdict.get("controller_stop")
        stage = drawing_verdict.get("controller_stage")
        task = episode.get("task")
        if (
            not isinstance(task, Mapping)
            or task.get("benchmark") != "robopaint"
            or type(success) is not bool
            or result.get("validity") != "VALID"
            or result.get("outcome") != ("SUCCESS" if success else "FAILURE")
            or result.get("terminal_reason") != ("task_success" if success else "graded_failure")
            or result.get("failure_stage") is not None
            or not isinstance(drawing_verdict.get("metrics"), Mapping)
            or stop
            not in (
                "driver_stop:completed",
                "driver_stop:method_budget_exhausted",
                "episode_wall_time_exhausted",
            )
            or not isinstance(stage, str)
            or any(
                isinstance(action, Mapping)
                and isinstance(transition := action.get("transition"), Mapping)
                and (transition.get("terminated") is True or transition.get("truncated") is True)
                for action in actions
            )
        ):
            return False
        result = {
            **result,
            "terminal_reason": stop,
            "failure_stage": stage,
            "outcome": "FAILURE",
            "correct": False,
        }
    terminal_reason = result.get("terminal_reason")
    stop_attempts: list[tuple[int, Mapping[str, Any], str]] = []
    interactive_attempts: list[tuple[int, Mapping[str, Any]]] = []
    for attempt_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            return False
        decision = attempt.get("decision")
        if not isinstance(decision, Mapping):
            continue
        if _is_interactive_decision(decision):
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
            and result.get("failure_stage") in PRE_FINALIZATION_FAILURE_STAGES
            and result.get("error") is None
        )

    if result.get("failure_stage") == "finalization":
        # A resource owner can invalidate an otherwise completed controller
        # result after flushing native evidence. That is not a Driver failure.
        return (
            result.get("validity") != "VALID"
            and is_non_empty_string(result.get("error"))
            and not str(terminal_reason).startswith("driver_stop:")
        )

    expected_stop_reason = _TERMINAL_REASON_TO_STOP_REASON.get(terminal_reason)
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
                        is_non_empty_string(interactive_attempts[0][1].get("error"))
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
    interactive = _is_interactive_decision(final_attempt.get("decision"))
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
        is_non_empty_string(final_attempt.get("error"))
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
        return projection_value_matches(result.get("policy_steps"), episode.get("policy_horizon"))
    benchmark = episode.get("task", {}).get("benchmark")
    # Keep historical VLABench evidence readable. The current protocol scores
    # native last() as success and no longer produces this legacy failure reason.
    if outcome == "FAILURE" and benchmark in {"robodojo", "robopaint", "vlabench"}:
        transition = actions[-1].get("transition") if actions else None
        return (
            isinstance(transition, Mapping)
            and (
                # A native result, or a handed-in sheet the simulator scored as failed.
                benchmark in {"robodojo", "robopaint"}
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
