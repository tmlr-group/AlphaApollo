# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Running, terminal, internal-failure, and post-program transition builders."""

from __future__ import annotations

import traceback
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from alphaapollo.domains.robotics.environment._environment.construction import (
    TERMINATION_ENVIRONMENT,
    TERMINATION_INTERNAL,
)
from alphaapollo.domains.robotics.environment._environment.dispatch import tool_result_validity
from alphaapollo.domains.robotics.environment._environment.feedback import (
    add_budget_context,
    build_observation_payload,
    format_turn,
    record_action_feedback,
)
from alphaapollo.domains.robotics.environment._recording import (
    capture_tool_error,
    capture_tool_request,
    capture_tool_response,
)
from alphaapollo.records.trajectory.recorder import EnvironmentEventKind
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.base import (
    EnvironmentLifecycleError,
    EnvironmentSession,
    EnvironmentState,
    EnvironmentTransition,
)


def stop_payload() -> dict[str, Any]:
    return {
        "environment_terminated": True,
        "environment_success": None,
        "next_action_required": False,
    }


def input_metadata(
    env: Any, session: EnvironmentSession, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Assemble metadata for ``init()`` and ``current_input()``."""

    metadata: dict[str, Any] = {
        "session": session.snapshot(),
        "task_id": env._task_id,
        "benchmark": env._benchmark,
        "max_turns": env._max_turns,
        "max_episode_steps": env._max_episode_steps,
    }
    if env._deadline_monotonic is not None:
        metadata["deadline_monotonic"] = env._deadline_monotonic
        metadata["public_lifecycle_receipt"] = {
            key: payload[key]
            for key in (
                "environment_terminated",
                "next_action_required",
                "episode_steps_used",
                "max_episode_steps",
                "remaining_steps",
                "remaining_calls",
            )
        }
    if env._physical_form_routing_evidence is not None:
        metadata["physical_form_routing"] = deepcopy(env._physical_form_routing_evidence)
    return metadata


def build_metadata(
    env: Any,
    payload: dict[str, Any],
    *,
    request: ToolRequest | None,
    outcome: ToolResponse | ToolError | None,
) -> dict[str, Any]:
    session = env._session
    metadata: dict[str, Any] = {
        "observation": payload,
        "session": session.snapshot() if session is not None else {},
        "turns_used": env._turns_used,
        "episode_steps_used": env._steps_used,
    }
    if request is not None:
        metadata["tool_request"] = capture_tool_request(request)
    if isinstance(outcome, ToolResponse):
        metadata["tool_response"] = capture_tool_response(outcome)
    elif isinstance(outcome, ToolError):
        metadata["tool_error"] = capture_tool_error(outcome)
    return metadata


def build_running_transition(
    env: Any,
    payload: dict[str, Any],
    *,
    request: ToolRequest | None,
    outcome: ToolResponse | ToolError | None,
) -> EnvironmentTransition:
    """Build a nonterminal result without advancing or changing session state."""

    response_format_valid, env_action_valid = tool_result_validity(outcome)
    return EnvironmentTransition(
        observation=format_turn(env, payload),
        reward=0.0,
        done=False,
        response_format_valid=response_format_valid,
        env_action_valid=env_action_valid,
        metadata=build_metadata(env, payload, request=request, outcome=outcome),
    )


def end_episode(
    env: Any,
    reason: str,
    *,
    success: bool | None,
    payload: dict[str, Any],
    request: ToolRequest | None,
    outcome: ToolResponse | ToolError | None,
) -> EnvironmentTransition:
    payload = dict(payload)
    add_budget_context(env, payload)
    # The model sees that control has ended, while the task verdict stays
    # in the private transition/recorder. Budget and native stops use the
    # same public shape; neither publishes an evaluation label.
    payload.update(stop_payload())
    session = env._session
    if session is not None and session.state is EnvironmentState.ACTIVE:
        session.terminate(reason)
    observation = format_turn(env, payload)
    env._recorder.record_episode_end(
        session, reason=reason, success=success, observation_text=observation
    )
    metadata = build_metadata(env, payload, request=request, outcome=outcome)
    metadata["termination_reason"] = reason
    response_format_valid, env_action_valid = tool_result_validity(outcome)
    return EnvironmentTransition(
        observation=observation,
        reward=1.0 if success is True else 0.0,
        done=True,
        success=success,
        response_format_valid=response_format_valid,
        env_action_valid=env_action_valid,
        termination_reason=reason,
        metadata=metadata,
    )


def fail_episode(
    env: Any,
    exc: Exception,
    *,
    request: ToolRequest | None,
    outcome: ToolResponse | ToolError | None,
) -> EnvironmentTransition:
    if env._closed:
        raise EnvironmentLifecycleError("environment is closed")
    if env._session is None:
        raise EnvironmentLifecycleError("operation requires an initialized environment")
    session = env._session
    if session.state is EnvironmentState.ACTIVE:
        session.fail(TERMINATION_INTERNAL)
    payload = stop_payload()
    add_budget_context(env, payload)
    private_error = {
        "stage": "internal",
        "code": "environment_internal_error",
        "message": str(exc),
        "traceback": "".join(traceback.TracebackException.from_exception(exc).format()),
    }
    payload["error"] = {
        "stage": "internal",
        "code": "environment_internal_error",
        "message": "robotics environment failed; this episode has stopped",
    }
    env._recorder.emit(
        EnvironmentEventKind.FAILED,
        session,
        {
            "error_type": type(exc).__name__,
            "error_code": "environment_internal_error",
            "error": private_error,
        },
    )
    record_action_feedback(env, payload, None, uncertain=True)
    metadata = build_metadata(env, payload, request=request, outcome=outcome)
    metadata["internal_error"] = private_error
    metadata["termination_reason"] = TERMINATION_INTERNAL
    response_format_valid, env_action_valid = tool_result_validity(outcome)
    return EnvironmentTransition(
        observation=format_turn(env, payload),
        reward=0.0,
        done=True,
        success=False,
        response_format_valid=response_format_valid,
        env_action_valid=env_action_valid,
        termination_reason=TERMINATION_INTERNAL,
        metadata=metadata,
    )


def end_after_program(
    env: Any,
    terminal: EnvironmentTransition,
    *,
    request: ToolRequest,
    outcome: ToolResponse | ToolError | None,
) -> EnvironmentTransition:
    """End the call whose program already ended the Episode; that step recorded it.

    The result is the call's own (the program's output) with the same
    termination fields as a direct call that ends the Episode, without images.
    """

    payload = build_observation_payload(
        env,
        outcome,
        request=request,
        environment_terminated=True,
        environment_success=None,
        next_action_required=False,
    )
    add_budget_context(env, payload)
    env._toolset_outcome = outcome
    env._feedback = None
    metadata = build_metadata(env, payload, request=request, outcome=outcome)
    metadata["termination_reason"] = terminal.termination_reason
    if "internal_error" in terminal.metadata:
        metadata["internal_error"] = deepcopy(terminal.metadata["internal_error"])
    response_format_valid, env_action_valid = tool_result_validity(outcome)
    return EnvironmentTransition(
        observation=format_turn(env, payload),
        reward=terminal.reward,
        done=True,
        success=terminal.success,
        response_format_valid=response_format_valid,
        env_action_valid=env_action_valid,
        termination_reason=terminal.termination_reason,
        metadata=metadata,
    )


def build_inactive_session_terminal(session: EnvironmentSession) -> EnvironmentTransition:
    """Synthesize a terminal transition when a dispatched call deactivated the session."""

    reason = session.termination_reason or TERMINATION_ENVIRONMENT
    extra = (
        {
            "internal_error": {
                "stage": "internal",
                "code": "environment_internal_error",
                "message": "robotics environment failed during tool execution",
            }
        }
        if reason == TERMINATION_INTERNAL
        else {}
    )
    return EnvironmentTransition(
        observation="",
        reward=0.0,
        done=True,
        success=False,
        termination_reason=reason,
        metadata=extra,
    )
