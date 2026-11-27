# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Request authorization, local tool handlers, and bridge dispatch."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

from alphacore.execution.tools.schemas import ToolCallRecord

from alphaapollo.domains.robotics.environment._environment.evidence import publish_execution_turn
from alphaapollo.domains.robotics.environment._environment.setup import DEADLINE_MARGIN_S
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.base import EnvironmentSession
from alphaapollo.tool_execution.environments.default.bridge import ToolBridgeResult


def tool_result_validity(result: ToolResponse | ToolError | None) -> tuple[bool, bool]:
    """Return ``(response format valid, tool action allowed)``, not task success."""

    if not isinstance(result, ToolError):
        return True, True
    if result.stage == "parse":
        return False, False
    if result.stage in {"catalog", "policy"}:
        return True, False
    return True, True


def bridge_action(request: ToolRequest) -> dict[str, Any]:
    """Return the one structured call shape shared bridges can normalize."""

    return {
        "tool_calls": [
            {
                "id": request.call_id,
                "type": "function",
                "function": {
                    "name": request.tool_id,
                    "arguments": json.dumps(request.arguments, sort_keys=True),
                },
            }
        ]
    }


def validate_tool_request(
    env: Any,
    request: ToolRequest,
    allowed_tool_ids: frozenset[str] | None,
) -> ToolError | None:
    """Apply role grants and the declared schema before any handler runs."""

    # Local finish/history handlers share the executable bridge's grants.
    if allowed_tool_ids is not None and request.tool_id not in allowed_tool_ids:
        return ToolError(
            stage="policy",
            code="tool_not_allowed",
            message=f"tool {request.tool_id!r} is not granted to this agent",
            tool_id=request.tool_id,
            call_id=request.call_id,
        )
    if (
        allowed_tool_ids is not None
        and request.tool_id == "move_to"
        and "target_ref" in request.arguments
        and "back_project" not in allowed_tool_ids
    ):
        return ToolError(
            stage="policy",
            code="tool_not_allowed",
            message=f"{request.tool_id} with target_ref requires the back_project grant",
            tool_id=request.tool_id,
            call_id=request.call_id,
        )
    catalog = env._finish_catalog if request.tool_id == env._finish_tool_id else env._catalog
    resolved = catalog.resolve(request)
    if isinstance(resolved, ToolError):
        return resolved
    if env._action_feedback is not None and "expect" in request.arguments:
        from alphaapollo.domains.robotics.environment.action_feedback import validate_expectation

        try:
            validate_expectation(request.arguments["expect"])
        except ValueError:
            return ToolError(
                stage="policy",
                code="invalid_arguments",
                message="expect requires declared measurable fields and explicit tolerances",
                tool_id=request.tool_id,
                call_id=request.call_id,
            )
    return None


def record_local_tool_result(
    recorder: Any,
    session: EnvironmentSession,
    request: ToolRequest,
    outcome: ToolResponse,
) -> None:
    """Record a locally handled tool response using the shared bridge-result shape."""

    recorder.record_tool_result(
        session,
        ToolBridgeResult(
            request=request,
            response=outcome,
            record=ToolCallRecord(
                tool_id=request.tool_id,
                args=request.arguments,
                stdout=outcome.stdout,
                exit_code=outcome.exit_code,
            ),
        ),
    )


def execute_local_feedback_or_skill(
    env: Any,
    session: EnvironmentSession,
    request: ToolRequest,
    evidence: dict[str, Any],
) -> ToolResponse:
    """Handle environment-owned ``read_feedback`` and ``read_robotics_skill`` calls."""

    if request.tool_id == "read_feedback":
        from alphaapollo.domains.robotics.tools._shared import runtime_failure

        evidence["disposition"] = "local_handler"
        publish_execution_turn(env, evidence)
        try:
            outcome = env._feedback_artifacts.read(request)
        except Exception as exc:
            outcome = runtime_failure(request, exc)
    else:
        from alphaapollo.domains.robotics.prompt_layers import VERSION, skills

        document = skills(spec.tool_id for spec in env.tool_specs())[request.arguments["name"]]
        outcome = ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(
                {
                    "name": request.arguments["name"],
                    "document": document["document"],
                    "version": VERSION,
                    "simulator_steps_executed": 0,
                }
            ),
        )
        evidence["disposition"] = "local_handler"
        evidence["local_handler"] = {
            "entered": True,
            "outcome": "success",
            "handler_id": "server_owned_skill",
        }
        publish_execution_turn(env, evidence)
    record_local_tool_result(env._recorder, session, request, outcome)
    return outcome


def execute_observation_tool(
    env: Any,
    session: EnvironmentSession,
    request: ToolRequest,
    evidence: dict[str, Any],
) -> tuple[ToolResponse, tuple[Mapping[str, Any], ...]]:
    """Handle environment-owned ``inspect_image`` and ``review_history`` calls."""

    evidence["disposition"] = "local_handler"
    evidence["local_handler"] = {
        "handler_id": f"{evidence['request_id']}/handler/1",
        "entered": True,
        "outcome": "unknown",
    }
    publish_execution_turn(env, evidence)
    outcome, image_blocks = env._observation_tools.execute(request)
    evidence["local_handler"]["outcome"] = "success" if outcome.exit_code == 0 else "failure"
    publish_execution_turn(env, evidence)
    record_local_tool_result(env._recorder, session, request, outcome)
    return outcome, image_blocks


def execute_bridge_tool(
    env: Any,
    request: ToolRequest,
    session: EnvironmentSession,
) -> ToolResponse | ToolError:
    """Dispatch a validated call and record its result without deciding the Episode."""

    dispatched_request = request
    if env._action_feedback is not None:
        from alphaapollo.domains.robotics.environment.action_feedback import without_expect

        dispatched_request = without_expect(request)
    timeout_s = env._tool_timeout_s
    # A workspace tool that sets its own limit (a container ``bash`` command,
    # which may drive the robot for longer than one action) gets that limit
    # instead of the per-action tool timeout.
    own_limit = getattr(env._readonly_workspace, "call_timeout_s", None)
    own_timeout_s = own_limit(request.tool_id) if callable(own_limit) else None
    if own_timeout_s is not None:
        timeout_s = own_timeout_s
    if env._deadline_monotonic is not None:
        remaining = max(1.0, env._deadline_monotonic - time.monotonic() - DEADLINE_MARGIN_S)
        timeout_s = remaining if timeout_s is None else min(timeout_s, remaining)
    result = env._tool_bridge.dispatch(
        bridge_action(dispatched_request),
        session.execution_context(timeout_s=timeout_s, max_steps=env._remaining_steps()),
    )
    if not isinstance(result, ToolBridgeResult):
        raise TypeError(f"tool bridge returned {type(result).__name__}, expected ToolBridgeResult")
    env._recorder.record_tool_result(session, result)
    if result.refused:
        return ToolError(
            stage="policy",
            code=result.refusal_code or "tool_refused",
            message=result.refusal_message or "tool refused",
            call_id=result.request.call_id if result.request else None,
            tool_id=result.request.tool_id if result.request else None,
        )
    outcome = result.error if result.error is not None else result.response
    if outcome is None:
        # None means an accepted advisory finish only, never a dispatched
        # call for which the bridge supplied no evidence of an outcome.
        raise RuntimeError(
            f"tool bridge returned no outcome for {request.tool_id!r} call {request.call_id!r}"
        )
    return outcome
