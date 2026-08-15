# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Project a completed Workflow result into the trajectory evidence envelope.

Format conversion, nothing else: a canonical ``WorkflowResult`` is rewritten as
the historical ``traj.jsonl`` event stream that the metrics reducer reads. Cells
therefore have exactly one source of persisted token and tool counts, whether a
run was just executed or is being re-read from disk.

Gold never reaches this file. It writes only what the model produced.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.common.trajectory.metrics import TrajectoryEvidenceError
from alphaapollo.common.trajectory.schemas import (
    TRAJECTORY_SCHEMA_VERSION,
    TrajectoryEventType,
)
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.workflow import WorkflowResult

__all__ = ["write_trajectory_projection"]


def write_trajectory_projection(
    outcome: WorkflowResult,
    path: Path,
    *,
    session_id: str,
) -> None:
    """Project canonical child turns into the established metrics evidence shape."""

    events: list[dict[str, Any]] = []
    for step in outcome.steps:
        role = "verifier" if isinstance(step.output, VerificationResult) else "solver"
        agent = step.output if isinstance(step.output, AgentResult) else step.output.agent_result
        if agent is None:
            continue
        branch_id = f"branch-{step.branch_index}"
        round_index = step.iteration - 1
        for turn in agent.turns:
            raw_usage = getattr(turn.generation_response, "usage", None)
            usage = raw_usage if isinstance(raw_usage, Mapping) else {}
            prompt_tokens, prompt_error = _token_count(usage, "prompt_tokens")
            completion_tokens, completion_error = _token_count(usage, "completion_tokens")
            usage_errors = [
                error for error in (prompt_error, completion_error) if error is not None
            ]
            if raw_usage is not None and not isinstance(raw_usage, Mapping):
                usage_errors.insert(0, "model_usage: provider usage is not a mapping")
            payload: dict[str, Any] = {
                "role": role,
                "round": round_index,
                "turn": turn.index,
                "capture_kind": "model_interaction",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "workflow_step_id": step.step_id,
                "task_id": agent.task_id,
            }
            if usage_errors:
                # Counts remain conservative integer lower bounds for the current
                # report schema, while the durable gap prevents them from being
                # mistaken for provider-reported zero usage.
                payload["event_errors"] = usage_errors
            events.append(
                _trajectory_event(
                    session_id=session_id,
                    branch_id=branch_id,
                    event_type=TrajectoryEventType.EVIDENCE_ADDED,
                    payload=payload,
                )
            )
            tool_event = _tool_event_payload(
                turn.environment_transition,
                role=role,
                round_index=round_index,
                turn_index=turn.index,
            )
            if tool_event is not None:
                event_type, payload = tool_event
                events.append(
                    _trajectory_event(
                        session_id=session_id,
                        branch_id=branch_id,
                        event_type=event_type,
                        payload=payload,
                    )
                )
    if not events:
        raise TrajectoryEvidenceError("canonical WorkflowResult contains no model turns")
    encoded = (
        "\n".join(
            json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False)
            for event in events
        )
        + "\n"
    )
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)


def _trajectory_event(
    *,
    session_id: str,
    branch_id: str,
    event_type: TrajectoryEventType,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "type": event_type.value,
        "event_id": str(uuid.uuid4()),
        "session_id": session_id,
        "branch_id": branch_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": dict(payload),
        "trajectory_schema_version": TRAJECTORY_SCHEMA_VERSION,
    }


def _token_count(usage: Mapping[str, Any], key: str) -> tuple[int, str | None]:
    if key not in usage:
        return 0, f"model_usage.{key}: provider did not report this count"
    value = usage[key]
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value, None
    return 0, f"model_usage.{key}: provider returned an invalid count"


def _tool_event_payload(
    transition: object,
    *,
    role: str,
    round_index: int,
    turn_index: int,
) -> tuple[TrajectoryEventType, dict[str, Any]] | None:
    metadata = getattr(transition, "metadata", {})
    if not isinstance(metadata, Mapping):
        return None
    request = metadata.get("tool_request")
    if not isinstance(request, Mapping):
        return None
    error = metadata.get("tool_error")
    response = metadata.get("tool_response")
    failed = isinstance(error, Mapping)
    if isinstance(response, Mapping):
        exit_code = response.get("exit_code")
        failed = failed or (
            isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0
        )
    payload: dict[str, Any] = {
        "role": role,
        "round": round_index,
        "turn": turn_index,
        "request": dict(request),
        "tool_id": request.get("tool_id"),
        "response": dict(response) if isinstance(response, Mapping) else None,
    }
    if isinstance(error, Mapping):
        payload.update(
            {
                "stage": error.get("stage"),
                "code": error.get("code"),
                "attempted": error.get("attempted"),
            }
        )
        if request.get("tool_id") is None and error.get("stage") == "parse":
            payload["canonicalization_status"] = "rejected_before_resolution"
    return (
        TrajectoryEventType.TOOL_FAILED if failed else TrajectoryEventType.TOOL_CALLED,
        payload,
    )
