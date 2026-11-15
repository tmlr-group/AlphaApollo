# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Robotics audit events and raw tool captures, separate from planner feedback.

The environment owns the session and decides when an event occurs. This adapter
owns the event payloads and isolates sink failures on that session; it never
advances or terminates an episode. Raw tool captures also populate transition
metadata, so they remain available without a configured event sink.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from alphaapollo.domains.robotics.runtime import PublicRobotObservation
from alphaapollo.records.trajectory.recorder import (
    EnvironmentCapture,
    EnvironmentCaptureKind,
    EnvironmentEventKind,
    EnvironmentEventSink,
)
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.base import EnvironmentSession
from alphaapollo.tool_execution.environments.default.bridge import ToolBridgeResult

logger = logging.getLogger(__name__)


class RobotEventRecorder:
    """Translate robotics interactions to the shared trajectory sink contract."""

    def __init__(self, sink: EnvironmentEventSink) -> None:
        self._sink = sink

    def record_initialization(
        self,
        session: EnvironmentSession,
        *,
        task_id: str,
        benchmark: str,
        observation_text: str,
        observation: PublicRobotObservation,
    ) -> None:
        self.emit(
            EnvironmentEventKind.INITIALIZED,
            session,
            {"task_id": task_id, "benchmark": benchmark},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.MODEL_INPUT,
                content={"role": "environment", "content": observation_text},
                artifact_refs=tuple(view.artifact_ref for view in observation.rgb_views),
            ),
        )

    def record_action(self, session: EnvironmentSession, action: Any) -> None:
        self.emit(
            EnvironmentEventKind.ACTION_RECEIVED,
            session,
            {"action_type": type(action).__name__},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.MODEL_OUTPUT,
                content=capture_model_action(action),
            ),
        )

    def record_finish_claim(self, session: EnvironmentSession, request: ToolRequest) -> None:
        self.emit(
            EnvironmentEventKind.TOOL_REQUESTED,
            session,
            {"call_id": request.call_id, "tool_id": request.tool_id, "advisory": True},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.TOOL_REQUEST,
                content=capture_tool_request(request),
            ),
        )

    def record_episode_end(
        self,
        session: EnvironmentSession | None,
        *,
        reason: str,
        success: bool | None,
        observation_text: str,
    ) -> None:
        self.emit(
            EnvironmentEventKind.TERMINATED,
            session,
            {"reason": reason, "success": success},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.FINAL_OUTPUT,
                content={"role": "assistant", "content": observation_text},
            ),
        )

    def record_tool_rejection(self, session: EnvironmentSession | None, error: ToolError) -> None:
        self.emit(
            EnvironmentEventKind.PREFLIGHT_FAILED,
            session,
            {
                "call_id": error.call_id,
                "tool_id": error.tool_id,
                "stage": error.stage,
                "code": error.code,
                "attempted": False,
            },
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.TOOL_ERROR,
                content=capture_tool_error(error),
            ),
        )

    def record_tool_result(self, session: EnvironmentSession, result: ToolBridgeResult) -> None:
        if result.refused:
            self.emit(
                EnvironmentEventKind.TOOL_REFUSED,
                session,
                {"code": result.refusal_code, "attempted": False},
            )
            return
        if result.request is not None:
            self.emit(
                EnvironmentEventKind.TOOL_REQUESTED,
                session,
                {
                    "call_id": result.request.call_id,
                    "tool_id": result.request.tool_id,
                    "source": result.request.source,
                },
                capture=EnvironmentCapture(
                    kind=EnvironmentCaptureKind.TOOL_REQUEST,
                    content=capture_tool_request(result.request),
                ),
            )
        if isinstance(result.error, ToolError):
            self.record_tool_rejection(session, result.error)
            return
        if result.response is None:
            return
        self.emit(
            EnvironmentEventKind.EXECUTION_ATTEMPTED,
            session,
            {
                "call_id": result.response.call_id,
                "tool_id": result.response.tool_id,
                "attempted": True,
            },
        )
        self.emit(
            EnvironmentEventKind.EXECUTION_COMPLETED,
            session,
            {
                "call_id": result.response.call_id,
                "tool_id": result.response.tool_id,
                "ok": result.response.exit_code == 0,
                "attempted": True,
                "exit_code": result.response.exit_code,
                **(
                    {"sandbox": result.record.sandbox}
                    if result.record is not None
                    and result.record.sandbox
                    and result.record.sandbox.get("kind")
                    in {"rootless_podman_readonly", "rootless_podman_bounded_write"}
                    else {}
                ),
            },
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.TOOL_RESPONSE,
                content=capture_tool_response(result.response),
                artifact_refs=result.response.artifacts,
            ),
        )

    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession | None,
        payload: dict[str, Any],
        *,
        capture: EnvironmentCapture | None = None,
    ) -> None:
        if session is None:
            return
        try:
            self._sink.emit(kind, session, payload, capture)
        except Exception as exc:  # noqa: BLE001 - trajectory recording is best-effort
            message = f"{kind.value}: {type(exc).__name__}: event recording failed"
            session.event_errors.append(message)
            logger.exception(
                "failed to record %s for robot environment session %s",
                kind.value,
                session.session_id,
            )


def capture_model_action(action: Any) -> Any:
    if isinstance(action, (str, Mapping)):
        return action
    dump = getattr(action, "model_dump", None)
    if callable(dump):
        try:
            value = dump()
        except Exception:  # noqa: BLE001 - a capture should never fail the episode
            return ""
        return value if isinstance(value, (str, Mapping)) else ""
    return str(action)


def capture_tool_request(request: ToolRequest) -> dict[str, Any]:
    return {
        "call_id": request.call_id,
        "tool_id": request.tool_id,
        "arguments": request.arguments,
        "source": request.source,
    }


def capture_tool_response(response: ToolResponse) -> dict[str, Any]:
    return {
        "call_id": response.call_id,
        "tool_id": response.tool_id,
        "stdout": response.stdout,
        "stderr": response.stderr,
        "exit_code": response.exit_code,
        "artifacts": [ref.model_dump(mode="json") for ref in response.artifacts],
    }


def capture_tool_error(error: ToolError) -> dict[str, Any]:
    return {
        "call_id": error.call_id,
        "tool_id": error.tool_id,
        "stage": error.stage,
        "code": error.code,
        "message": error.message,
    }
