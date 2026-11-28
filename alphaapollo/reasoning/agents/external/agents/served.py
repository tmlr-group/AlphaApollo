# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Serve the Runtime-owned Environment to an agent that Apollo does not launch.

An outside evaluator (for example AlphaDiana) owns the agent loop and its model.
Apollo still owns the Environment, its episode clock and its native evidence.
This session only publishes the Environment endpoint into a directory the
evaluator chose, then waits until the evaluator reports that its agent stopped.
The evaluator reaches the endpoint through ``bridge.served_relay``.
"""

from __future__ import annotations

import json
import math
import os
import stat
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphacore.execution.tools.mcp_content import mcp_content_blocks
from alphacore.generation.base import ToolCall

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
)
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
)

__all__ = [
    "DONE_FILE",
    "ENDPOINT_FILE",
    "EVENTS_FILE",
    "SERVED_AGENT_DIR_ENV",
    "SERVED_SCHEMA",
    "ServedExternalSession",
    "served_directory",
]

SERVED_AGENT_DIR_ENV = "ALPHAAPOLLO_SERVED_AGENT_DIR"
SERVED_SCHEMA = "alphaapollo.served-agent.v1"
ENDPOINT_FILE = "endpoint.json"
EVENTS_FILE = "events.jsonl"
DONE_FILE = "done.json"
_DONE_REASONS = frozenset({"final", "truncated", "external_error", "timeout"})


def served_directory(value: str | os.PathLike[str] | None = None) -> Path:
    """Return the evaluator-owned rendezvous directory, failing closed."""

    raw = os.environ.get(SERVED_AGENT_DIR_ENV) if value is None else value
    if not raw:
        raise RuntimeError(f"{SERVED_AGENT_DIR_ENV} must name the evaluator's directory")
    path = Path(raw)
    if not path.is_absolute():
        raise RuntimeError("served agent directory must be absolute")
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise RuntimeError("served agent directory must be an owned mode-0700 directory")
    return path


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".served-endpoint-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ServedExternalSession:
    """Publish one Environment endpoint and wait for the outside agent to stop."""

    CONFIG_DEFAULTS = {"timeout_s": 6000.0}

    def __init__(
        self,
        *,
        model: str,
        timeout_s: float = 6000.0,
        poll_s: float = 0.2,
        drain_s: float = 60.0,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("served sessions require the outside agent's model label")
        for name, value in (("timeout_s", timeout_s), ("poll_s", poll_s), ("drain_s", drain_s)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.model = model
        self._timeout_s = float(timeout_s)
        self._poll_s = float(poll_s)
        self._drain_s = float(drain_s)
        self._initial_images = 0
        self._deadline_monotonic: float | None = None
        self._closed = False

    def prepare_initial_observation(
        self,
        observation: Any,
        *,
        prompt: str,
        workspace: Path,
        environment_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Keep the Environment-authored text; the agent reads images through tools."""

        del workspace
        blocks = (
            [{"type": "text", "text": observation}]
            if isinstance(observation, str)
            else list(mcp_content_blocks(observation))
        )
        self._initial_images = sum(block.get("type") == "image" for block in blocks)
        deadline = (environment_metadata or {}).get("deadline_monotonic")
        if type(deadline) in (int, float) and math.isfinite(deadline):
            self._deadline_monotonic = float(deadline)
        text = "\n\n".join(
            block["text"] for block in blocks if block.get("type") == "text" and block["text"]
        )
        return text or prompt

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        if self._closed:
            raise RuntimeError("ServedExternalSession is closed")
        directory = served_directory()
        endpoint, events, done = (
            directory / ENDPOINT_FILE,
            directory / EVENTS_FILE,
            directory / DONE_FILE,
        )
        if endpoint.exists() or events.exists() or done.exists():
            raise RuntimeError("served agent directory already holds an episode")
        own_deadline = time.monotonic() + self._timeout_s
        # The Environment's episode clock started before its initialization;
        # publish that deadline instead of starting a second clock here.
        deadline = (
            own_deadline
            if self._deadline_monotonic is None
            else min(own_deadline, self._deadline_monotonic)
        )
        _write_json(
            endpoint,
            {
                "schema": SERVED_SCHEMA,
                "task_id": task.task_id,
                "environment_socket": str(workspace.resolve() / ENVIRONMENT_SOCKET_NAME),
                "events_path": str(events),
                "tools": list(task.tools),
                "prompt": task.prompt,
                "initial_images": self._initial_images,
                "deadline_unix": time.time() + (deadline - time.monotonic()),
            },
        )
        cancelled_at: float | None = None
        while True:
            has_done = done.exists()
            now = time.monotonic()
            if cancelled_at is None:
                if now >= deadline:
                    return self._outcome(events, None, "timeout")
                if has_done:
                    break
                if cancel is not None and cancel.is_set():
                    cancelled_at = now
            else:
                if has_done:
                    break
                # The relay appends a call only after its step returns, so after the
                # Environment ends, wait briefly for the agent's own stop report:
                # it proves every stepping call has been recorded.
                if now - cancelled_at >= self._drain_s:
                    return self._outcome(events, None, "cancelled")
            wait_until = deadline if cancelled_at is None else cancelled_at + self._drain_s
            time.sleep(min(self._poll_s, wait_until - now))
        report = json.loads(done.read_text(encoding="utf-8"))
        if not isinstance(report, Mapping) or report.get("schema") != SERVED_SCHEMA:
            raise ValueError("served agent report has an unsupported schema")
        reason = report.get("termination_reason")
        if reason not in _DONE_REASONS:
            raise ValueError(
                f"served agent termination_reason must be one of {sorted(_DONE_REASONS)}"
            )
        return self._outcome(events, report, reason)

    @staticmethod
    def _outcome(
        events_path: Path, report: Mapping[str, Any] | None, reason: str
    ) -> ExternalRunOutcome:
        events: list[ExternalEvent] = []
        if events_path.exists():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                step = json.loads(line)
                call = ToolCall(
                    id=str(step["id"]),
                    name=str(step["name"]),
                    arguments=json.dumps(step["arguments"]),
                )
                events.append(ExternalEvent(kind="tool_call", tool_call=call))
                events.append(
                    ExternalEvent(
                        kind="tool_result",
                        content=json.dumps(step["payload"]),
                        call_id=call.id,
                        tool_id=call.name,
                    )
                )
        final_text = ""
        usage: Mapping[str, Any] = {}
        agent: Mapping[str, Any] = {}
        if report is not None:
            final_text = report.get("final_text", "")
            if not isinstance(final_text, str):
                raise TypeError("served agent final_text must be a string")
            usage = report.get("usage") or {}
            agent = report.get("agent") or {}
            if not isinstance(usage, Mapping) or not isinstance(agent, Mapping):
                raise TypeError("served agent usage and agent must be objects")
        if final_text:
            events.append(ExternalEvent(kind="message", content=final_text))
        return ExternalRunOutcome(
            final_text=final_text,
            events=tuple(events),
            termination_reason=reason,
            usage=usage,
            provider_metadata={"served": True, "agent": dict(agent)},
        )

    def close(self) -> None:
        self._closed = True
