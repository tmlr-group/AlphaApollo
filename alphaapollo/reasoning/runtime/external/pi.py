# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""pi (earendil-works/pi) as an external agent session.

Driven through ``pi -p --mode json`` with the prompt on stdin: one shot in, one
JSONL event stream out.  pi also offers ``--mode rpc`` for bidirectional
control, which is what a steering or multi-turn driver would need; a single
``AgentTask`` does not, so this adapter stays on the simpler unidirectional
mode.

pi is the one agent whose built-in tool ids (``read``, ``bash``, ``edit``,
``write``, ``grep``, ``find``, ``ls``) are exactly this repository's
``PUBLIC_TOOL_IDS`` -- they were vendored from it (see ``PI_SOURCE``).  With
``--no-builtin-tools`` plus registered replacements, a bridged run can therefore
present a model-facing tool surface identical to the AlphaApollo-native path,
which Codex cannot do.

pi exits zero even when a provider rejects the request, emitting an assistant
message with empty content.  That silence is reported as ``external_error``
rather than an empty successful answer.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.generation.base import ToolCall
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
    encode_arguments,
    flatten_content_blocks,
)

__all__ = ["PiSession", "parse_mode_json"]

_TOOL_MODES = ("default", "none", "no_builtin", "allowlist")


class PiSession:
    """One headless ``pi -p --mode json`` invocation per task."""

    def __init__(
        self,
        *,
        cli: str = "pi",
        model: str | None = None,
        provider: str | None = None,
        thinking: str | None = None,
        timeout_s: float = 600.0,
        tool_mode: str = "default",
        tools: Sequence[str] = (),
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(cli, str) or not cli.strip():
            raise ValueError("cli must be a non-empty string")
        for name, value in (("model", model), ("provider", provider), ("thinking", thinking)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive number")
        if tool_mode not in _TOOL_MODES:
            raise ValueError(f"tool_mode must be one of {list(_TOOL_MODES)}, got {tool_mode!r}")
        for name, value in (("tools", tools), ("extra_args", extra_args)):
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise TypeError(f"{name} must be a sequence of names")
        tool_names = tuple(str(tool) for tool in tools)
        if tool_mode == "allowlist" and not tool_names:
            raise ValueError("tool_mode 'allowlist' requires at least one tool name")
        if env is not None and not isinstance(env, Mapping):
            raise TypeError("env must be a mapping")

        self._cli = cli
        self._model = model
        self._provider = provider
        self._thinking = thinking
        self._timeout_s = float(timeout_s)
        self._tool_mode = tool_mode
        self._tools = tool_names
        self._extra_args = tuple(str(argument) for argument in extra_args)
        self._env = dict(env) if env is not None else None
        self._runner = runner
        self._closed = False

    def argv(self, task: AgentTask) -> list[str]:
        """Build the exact command line, exposed so tests can assert isolation."""

        argv = [self._cli, "-p", "--mode", "json", "--no-session", "--no-approve"]
        if task.system:
            argv.extend(("--system-prompt", task.system))
        if self._provider is not None:
            argv.extend(("--provider", self._provider))
        if self._model is not None:
            argv.extend(("--model", self._model))
        if self._thinking is not None:
            argv.extend(("--thinking", self._thinking))
        if self._tool_mode == "none":
            argv.append("--no-tools")
        elif self._tool_mode == "no_builtin":
            argv.append("--no-builtin-tools")
        elif self._tool_mode == "allowlist":
            argv.extend(("--tools", ",".join(self._tools)))
        argv.extend(self._extra_args)
        return argv

    def run(self, task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
        if self._closed:
            raise RuntimeError("PiSession is closed")
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        runner = self._runner if self._runner is not None else subprocess.run
        try:
            completed = runner(
                self.argv(task),
                input=task.prompt,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                cwd=str(workspace),
                env=self._env,
            )
        except subprocess.TimeoutExpired as expired:
            partial = expired.stdout
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", errors="replace")
            return _replace(
                parse_mode_json(partial or ""),
                termination_reason="timeout",
                extra={"timeout_s": self._timeout_s, "partial_stream": True},
            )

        stdout = getattr(completed, "stdout", "") or ""
        stderr = getattr(completed, "stderr", "") or ""
        returncode = int(getattr(completed, "returncode", 0) or 0)
        outcome = parse_mode_json(stdout)
        if returncode == 0:
            return outcome
        return _replace(
            outcome,
            termination_reason="external_error",
            extra={"returncode": returncode, "stderr": stderr[-2000:]},
        )

    def close(self) -> None:
        self._closed = True


def _replace(
    outcome: ExternalRunOutcome,
    *,
    termination_reason: str,
    extra: Mapping[str, Any],
) -> ExternalRunOutcome:
    metadata = dict(outcome.provider_metadata)
    metadata.update(extra)
    return ExternalRunOutcome(
        final_text=outcome.final_text,
        events=outcome.events,
        termination_reason=termination_reason,
        usage=outcome.usage,
        provider_metadata=metadata,
    )


def parse_mode_json(stdout: str) -> ExternalRunOutcome:
    """Normalize a ``pi --mode json`` stream into one outcome.

    Assistant content comes from the authoritative ``message_end`` record rather
    than by re-assembling ``message_update`` deltas, and tool activity comes from
    the ``tool_execution_*`` events, which carry the call id on both halves.

    pi announces one call twice -- as a ``toolCall`` block inside the assistant
    message and again as ``tool_execution_start`` -- so calls are de-duplicated
    by id, first announcement wins. Without that, every tool-using run would
    report twice the tool calls it made.
    """

    if not isinstance(stdout, str):
        raise TypeError("stdout must be a string")

    events: list[ExternalEvent] = []
    metadata: dict[str, Any] = {"agent": "pi"}
    unhandled: list[str] = []
    usage: dict[str, Any] = {}
    seen_call_ids: set[str] = set()
    final_text = ""
    settled = False

    for number, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"pi json line {number} is not valid JSON: {exc}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"pi json line {number} is not a JSON object")

        record_type = record.get("type")
        if record_type == "session":
            metadata.update(session_id=record.get("id"), session_version=record.get("version"))
        elif record_type == "message_end":
            message = record.get("message")
            # `user` and `toolResult` roles repeat input we already have; only the
            # assistant record describes what the agent produced.
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                text = _project_assistant(message, events, seen_call_ids)
                if text:
                    final_text = text
                usage = _usage(message) or usage
                metadata.setdefault("model", message.get("model"))
                metadata.setdefault("provider", message.get("provider"))
        elif record_type == "tool_execution_start":
            event = _tool_call_event(record)
            assert event.tool_call is not None  # guaranteed by ExternalEvent
            if event.tool_call.id not in seen_call_ids:
                seen_call_ids.add(event.tool_call.id)
                events.append(event)
        elif record_type == "tool_execution_end":
            events.append(_tool_result_event(record))
        elif record_type in {
            "agent_start",
            "turn_start",
            "turn_end",
            "message_start",
            "message_update",
            "tool_execution_update",
            "queue_update",
            "agent_end",
            "compaction_start",
            "compaction_end",
            "auto_retry_start",
            "auto_retry_end",
        }:
            continue
        elif record_type == "agent_settled":
            settled = True
        elif record_type == "extension_error":
            metadata["extension_error"] = str(record.get("message") or record.get("error") or "")
        else:
            unhandled.append(str(record_type))

    has_content = any(event.kind in {"message", "tool_call"} for event in events)
    if not settled:
        metadata["missing_agent_settled"] = True
    if unhandled:
        metadata["unhandled_event_types"] = sorted(set(unhandled))
    if not has_content:
        # pi exits zero on provider rejection with an empty assistant message;
        # reporting that as a successful empty answer would hide the failure.
        metadata["empty_response"] = True
        return ExternalRunOutcome(
            final_text=final_text,
            events=tuple(events),
            termination_reason="external_error",
            usage=usage,
            provider_metadata=metadata,
        )
    return ExternalRunOutcome(
        final_text=final_text,
        events=tuple(events),
        termination_reason="final" if settled else "external_error",
        usage=usage,
        provider_metadata=metadata,
    )


def _usage(message: Mapping[str, Any]) -> dict[str, Any]:
    raw = message.get("usage")
    return dict(raw) if isinstance(raw, Mapping) else {}


def _project_assistant(
    message: Mapping[str, Any], events: list[ExternalEvent], seen_call_ids: set[str]
) -> str:
    content = message.get("content")
    if isinstance(content, str):
        if content:
            events.append(ExternalEvent(kind="message", content=content, raw=message))
        return content
    if not isinstance(content, Sequence):
        return ""
    text = ""
    for block in content:
        if not isinstance(block, Mapping):
            continue
        block_type = str(block.get("type") or "")
        if block_type == "text":
            value = str(block.get("text") or "")
            if value:
                events.append(ExternalEvent(kind="message", content=value, raw=block))
                text = value
        elif block_type == "thinking":
            value = str(block.get("thinking") or block.get("text") or "")
            if value:
                events.append(ExternalEvent(kind="reasoning", content=value, raw=block))
        elif block_type in {"toolCall", "tool_call"}:
            call_id = str(block.get("id") or "call")
            if call_id in seen_call_ids:
                continue
            seen_call_ids.add(call_id)
            events.append(
                ExternalEvent(
                    kind="tool_call",
                    tool_call=ToolCall(
                        id=call_id,
                        name=str(block.get("name") or "tool"),
                        arguments=encode_arguments(block.get("arguments", block.get("input", {}))),
                    ),
                    raw=block,
                )
            )
    return text


def _tool_call_event(record: Mapping[str, Any]) -> ExternalEvent:
    return ExternalEvent(
        kind="tool_call",
        tool_call=ToolCall(
            id=str(record.get("toolCallId") or "call"),
            name=str(record.get("toolName") or "tool"),
            arguments=encode_arguments(record.get("args", {})),
        ),
        raw=record,
    )


def _tool_result_event(record: Mapping[str, Any]) -> ExternalEvent:
    result = record.get("result")
    content = result.get("content") if isinstance(result, Mapping) else result
    call_id = record.get("toolCallId")
    tool_id = record.get("toolName")
    return ExternalEvent(
        kind="tool_result",
        content=flatten_content_blocks(content),
        call_id=str(call_id) if call_id else None,
        tool_id=str(tool_id) if tool_id else None,
        failed=bool(record.get("isError")),
        raw=record,
    )
