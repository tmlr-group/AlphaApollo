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

pi-hosted runs are the ones whose built-in tool ids (``read``, ``bash``, ``edit``,
``write``, ``grep``, ``find``, ``ls``) are exactly this repository's
``PUBLIC_TOOL_IDS`` -- they were vendored from it (see ``PI_SOURCE``).  It is
also the one with no MCP client, so ``mcp_servers`` is served through
``pi_extension.ts``, a bundled extension that speaks MCP to the same server the
other native runners spawn.  Because an extension registers plain names, a
bridged pi-hosted run is the one whose model-facing surface matches the native path:
``bash``, not ``mcp__alphaapollo__bash``.  Bridging costs the tool mode --
``--no-tools`` would disable extension tools too, and the default leaves pi's
own beside ours -- so a bridged run must choose ``no_builtin`` or ``allowlist``.

pi exits zero even when a provider rejects the request, emitting an assistant
message with empty content.  That silence is reported as ``external_error``
rather than an empty successful answer.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.common.generation.base import ToolCall
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.container import CONTAINER_PI_EXTENSION
from alphaapollo.reasoning.runtime.external.bridge.content import mcp_content_blocks
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import normalize_mcp_servers
from alphaapollo.reasoning.runtime.external.cli import (
    CliRunner,
    CliSettings,
    finalize_outcome,
    run_cli,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
    encode_arguments,
    flatten_content_blocks,
)

__all__ = [
    "EXTENSION_PATH",
    "INITIAL_CONTENT_ENV",
    "SERVERS_ENV",
    "CodexViaPiSession",
    "PiSession",
    "parse_mode_json",
]

_TOOL_MODES = ("default", "none", "no_builtin", "allowlist")

#: Tool modes that actually leave the bridged tools reachable and alone.
_BRIDGED_TOOL_MODES = ("no_builtin", "allowlist")

#: The bundled extension, loaded with ``-e``; it is packaged data, not source.
EXTENSION_PATH = Path(__file__).parent.parent / "bridge" / "pi_extension.ts"

#: How the extension learns which servers to speak to. pi has no way to pass
#: arguments to an extension, so the declaration travels in the environment.
SERVERS_ENV = "ALPHAAPOLLO_MCP_SERVERS"

#: Per-task sidecar consumed by the bundled extension before Pi's first model call.
INITIAL_CONTENT_ENV = "ALPHAAPOLLO_INITIAL_CONTENT_PATH"

_INITIAL_CONTENT_VERSION = 1
_MAX_INITIAL_CONTENT_BYTES = 8 * 1024 * 1024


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
        mcp_servers: Mapping[str, Any] | None = None,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        runner: CliRunner | None = None,
    ) -> None:
        for name, value in (("model", model), ("provider", provider), ("thinking", thinking)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if tool_mode not in _TOOL_MODES:
            raise ValueError(f"tool_mode must be one of {list(_TOOL_MODES)}, got {tool_mode!r}")
        if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise TypeError("tools must be a sequence of names")
        tool_names = tuple(str(tool) for tool in tools)
        if tool_mode == "allowlist" and not tool_names:
            raise ValueError("tool_mode 'allowlist' requires at least one tool name")
        servers = normalize_mcp_servers(mcp_servers)
        scoped_env = dict(env) if env is not None else None
        if scoped_env is not None:
            scoped_env.pop(SERVERS_ENV, None)
            scoped_env.pop(INITIAL_CONTENT_ENV, None)
        server_declaration: str | None = None
        if servers:
            remote = sorted(name for name, spec in servers.items() if "url" in spec)
            if remote:
                raise ValueError(f"the pi extension speaks stdio only; {remote} declare a url")
            if tool_mode not in _BRIDGED_TOOL_MODES:
                raise ValueError(
                    f"tool_mode {tool_mode!r} would disable or shadow the bridged tools; "
                    f"a bridged run must use one of {list(_BRIDGED_TOOL_MODES)}"
                )
            if scoped_env is None:
                scoped_env = dict(os.environ)
                scoped_env.pop(SERVERS_ENV, None)
                scoped_env.pop(INITIAL_CONTENT_ENV, None)
            server_declaration = json.dumps(servers, sort_keys=True)
            scoped_env[SERVERS_ENV] = server_declaration
        self._settings = CliSettings(
            cli=cli,
            timeout_s=timeout_s,
            env=scoped_env,
            extra_args=extra_args,
            runner=runner,
        )
        self._bridged = bool(servers)
        self._server_declaration = server_declaration
        self._model = model
        self._provider = provider
        self._thinking = thinking
        self._tool_mode = tool_mode
        self._tools = tool_names
        self._closed = False
        self._initial_content_path: Path | None = None

    def argv(self, task: AgentTask) -> list[str]:
        """Build the exact command line, exposed so tests can assert isolation."""

        argv = [self._settings.cli, "-p", "--mode", "json", "--no-session", "--no-approve"]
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
        if self._bridged or self._initial_content_path is not None:
            # Keep robot runs deterministic: explicit extensions still load
            # with this flag, while user/project auto-discovery is disabled.
            argv.extend(("--no-extensions", "-e", str(EXTENSION_PATH)))
        argv.extend(self._settings.extra_args)
        return argv

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        if self._closed:
            raise RuntimeError("PiSession is closed")
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        settings = self._settings
        initial_content_path = self._initial_content_path
        if initial_content_path is not None:
            if initial_content_path.parent.resolve() != workspace.resolve():
                raise RuntimeError("initial observation sidecar does not belong to this workspace")
            run_env = dict(settings.env) if settings.env is not None else dict(os.environ)
            run_env.pop(SERVERS_ENV, None)
            run_env.pop(INITIAL_CONTENT_ENV, None)
            if self._server_declaration is not None:
                run_env[SERVERS_ENV] = self._server_declaration
            run_env[INITIAL_CONTENT_ENV] = str(initial_content_path)
            settings = replace(settings, env=run_env)
        try:
            run = run_cli(
                self.argv(task),
                prompt=task.prompt,
                workspace=workspace,
                settings=settings,
                cancel=cancel,
            )
        except BaseException:
            if initial_content_path is not None:
                initial_content_path.unlink(missing_ok=True)
                self._initial_content_path = None
            raise
        if initial_content_path is not None:
            consumed = not os.path.lexists(initial_content_path)
            initial_content_path.unlink(missing_ok=True)
            self._initial_content_path = None
            if not consumed:
                raise RuntimeError(
                    "pi extension did not consume the initial multimodal observation"
                )
        outcome = parse_mode_json(run.stdout)
        # Parsed tool events have already replaced inline pixels with bounded
        # placeholders. Do not retain the original JSONL-sized image copies
        # through outcome finalization.
        run = replace(run, stdout="")
        if initial_content_path is not None and _initial_observation_extension_failed(
            outcome.provider_metadata
        ):
            raise RuntimeError(
                "pi extension failed while attaching the initial multimodal observation"
            )
        return finalize_outcome(outcome, run, timeout_s=self._settings.timeout_s)

    def prepare_initial_observation(
        self,
        observation: Any,
        *,
        prompt: str,
        workspace: Path,
    ) -> str:
        """Stage rich Environment input for the extension's first-turn hook."""

        if self._closed:
            raise RuntimeError("PiSession is closed")
        if self._initial_content_path is not None:
            raise RuntimeError("PiSession already has a pending initial observation")
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not isinstance(workspace, Path):
            raise TypeError("workspace must be a Path")

        blocks = list(mcp_content_blocks(observation))
        initial_prompt = prompt
        if blocks[0]["type"] == "text" and blocks[0]["text"].strip():
            initial_prompt = blocks.pop(0)["text"]
        if not blocks:
            return initial_prompt

        document = _initial_content_document(blocks)
        resolved_workspace = workspace.resolve()
        resolved_workspace.mkdir(parents=True, exist_ok=True)
        path = resolved_workspace / f".alphaapollo-initial-content-{secrets.token_hex(12)}.json"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as sidecar:
                sidecar.write(document)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self._initial_content_path = path
        return initial_prompt

    def close(self) -> None:
        if self._initial_content_path is not None:
            self._initial_content_path.unlink(missing_ok=True)
            self._initial_content_path = None
        self._closed = True


class CodexViaPiSession(PiSession):
    """Run an OpenAI Codex provider through pi's exclusive tool loop.

    Native ``codex exec`` still exposes Codex-owned execution tools.  pi can
    select the same ``openai-codex`` provider while ``--no-builtin-tools``
    leaves only the AlphaApollo extension visible, so Environment-backed runs
    use this explicit adapter instead of claiming the native CLI is bounded.
    """

    def __init__(self, *, provider: str = "openai-codex", **options: Any) -> None:
        if provider != "openai-codex":
            raise ValueError("CodexViaPiSession provider is fixed to 'openai-codex'")
        super().__init__(provider=provider, **options)

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        outcome = super().run(task, workspace=workspace, cancel=cancel)
        return ExternalRunOutcome(
            final_text=outcome.final_text,
            events=outcome.events,
            termination_reason=outcome.termination_reason,
            usage=outcome.usage,
            provider_metadata={
                **outcome.provider_metadata,
                "agent": "codex_via_pi",
                "runner": "pi",
            },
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
    extension_errors: list[dict[str, Any]] = []
    unhandled: list[str] = []
    usage: dict[str, Any] = {}
    seen_call_ids: set[str] = set()
    final_text = ""
    settled = False

    for number, line in _numbered_json_lines(stdout):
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
            extension_errors.append(dict(record))
        else:
            unhandled.append(str(record_type))

    has_content = any(event.kind in {"message", "tool_call"} for event in events)
    if not settled:
        metadata["missing_agent_settled"] = True
    if unhandled:
        metadata["unhandled_event_types"] = sorted(set(unhandled))
    if extension_errors:
        metadata["extension_errors"] = extension_errors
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


def _numbered_json_lines(value: str) -> Iterator[tuple[int, str]]:
    """Yield one line at a time without materializing a second full-size list."""

    start = 0
    number = 1
    while start < len(value):
        end = value.find("\n", start)
        if end < 0:
            line = value[start:]
            start = len(value)
        else:
            line = value[start:end]
            start = end + 1
        yield number, line.removesuffix("\r")
        number += 1


def _initial_observation_extension_failed(metadata: Mapping[str, Any]) -> bool:
    records = metadata.get("extension_errors")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        return False

    expected_paths = {
        os.path.normcase(str(EXTENSION_PATH.resolve())),
        os.path.normcase(CONTAINER_PI_EXTENSION),
    }
    for record in records:
        if not isinstance(record, Mapping) or record.get("event") != "before_agent_start":
            continue
        extension_path = record.get("extensionPath")
        if not isinstance(extension_path, str) or not extension_path:
            continue
        try:
            actual_path = os.path.normcase(str(Path(extension_path).resolve()))
        except (OSError, RuntimeError, ValueError):
            continue
        if actual_path in expected_paths:
            return True
    return False


def _initial_content_document(blocks: Sequence[Mapping[str, Any]]) -> bytes:
    """Encode one bounded sidecar without first duplicating the whole JSON string."""

    document = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
    envelope = {"version": _INITIAL_CONTENT_VERSION, "content": blocks}
    for chunk in encoder.iterencode(envelope):
        encoded = chunk.encode("utf-8")
        if len(document) + len(encoded) > _MAX_INITIAL_CONTENT_BYTES:
            raise ValueError("initial multimodal observation exceeds the size limit")
        document.extend(encoded)
    return bytes(document)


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
    recorded_content = _without_inline_image_data(content)
    recorded_raw = dict(record)
    if isinstance(result, Mapping) and "content" in result:
        recorded_raw["result"] = {**dict(result), "content": recorded_content}
    elif not isinstance(result, Mapping) and "result" in record:
        recorded_raw["result"] = recorded_content
    call_id = record.get("toolCallId")
    tool_id = record.get("toolName")
    return ExternalEvent(
        kind="tool_result",
        content=flatten_content_blocks(recorded_content),
        call_id=str(call_id) if call_id else None,
        tool_id=str(tool_id) if tool_id else None,
        failed=bool(record.get("isError")),
        raw=recorded_raw,
    )


def _without_inline_image_data(content: Any) -> Any:
    """Keep Pi event diagnostics without copying base64 pixels into trajectories."""

    if isinstance(content, Mapping) and content.get("type") == "image":
        return _image_event_placeholder(content)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        return [
            (
                _image_event_placeholder(block)
                if isinstance(block, Mapping) and block.get("type") == "image"
                else block
            )
            for block in content
        ]
    return content


def _image_event_placeholder(block: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {"type": "image", "dataOmitted": True}
    mime_type = block.get("mimeType")
    if isinstance(mime_type, str):
        summary["mimeType"] = mime_type
    data = block.get("data")
    if isinstance(data, str):
        summary["base64Chars"] = len(data)
    return summary
