# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""One persistent Codex app-server conversation for an Environment episode.

The Environment owns physics, budgets and success. This adapter owns only the
conversation and its process: a failed model stream may continue the same
thread, but an ambiguous tool execution is never dispatched a second time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import selectors
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.tools.mcp_content import mcp_content_blocks
from alphaapollo.common.generation.base import ToolCall
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
)
from alphaapollo.reasoning.runtime.external.cli import CliSettings
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
    encode_arguments,
)

from ._codex_observations import CodexObservationHistory

__all__ = ["CodexAppServerSession"]

_ISOLATION = {
    "features.hooks": False,
    "features.apps": False,
    "features.plugins": False,
    "features.remote_plugin": False,
    "features.memories": False,
    "features.multi_agent": False,
    "features.skill_mcp_dependency_install": False,
    "features.shell_tool": True,
    "features.view_image": True,
    "project_doc_max_bytes": 0,
}
_TRANSIENT = (
    "stream disconnected",
    "responsestreamdisconnected",
    "error decoding response body",
    "network error",
    "connection reset",
    "connection closed",
    "connection timed out",
    "tls close_notify",
)
_PERMANENT = (
    "usage limit",
    "quota",
    "rate limit",
    "unauthorized",
    "authentication",
    "invalid api key",
    "permission denied",
    "safety",
)
_NETWORK_RETRY_DELAYS = (5, 15, 30)


class _Cancelled(Exception):
    pass


def _content_items(blocks: Sequence[Mapping[str, Any]], *, initial: bool = False) -> list[dict]:
    items = []
    for block in blocks:
        if block["type"] == "text":
            items.append({"type": "text" if initial else "inputText", "text": block["text"]})
        elif block["type"] == "image":
            url = f"data:{block['mimeType']};base64,{block['data']}"
            items.append(
                {"type": "image", "url": url}
                if initial
                else {"type": "inputImage", "imageUrl": url}
            )
        else:
            raise ValueError("Codex observations support only public text and image blocks")
    return items


class CodexAppServerSession:
    """Persistent episode context, explicitly granted tools, bounded recovery.

    Constructor tools bound the runtime capabilities. Each task grants a subset;
    only that subset is advertised to Codex and accepted for dispatch.
    """

    # Constructor and composition share the defaults recorded in run identity.
    CONFIG_DEFAULTS = {
        "timeout_s": 7200,
        "sandbox": "workspace-write",
        "reasoning_effort": "low",
        "max_continuations": 2,
        "network_retries": 3,
    }

    def __init__(
        self,
        *,
        cli: str = "codex",
        model: str | None = None,
        reasoning_effort: str = CONFIG_DEFAULTS["reasoning_effort"],
        tools: Sequence[str],
        timeout_s: float = CONFIG_DEFAULTS["timeout_s"],
        sandbox: str = CONFIG_DEFAULTS["sandbox"],
        max_continuations: int = CONFIG_DEFAULTS["max_continuations"],
        network_retries: int = CONFIG_DEFAULTS["network_retries"],
        env: Mapping[str, str] | None = None,
        transport_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("codex_app_server requires an explicit non-empty model")
        if reasoning_effort not in {"low", "medium", "high", "xhigh", "max", "ultra"}:
            raise ValueError("reasoning_effort must name an explicit supported effort")
        if sandbox not in {"read-only", "workspace-write"}:
            raise ValueError("codex_app_server sandbox must be read-only or workspace-write")
        if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence) or not tools:
            raise ValueError("codex_app_server requires a non-empty sequence of tool names")
        if any(not isinstance(tool, str) or not tool.strip() for tool in tools):
            raise ValueError("tool names must be non-empty strings")
        if len(set(tools)) != len(tools):
            raise ValueError("tool names must be unique")
        for name, value in (
            ("max_continuations", max_continuations),
            ("network_retries", network_retries),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 3:
                raise ValueError(f"{name} must be an integer between 0 and 3")
        self._settings = CliSettings(cli=cli, timeout_s=timeout_s, env=env)
        if not math.isfinite(self._settings.timeout_s):
            raise ValueError("timeout_s must be finite")
        self._model, self._effort = model, reasoning_effort
        self._allowed_tools = frozenset(tools)
        self._sandbox = sandbox
        self._max_continuations, self._network_retries = max_continuations, network_retries
        self._factory = transport_factory or _StdioTransport
        self._closed = False
        self._used = False
        self._transport: Any = None
        self._history: CodexObservationHistory | None = None
        self._initial_blocks: list[dict[str, Any]] | None = None
        self._workspace: Path | None = None

    def argv(self) -> list[str]:
        argv = [self._settings.cli, "app-server", "--stdio", "--strict-config"]
        for key, value in _ISOLATION.items():
            argv.extend(("-c", f"{key}={json.dumps(value)}"))
        return argv

    def prepare_initial_observation(self, observation: Any, *, prompt: str, workspace: Path) -> str:
        if self._closed or self._used or self._initial_blocks is not None:
            raise RuntimeError("CodexAppServerSession already prepared, used or closed")
        self._workspace = workspace.resolve()
        self._initial_blocks = list(mcp_content_blocks(observation))
        # run() sends these blocks once, including the original instruction in
        # their text. Returning text preserves the Runtime's normal task record.
        return (
            "\n".join(block["text"] for block in self._initial_blocks if block["type"] == "text")
            or prompt
        )

    def run(
        self, task: AgentTask, *, workspace: Path, cancel: threading.Event | None = None
    ) -> ExternalRunOutcome:
        if self._closed or self._used:
            raise RuntimeError("CodexAppServerSession is single-use and is already used or closed")
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        tools = tuple(task.tools)
        if set(tools) - self._allowed_tools:
            raise ValueError("task tools exceed the session's allowed Environment capabilities")
        if task.model is not None and task.model != self._model:
            raise ValueError("task model differs from the configured Codex model")
        workspace = workspace.resolve()
        if self._workspace is not None and self._workspace != workspace:
            raise ValueError("initial observation belongs to a different workspace")
        self._used = True
        if self._history is None:
            self._history = CodexObservationHistory(workspace)
        # The Runtime can append authorized memory after prepare_initial_observation.
        # Its final task prompt is authoritative; cached images must not replace it.
        initial = self._history.record(
            [
                {"type": "text", "text": task.prompt},
                *(block for block in (self._initial_blocks or ()) if block["type"] == "image"),
            ]
        )
        events: list[ExternalEvent] = []
        metadata: dict[str, Any] = {
            "agent": "codex_app_server",
            "model": self._model,
            "reasoning_effort": self._effort,
            "persistent_episode_context": True,
            "system_prompt_inlined": False,
            "image_history_window": None,
            "prompt_sha256": hashlib.sha256(task.system.encode()).hexdigest(),
            "network_retries": 0,
            "premature_turn_continuations": 0,
        }
        deadline = time.monotonic() + self._settings.timeout_s
        cancelled = cancel or threading.Event()
        watchdog_stop = threading.Event()
        watchdog: threading.Thread | None = None
        bridge = EnvironmentSocketToolBridge(
            workspace / ENVIRONMENT_SOCKET_NAME, timeout_s=self._settings.timeout_s
        )

        def watch() -> None:
            while not watchdog_stop.wait(0.05):
                if cancelled.is_set() or time.monotonic() >= deadline:
                    bridge.close()
                    if self._transport is not None:
                        self._transport.close()
                    return

        watchdog = threading.Thread(target=watch, daemon=True, name="codex-episode-deadline")
        watchdog.start()
        try:
            self._check_deadline(deadline, cancelled)
            specs = bridge.tool_specs()
            self._check_deadline(deadline, cancelled)
            if specs is None:
                raise ValueError("codex_app_server requires an Environment-owned tool catalog")
            catalog = {spec.tool_id: spec for spec in specs}
            if set(tools) - catalog.keys():
                raise ValueError("configured tools are missing from the Environment catalog")
            dynamic = [
                {
                    "type": "function",
                    "name": name,
                    "description": catalog[name].description,
                    "inputSchema": catalog[name].to_openai_tool()["function"]["parameters"],
                }
                for name in tools
            ]
            self._transport = self._factory(self.argv(), workspace, env=self._settings.env)

            self._request(
                "initialize",
                {
                    "clientInfo": {"name": "alphaapollo", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
                deadline,
                cancelled,
            )
            self._transport.notify("initialized", {})
            resolved = self._request(
                "config/read", {"cwd": str(workspace), "includeLayers": False}, deadline, cancelled
            )
            config = self._thread_config(resolved)
            response = self._request(
                "thread/start",
                {
                    "cwd": str(workspace),
                    "model": self._model,
                    "modelProvider": "openai",
                    "config": config,
                    "developerInstructions": task.system,
                    "dynamicTools": dynamic,
                    "ephemeral": False,
                    "allowProviderModelFallback": False,
                    "approvalPolicy": "never",
                    "sandbox": self._sandbox,
                    "selectedCapabilityRoots": [],
                },
                deadline,
                cancelled,
            )
            if (
                response.get("model") != self._model
                or response.get("reasoningEffort") != self._effort
            ):
                metadata["identity_error"] = "Codex returned a different model or reasoning effort"
                raise RuntimeError(metadata["identity_error"])
            metadata.update(
                identity_verified=True,
                returned_model=response["model"],
                returned_reasoning_effort=response["reasoningEffort"],
            )
            thread_id = _identifier(response.get("thread", {}).get("id"), "thread id")
            metadata["thread_id"] = thread_id
            turn_id = self._start_turn(
                thread_id, _content_items(initial, initial=True), deadline, cancelled
            )
            return self._run_episode(
                bridge, thread_id, turn_id, events, metadata, deadline, cancelled, tools=tools
            )
        except Exception as exc:
            reason = (
                "cancelled"
                if cancelled.is_set() or isinstance(exc, _Cancelled)
                else "timeout"
                if time.monotonic() >= deadline or isinstance(exc, TimeoutError)
                else "external_error"
            )
            metadata["error"] = str(exc)
            return ExternalRunOutcome(
                final_text="",
                events=tuple(events),
                termination_reason=reason,
                usage=metadata.get("token_usage", {}),
                provider_metadata=metadata,
            )
        finally:
            watchdog_stop.set()
            if self._transport is not None:
                self._transport.close()
            if watchdog is not None:
                watchdog.join(timeout=2)
            bridge.close()

    def _thread_config(self, resolved: Mapping[str, Any]) -> dict[str, Any]:
        config = resolved.get("config")
        if not isinstance(config, Mapping):
            raise RuntimeError("Codex config/read returned no resolved configuration")
        if config.get("model_instructions_file"):
            raise ValueError(
                "codex_app_server refuses inherited model_instructions_file; "
                "use a clean Codex profile"
            )
        overrides: dict[str, Any] = {**_ISOLATION, "model_reasoning_effort": self._effort}
        servers = config.get("mcp_servers", {}) or {}
        if not isinstance(servers, Mapping):
            raise RuntimeError("Codex resolved mcp_servers must be a mapping")
        for name in servers:
            # Quoted TOML key components preserve dots inside server IDs.
            prefix = "mcp_servers." + json.dumps(name)
            overrides[prefix + ".enabled"] = False
            overrides[prefix + ".required"] = False
        return overrides

    def _run_episode(
        self,
        bridge: Any,
        thread_id: str,
        turn_id: str,
        events: list[ExternalEvent],
        metadata: dict[str, Any],
        deadline: float,
        cancel: threading.Event,
        *,
        tools: tuple[str, ...],
    ) -> ExternalRunOutcome:
        call_ids: set[str] = set()
        completed_items: set[str] = set()
        unhandled: set[str] = set()
        final_text = ""
        while True:
            self._check_deadline(deadline, cancel)
            try:
                message = self._transport.next_message(min(0.1, deadline - time.monotonic()))
            except TimeoutError:
                continue
            method, params = message.get("method"), message.get("params", {})
            if not isinstance(params, Mapping):
                raise RuntimeError("Codex event params must be an object")
            if "threadId" in params and params["threadId"] != thread_id:
                raise RuntimeError("Codex event belongs to a different thread")
            if "turnId" in params and params["turnId"] != turn_id:
                raise RuntimeError("Codex event belongs to a different turn")
            if "id" in message:
                if method != "item/tool/call":
                    raise RuntimeError(f"Unsupported Codex server request: {method}")
                if params.get("threadId") != thread_id or params.get("turnId") != turn_id:
                    raise RuntimeError("Dynamic tool call lacks current thread/turn identifiers")
                call_id = _identifier(params.get("callId"), "tool call id")
                if call_id in call_ids:
                    raise RuntimeError(
                        "Duplicate Codex tool call id; execution will not be replayed"
                    )
                call_ids.add(call_id)
                tool, arguments = params.get("tool"), params.get("arguments")
                if (
                    tool not in tools
                    or not isinstance(arguments, Mapping)
                    or params.get("namespace")
                ):
                    raise RuntimeError("Codex requested an ungranted or malformed Environment tool")
                action = {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool,
                        "arguments": encode_arguments(arguments),
                    },
                }
                result = bridge.dispatch(action, None)
                payload = result.observation_payload()
                content = payload.get("content")
                if isinstance(content, str):
                    content = json.loads(content)
                if not isinstance(content, Mapping):
                    raise RuntimeError("Environment returned no structured public observation")
                tool_result = content.get("tool", {})
                blocks = self._history.record(result.content_blocks())
                failed = payload.get("ok") is False
                events.append(
                    ExternalEvent(
                        kind="tool_call",
                        tool_call=ToolCall(
                            id=call_id, name=tool, arguments=encode_arguments(arguments)
                        ),
                        call_id=call_id,
                        tool_id=tool,
                        raw=message,
                    )
                )
                events.append(
                    ExternalEvent(
                        kind="tool_result",
                        content=json.dumps(payload, ensure_ascii=False),
                        call_id=call_id,
                        tool_id=tool,
                        failed=failed,
                        raw={"type": "environment_tool_result"},
                    )
                )
                self._transport.reply(
                    message["id"], {"contentItems": _content_items(blocks), "success": not failed}
                )
                if isinstance(tool_result, Mapping) and tool_result.get("progress_uncertain"):
                    raise RuntimeError(
                        "Environment action progress is uncertain; refusing further actions"
                    )
                if content.get("environment_terminated") is True:
                    metadata["environment_terminated"] = True
                    metadata["unhandled_event_types"] = sorted(unhandled)
                    return ExternalRunOutcome(
                        final_text=final_text,
                        events=tuple(events),
                        usage=metadata.get("token_usage", {}),
                        provider_metadata=metadata,
                    )
            elif method == "thread/tokenUsage/updated":
                usage = params.get("tokenUsage", {}).get("total")
                if isinstance(usage, Mapping):
                    # The protocol reports a cumulative snapshot, not a delta.
                    metadata["token_usage"] = dict(usage)
            elif method == "turn/completed":
                turn = params.get("turn", {})
                if params.get("threadId") != thread_id or turn.get("id") != turn_id:
                    raise RuntimeError("Codex completed a different turn")
                status = turn.get("status")
                if status == "failed":
                    error = json.dumps(turn.get("error"), ensure_ascii=False)
                    lowered = error.lower()
                    transient = any(value in lowered for value in _TRANSIENT) and not any(
                        value in lowered for value in _PERMANENT
                    )
                    if not transient or metadata["network_retries"] >= self._network_retries:
                        raise RuntimeError(f"Codex turn failed: {error}")
                    metadata["network_retries"] += 1
                    # Only terminal failed turns are eligible: no turn/start or
                    # tool RPC with an ambiguous outcome is ever retried.
                    until = min(
                        deadline,
                        time.monotonic() + _NETWORK_RETRY_DELAYS[metadata["network_retries"] - 1],
                    )
                    while time.monotonic() < until:
                        self._check_deadline(deadline, cancel)
                        cancel.wait(min(0.1, until - time.monotonic()))
                    text = (
                        "Continue this same episode after the failed model network stream. "
                        "Read the latest observations/history.jsonl. "
                        "Do not reset or replay executed actions."
                    )
                elif status == "completed":
                    if not tools:
                        # A tool-free stage submits its text to the Runtime,
                        # which lets the Environment decide stage completion.
                        metadata["unhandled_event_types"] = sorted(unhandled)
                        return ExternalRunOutcome(
                            final_text=final_text,
                            events=tuple(events),
                            usage=metadata.get("token_usage", {}),
                            provider_metadata=metadata,
                        )
                    if metadata["premature_turn_continuations"] >= self._max_continuations:
                        raise RuntimeError(
                            "Codex repeatedly ended while the Environment episode was unfinished"
                        )
                    metadata["premature_turn_continuations"] += 1
                    text = (
                        "The same Environment episode is unfinished. Continue from its latest "
                        "recorded observation; do not reset or replay executed actions."
                    )
                else:
                    raise RuntimeError(f"Codex turn ended with status {status!r}")
                turn_id = self._start_turn(
                    thread_id, [{"type": "text", "text": text}], deadline, cancel
                )
            elif method == "item/completed":
                if params.get("threadId") != thread_id or params.get("turnId") != turn_id:
                    raise RuntimeError("Completed Codex item lacks current thread/turn identifiers")
                item = params.get("item", {})
                item_id = _identifier(item.get("id"), "completed item id")
                if item_id in completed_items:
                    raise RuntimeError("Duplicate completed Codex item")
                completed_items.add(item_id)
                kind = item.get("type")
                if kind == "dynamicToolCall":
                    continue  # Recorded exactly once at the server request.
                if kind == "agentMessage":
                    final_text = str(item.get("text", ""))
                    events.append(ExternalEvent(kind="message", content=final_text, raw=item))
                elif kind in {
                    "commandExecution",
                    "fileChange",
                    "mcpToolCall",
                    "webSearch",
                    "imageView",
                }:
                    metadata.setdefault("external_tool_events", []).append(dict(item))
                elif kind not in {"reasoning", "userMessage"}:
                    unhandled.add("item:" + str(kind))
            elif method in {"turn/started", "thread/started"}:
                if method == "turn/started" and params.get("turn", {}).get("id") != turn_id:
                    raise RuntimeError("Codex started a different turn")
                if method == "thread/started" and params.get("thread", {}).get("id") != thread_id:
                    raise RuntimeError("Codex started a different thread")
            else:
                unhandled.add(str(method))

    def _start_turn(
        self, thread_id: str, items: list[dict], deadline: float, cancel: threading.Event
    ) -> str:
        result = self._request(
            "turn/start",
            {
                "threadId": thread_id,
                "model": self._model,
                "effort": self._effort,
                "approvalPolicy": "never",
                "input": items,
            },
            deadline,
            cancel,
        )
        return _identifier(result.get("turn", {}).get("id"), "turn id")

    def _request(self, method: str, params: dict, deadline: float, cancel: threading.Event) -> dict:
        self._check_deadline(deadline, cancel)
        result = self._transport.request(method, params, deadline - time.monotonic())
        self._check_deadline(deadline, cancel)
        if not isinstance(result, dict):
            raise RuntimeError(f"Codex {method} returned a non-object result")
        return result

    @staticmethod
    def _check_deadline(deadline: float, cancel: threading.Event) -> None:
        if cancel.is_set():
            raise _Cancelled("Codex episode cancelled")
        if time.monotonic() >= deadline:
            raise TimeoutError("Codex episode exceeded its overall deadline")

    def close(self) -> None:
        self._closed = True
        if self._transport is not None:
            self._transport.close()


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Codex returned no valid {name}")
    return value


class _StdioTransport:
    """Sequential JSON-RPC with a bounded, process-group-owned lifecycle."""

    def __init__(
        self, argv: Sequence[str], workspace: Path, *, env: Mapping[str, str] | None = None
    ) -> None:
        self._incoming: queue.Queue = queue.Queue()
        self._pending: deque = deque()
        self._closed = False
        self._close_lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._next_id = 0
        self._stderr = (workspace / "codex-app-server.stderr.log").open("wb")
        try:
            self.process = subprocess.Popen(
                argv,
                cwd=workspace,
                env=None if env is None else dict(env),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                start_new_session=True,
            )
        except BaseException:
            self._stderr.close()
            raise
        self._reader = threading.Thread(
            target=self._read, daemon=True, name="codex-app-server-stdout"
        )
        self._reader.start()

    def _read(self) -> None:
        try:
            assert self.process.stdout is not None
            # A detached descendant can keep stdout open after the owned process
            # group exits. Poll raw bytes so even an unfinished JSON line cannot
            # block shutdown or hold BufferedReader's lock during close().
            with self.process.stdout as stream, selectors.DefaultSelector() as selector:
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ)
                pending = b""
                while not self._closed:
                    if not selector.select(timeout=0.1):
                        continue
                    try:
                        chunk = os.read(stream.fileno(), 65536)
                    except BlockingIOError:
                        continue
                    lines = (pending + chunk).split(b"\n")
                    pending = lines.pop()
                    if not chunk and pending:
                        lines.append(pending)
                    for line in lines:
                        value = json.loads(line)
                        if not isinstance(value, dict):
                            raise RuntimeError("Codex app-server output is not an object")
                        self._incoming.put(value)
                    if not chunk:
                        break
        except Exception as exc:
            self._incoming.put(exc)
        finally:
            self._incoming.put(
                EOFError("Codex app-server stdout closed; inspect codex-app-server.stderr.log")
            )

    def _send(self, message: dict) -> None:
        pending = memoryview((json.dumps(message, separators=(",", ":")) + "\n").encode())
        with selectors.DefaultSelector() as selector:
            with self._stdin_lock:
                if self._closed:
                    raise RuntimeError("Codex app-server transport is closed")
                assert self.process.stdin is not None
                stream = self.process.stdin
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_WRITE)
            while pending:
                if self._closed:
                    raise RuntimeError("Codex app-server transport is closed")
                if not selector.select(timeout=0.1):
                    continue
                # Share the lock only for nonblocking IO and close: a full pipe
                # must not block the watchdog, and close must not recycle the FD
                # between our closed check and write.
                with self._stdin_lock:
                    if self._closed:
                        raise RuntimeError("Codex app-server transport is closed")
                    try:
                        written = os.write(stream.fileno(), pending)
                    except BlockingIOError:
                        continue
                pending = pending[written:]

    def request(self, method: str, params: dict, timeout: float) -> dict:
        self._next_id += 1
        request_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            message = self._receive(max(0, deadline - time.monotonic()))
            if "id" in message:
                if "method" in message or message["id"] != request_id:
                    raise RuntimeError(
                        "Unexpected Codex request or RPC response while awaiting acknowledgement"
                    )
                if "error" in message:
                    raise RuntimeError(f"Codex {method} RPC failed: {message['error']}")
                return message.get("result")
            self._pending.append(message)

    def _receive(self, timeout: float) -> dict:
        try:
            value = self._incoming.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("Codex app-server response deadline exceeded") from exc
        if isinstance(value, Exception):
            raise value
        return value

    def next_message(self, timeout: float) -> dict:
        return self._pending.popleft() if self._pending else self._receive(timeout)

    def notify(self, method: str, params: dict) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def reply(self, request_id: Any, result: dict) -> None:
        self._send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            # The leader PID is reserved until wait(), so its group remains safe
            # to signal even if the leader exited before its descendants.
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=2)
            self._reader.join(timeout=2)
            # The reader owns and closes stdout; never contend for its IO lock.
            with self._stdin_lock:
                if self.process.stdin is not None:
                    self.process.stdin.close()
            self._stderr.close()
