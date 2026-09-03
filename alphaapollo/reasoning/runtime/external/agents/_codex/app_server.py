# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Strict client for the reviewed, MCP-only Codex app-server release.

This module owns the app-server protocol and nothing outside it. The caller
supplies one complete launch command, normally a reviewed supervisor that puts
Codex and the loopback model relay in the same Bubblewrap network namespace.
The shared CLI layer still owns process groups, deadlines, cancellation,
bounded output, and reaping.

One session is one Runtime Episode. It accepts exactly the robotics evaluation
tool catalog over one authenticated task-socket descriptor, starts one
ephemeral app-server thread, and completes one turn. Any protocol ambiguity,
server request, or non-MCP action closes the process before the error escapes.
An application-level MCP failure remains a tool observation so Codex can
recover or finish the turn.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import secrets
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol
from urllib.parse import urlsplit

from alphaapollo.common.generation.base import ToolCall
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.content import mcp_content_blocks
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME,
    mcp_tool_schema_sha256,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    TASK_SOCKET_DESCRIPTOR_NAME,
    TaskSocketDescriptor,
)
from alphaapollo.reasoning.runtime.external.cli import (
    CliProcessLaunchCancelled,
    ManagedCliProcess,
    open_cli_process,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
    _add_exception_note,
    encode_arguments,
    flatten_content_blocks,
)

__all__ = [
    "CHATGPT_PLAN_TYPES",
    "CodexAppServerError",
    "CodexAppServerSession",
    "CodexProcessOpener",
    "CodexSubscriptionAuth",
    "CodexSubscriptionTokens",
]

CHATGPT_PLAN_TYPES = frozenset(
    {
        "free",
        "go",
        "plus",
        "pro",
        "prolite",
        "team",
        "self_serve_business_prolite",
        "self_serve_business_usage_based",
        "business",
        "ent26",
        "enterprise_cbp_automation",
        "enterprise_cbp_usage_based",
        "enterprise",
        "edu",
        "edu_plus",
        "edu_pro",
        "unknown",
    }
)

_SANDBOX_WORKSPACE = PurePosixPath("/workspace")
_DEFAULT_LAUNCH_ARGV = ("codex", "app-server", "--stdio", "--strict-config")
_DEFAULT_MCP_RELAY = PurePosixPath("/runtime/bin/alphaapollo-mcp-relay")
_DEFAULT_CODEX_HOME = PurePosixPath("/home/agent/.codex")
_DEFAULT_MODEL_PROXY_URL = "http://127.0.0.1:8787/v1"
_EXPECTED_BWRAP_CONFIG_WARNING = (
    "Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package "
    "manager. See the sandbox prerequisites: "
    "https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex "
    "will use the bundled bubblewrap in the meantime."
)
_MAX_PROTOCOL_TIMESTAMP_MS = (1 << 63) - 1
_MAX_USER_INPUT_TEXT_CHARS = 1 << 20
# ManagedCliProcess and the reviewed Responses proxy each accept at most 8 MiB.
# App Server echoes user input in item notifications and adds the fixed tools to
# provider requests, so retain 2 MiB for those envelopes instead of admitting
# content that can only fail after launch.
_MAX_CODEX_INITIAL_TURN_INPUT_BYTES = 6 * 1024 * 1024
_MODEL_PROVIDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_SCHEMA_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
)
_INITIALIZE_RESULT_KEYS = frozenset({"codexHome", "platformFamily", "platformOs", "userAgent"})
_ALLOWED_ITEM_TYPES = frozenset({"userMessage", "agentMessage", "reasoning", "mcpToolCall"})
_BUILTIN_ITEM_TYPES = frozenset(
    {
        "commandExecution",
        "fileChange",
        "webSearch",
        "imageView",
        "imageGeneration",
        "dynamicToolCall",
        "functionCallOutput",
    }
)
_ITEM_DELTA_TYPES = {
    "item/agentMessage/delta": "agentMessage",
    "item/reasoning/summaryPartAdded": "reasoning",
    "item/reasoning/summaryTextDelta": "reasoning",
    "item/reasoning/textDelta": "reasoning",
    "item/mcpToolCall/progress": "mcpToolCall",
}
_TURN_NOTIFICATION_METHODS = frozenset(
    {
        "account/rateLimits/updated",
        "error",
        "turn/started",
        "turn/completed",
        "item/started",
        "item/completed",
        "thread/tokenUsage/updated",
        "remoteControl/status/changed",
        "mcpServer/startupStatus/updated",
        "warning",
        *_ITEM_DELTA_TYPES,
    }
)
_RATE_LIMIT_SNAPSHOT_KEYS = frozenset(
    {
        "limitId",
        "limitName",
        "primary",
        "secondary",
        "credits",
        "individualLimit",
        "spendControlReached",
        "planType",
        "rateLimitReachedType",
    }
)
_TURN_ERROR_KEYS = frozenset({"message", "codexErrorInfo", "additionalDetails", "misalignment"})
_SIMPLE_CODEX_ERROR_INFO = frozenset(
    {
        "contextWindowExceeded",
        "sessionBudgetExceeded",
        "usageLimitExceeded",
        "rateLimitExceeded",
        "serverOverloaded",
        "cyberPolicy",
        "misalignmentPolicyViolation",
        "internalServerError",
        "unauthorized",
        "badRequest",
        "threadRollbackFailed",
        "sandboxError",
        "other",
    }
)
_HTTP_CODEX_ERROR_INFO = frozenset(
    {
        "httpConnectionFailed",
        "responseStreamConnectionFailed",
        "responseStreamDisconnected",
        "responseTooManyFailedAttempts",
    }
)
_TERMINAL_ERROR_FOLLOWUP_METHODS = frozenset({"turn/completed", "warning"})
_TYPED_PROCESS_INTERRUPTION_REASONS = frozenset({"cancelled", "timeout"})


class CodexAppServerError(RuntimeError):
    """The reviewed Codex process or its app-server protocol failed closed."""


class _CodexAppServerInterrupted(CodexAppServerError):
    """The shared process owner interrupted this app-server invocation."""

    def __init__(self, termination_reason: str, message: str) -> None:
        if termination_reason not in _TYPED_PROCESS_INTERRUPTION_REASONS:
            raise ValueError("app-server interruption must be cancellation or timeout")
        super().__init__(message)
        self.termination_reason = termination_reason


class CodexProcessOpener(Protocol):
    """The interactive launch seam implemented by ``BubblewrapCliRunner.open``."""

    def __call__(
        self,
        argv: Sequence[str],
        *,
        workspace: Path,
        timeout_s: float,
        env: Mapping[str, str] | None,
        cancel: threading.Event | None = None,
    ) -> ManagedCliProcess: ...


@dataclass(frozen=True, slots=True, repr=False)
class CodexSubscriptionTokens:
    """Task-local App Server auth markers, never real ChatGPT credentials."""

    access_token: str
    account_id: str
    plan_type: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("access_token", self.access_token),
            ("account_id", self.account_id),
        ):
            if (
                not isinstance(value, str)
                or not value.strip()
                or any(character in value for character in "\r\n\0")
            ):
                raise ValueError(f"subscription {name} must be non-empty and line-safe")
        if len(self.access_token.split(".")) != 3 or any(
            not part for part in self.access_token.split(".")
        ):
            raise ValueError("subscription access_token must be JWT-shaped")
        if self.plan_type is not None and (
            not isinstance(self.plan_type, str)
            or self.plan_type not in CHATGPT_PLAN_TYPES
            or any(character in self.plan_type for character in "\r\n\0")
        ):
            raise ValueError("subscription plan_type is unsupported by the reviewed protocol")


class CodexSubscriptionAuth(Protocol):
    """Host-owned source of task-local tokens used by ``chatgptAuthTokens``."""

    def login_tokens(self) -> CodexSubscriptionTokens: ...

    def refresh_tokens(
        self,
        *,
        reason: str,
        previous_account_id: str,
    ) -> CodexSubscriptionTokens: ...


@dataclass(frozen=True, slots=True)
class _EnvironmentCapability:
    descriptor_path: Path
    socket_path: Path
    public_socket_path: Path
    episode_id: str
    schema_sha256: str
    tools: tuple[dict[str, Any], ...]


def _interrupted_provider_metadata(
    capability: _EnvironmentCapability,
    *,
    auth_mode: str,
    termination_reason: str,
    timeout_s: float,
    thread_id: str | None = None,
    turn_id: str | None = None,
    app_server_initialized: bool = False,
    mcp_ready: bool = False,
    partial_stream: bool = False,
    user_agent: str | None = None,
    cli_version: str | None = None,
    warning_notifications: int = 0,
    retry_error_notifications: int = 0,
) -> dict[str, Any]:
    """Record only interruption facts observed before the process stopped."""

    if termination_reason not in _TYPED_PROCESS_INTERRUPTION_REASONS:
        raise ValueError("app-server interruption must be cancellation or timeout")
    if (
        isinstance(warning_notifications, bool)
        or not isinstance(warning_notifications, int)
        or warning_notifications < 0
    ):
        raise ValueError("warning notification count must be a non-negative integer")
    if (
        isinstance(retry_error_notifications, bool)
        or not isinstance(retry_error_notifications, int)
        or retry_error_notifications < 0
    ):
        raise ValueError("retry error notification count must be a non-negative integer")

    metadata: dict[str, Any] = {
        "protocol": "codex_app_server_v2",
        "auth_mode": auth_mode,
        "thread_id": thread_id,
        "turn_id": turn_id,
        "episode_id": capability.episode_id,
        "mcp_schema_sha256": capability.schema_sha256,
        "turn_status": termination_reason,
        "partial_stream": partial_stream,
        "app_server_initialized": app_server_initialized,
        "mcp_ready": mcp_ready,
        "warning_notifications": warning_notifications,
        "retry_error_notifications": retry_error_notifications,
    }
    if auth_mode == "subscription":
        metadata["codex_auth_protocol"] = "chatgptAuthTokens"
    if termination_reason == "cancelled":
        metadata["cancelled_by_runtime"] = True
    else:
        metadata["timeout_s"] = timeout_s
    if user_agent is not None:
        metadata["user_agent"] = user_agent
    if cli_version is not None:
        metadata["cli_version"] = cli_version
    return metadata


def _initial_observation_turn_input(
    observation: Any,
    *,
    prompt: str,
) -> tuple[tuple[dict[str, str], ...], str]:
    """Project canonical rich content onto app-server-native turn input.

    Inline data URLs are the only image transport accepted here. In particular,
    a host artifact path must never cross into the Bubblewrap-visible request.
    The shared MCP projection owns media validation and aggregate size bounds.
    """

    blocks = mcp_content_blocks(observation)
    initial_prompt = prompt
    turn_input: list[dict[str, str]] = []
    first = blocks[0]
    if first["type"] == "text" and first["text"].strip():
        initial_prompt = first["text"]
    else:
        # Match Pi's attachment contract: an image-first observation retains
        # the task prompt as the text that starts the model turn.
        turn_input.append({"type": "text", "text": prompt})
    for block in blocks:
        if block["type"] == "text":
            turn_input.append({"type": "text", "text": block["text"]})
        else:
            turn_input.append(
                {
                    "type": "image",
                    "url": f"data:{block['mimeType']};base64,{block['data']}",
                }
            )
    text_chars = sum(len(item["text"]) for item in turn_input if item["type"] == "text")
    if text_chars > _MAX_USER_INPUT_TEXT_CHARS:
        raise ValueError("Codex initial observation exceeds the app-server text limit")
    encoded_bytes = 0
    try:
        for chunk in json.JSONEncoder(
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).iterencode(turn_input):
            encoded_bytes += len(chunk.encode("utf-8"))
            if encoded_bytes > _MAX_CODEX_INITIAL_TURN_INPUT_BYTES:
                raise ValueError("Codex initial observation exceeds the app-server JSONL limit")
    except UnicodeEncodeError as exc:
        raise ValueError("Codex initial observation must be valid UTF-8") from exc
    return tuple(turn_input), initial_prompt


class CodexAppServerSession:
    """Run one strict app-server turn against one Runtime-owned Environment."""

    def __init__(
        self,
        *,
        auth_mode: str,
        model: str,
        expected_version: str,
        expected_user_agent: str,
        reasoning_effort: str = "low",
        launch_argv: Sequence[str] = _DEFAULT_LAUNCH_ARGV,
        model_proxy_url: str = _DEFAULT_MODEL_PROXY_URL,
        model_provider: str = "alphaapollo",
        mcp_relay: PurePosixPath | str = _DEFAULT_MCP_RELAY,
        expected_codex_home: PurePosixPath | str = _DEFAULT_CODEX_HOME,
        timeout_s: float = 600.0,
        subscription_auth: CodexSubscriptionAuth | None = None,
        process_opener: CodexProcessOpener = open_cli_process,
    ) -> None:
        if not isinstance(auth_mode, str) or auth_mode not in {"api_key", "subscription"}:
            raise ValueError("auth_mode must be exactly 'api_key' or 'subscription'")
        if auth_mode == "api_key" and subscription_auth is not None:
            raise ValueError("api_key auth_mode cannot configure subscription auth")
        if auth_mode == "subscription" and (
            subscription_auth is None
            or not callable(getattr(subscription_auth, "login_tokens", None))
            or not callable(getattr(subscription_auth, "refresh_tokens", None))
        ):
            raise TypeError("subscription auth_mode requires a CodexSubscriptionAuth source")
        self._model = _non_empty_text(model, "model")
        self._expected_version = _non_empty_text(expected_version, "expected_version")
        self._expected_user_agent = _non_empty_text(expected_user_agent, "expected_user_agent")
        if reasoning_effort not in _REASONING_EFFORTS:
            raise ValueError(
                "reasoning_effort must be one of "
                f"{sorted(_REASONING_EFFORTS)}, got {reasoning_effort!r}"
            )
        if isinstance(launch_argv, (str, bytes)) or not isinstance(launch_argv, Sequence):
            raise TypeError("launch_argv must be a sequence of arguments")
        command = tuple(launch_argv)
        if not command or any(
            not isinstance(argument, str) or not argument or "\0" in argument
            for argument in command
        ):
            raise ValueError("launch_argv must contain non-empty arguments without null bytes")
        if _MODEL_PROVIDER_ID.fullmatch(model_provider) is None:
            raise ValueError("model_provider must be a simple non-empty identifier")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a positive finite number")
        if not callable(process_opener):
            raise TypeError("process_opener must be callable")
        self._launch_argv = command
        self._auth_mode = auth_mode
        self._subscription_auth = subscription_auth
        self._model_proxy_url = _loopback_http_url(model_proxy_url)
        self._model_provider = model_provider
        self._mcp_relay = _absolute_sandbox_path(mcp_relay, "mcp_relay")
        self._expected_codex_home = _absolute_sandbox_path(
            expected_codex_home, "expected_codex_home"
        )
        self._reasoning_effort = reasoning_effort
        self._timeout_s = float(timeout_s)
        self._process_opener = process_opener
        self._capability: _EnvironmentCapability | None = None
        self._process: ManagedCliProcess | None = None
        self._initial_turn_input: tuple[dict[str, str], ...] | None = None
        self._initial_prompt: str | None = None
        self._closed = False
        self._ran = False
        self._lock = threading.RLock()

    def argv(self) -> list[str]:
        """Return the immutable, composition-owned launch command."""

        return list(self._launch_argv)

    def bind_environment_capability(
        self,
        *,
        descriptor_path: Path,
        socket_path: Path,
        public_socket_path: Path,
        episode_id: str,
        schema_sha256: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> None:
        """Bind and verify the sole per-Episode MCP capability before launch."""

        capability = _validate_environment_capability(
            descriptor_path=descriptor_path,
            socket_path=socket_path,
            public_socket_path=public_socket_path,
            episode_id=episode_id,
            schema_sha256=schema_sha256,
            tools=tools,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("CodexAppServerSession is closed")
            if self._ran:
                raise RuntimeError("Codex app-server capability cannot be bound after run")
            if self._capability is not None:
                raise RuntimeError("Codex app-server capability is already bound")
            self._capability = capability

    def prepare_initial_observation(
        self,
        observation: Any,
        *,
        prompt: str,
        workspace: Path,
    ) -> str:
        """Bind rich Environment content to this Episode's first app-server turn."""

        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not isinstance(workspace, Path):
            raise TypeError("workspace must be a Path")
        with self._lock:
            if self._closed:
                raise RuntimeError("CodexAppServerSession is closed")
            if self._ran:
                raise RuntimeError("initial observation cannot be prepared after run")
            capability = self._capability
            if capability is None:
                raise RuntimeError(
                    "Codex app-server requires a bound Environment capability before "
                    "preparing its initial observation"
                )
            if capability.descriptor_path.parent.absolute() != workspace.absolute():
                raise ValueError(
                    "initial observation workspace must own the task-socket descriptor"
                )
            if self._initial_turn_input is not None:
                raise RuntimeError(
                    "CodexAppServerSession already has a pending initial observation"
                )
            turn_input, initial_prompt = _initial_observation_turn_input(
                observation,
                prompt=prompt,
            )
            self._initial_turn_input = turn_input
            self._initial_prompt = initial_prompt
        return initial_prompt

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        """Drive initialize, thread/start, and one turn/start to completion."""

        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        if not isinstance(workspace, Path):
            raise TypeError("workspace must be a Path")
        if not workspace.is_dir():
            raise ValueError("workspace must be an existing directory")
        if cancel is not None and not isinstance(cancel, threading.Event):
            raise TypeError("cancel must be a threading.Event")
        expected_tools = _evaluation_tool_ids()
        if tuple(task.tools) != expected_tools:
            raise ValueError(
                "Codex app-server tasks must grant exactly the robotics evaluation tools "
                f"in canonical order: {list(expected_tools)}"
            )
        if task.model is not None and task.model != self._model:
            raise ValueError("AgentTask.model must match the fixed Codex app-server model")

        with self._lock:
            if self._closed:
                raise RuntimeError("CodexAppServerSession is closed")
            if self._ran:
                raise RuntimeError("CodexAppServerSession can run only one Episode")
            capability = self._capability
            if capability is None:
                raise RuntimeError(
                    "Codex app-server requires a bound Environment capability before run"
                )
            if capability.descriptor_path.parent.absolute() != workspace.absolute():
                raise ValueError("task-socket descriptor must belong to the task workspace")
            if self._initial_prompt is not None and task.prompt != self._initial_prompt:
                raise ValueError("AgentTask.prompt does not match the prepared initial observation")
            turn_input = self._initial_turn_input
            if turn_input is None:
                turn_input = ({"type": "text", "text": task.prompt},)
            self._ran = True
            # One session runs one Episode. Relinquish the potentially large
            # inline frames here so cancellation or launch failure cannot leave
            # a second retained copy on the reusable session object.
            self._initial_turn_input = None
            self._initial_prompt = None

        if cancel is not None and cancel.is_set():
            return ExternalRunOutcome(
                final_text="",
                termination_reason="cancelled",
                provider_metadata=_interrupted_provider_metadata(
                    capability,
                    auth_mode=self._auth_mode,
                    termination_reason="cancelled",
                    timeout_s=self._timeout_s,
                ),
            )
        try:
            process = self._process_opener(
                self._launch_argv,
                workspace=workspace,
                timeout_s=self._timeout_s,
                env={},
                cancel=cancel,
            )
        except CliProcessLaunchCancelled:
            return ExternalRunOutcome(
                final_text="",
                termination_reason="cancelled",
                provider_metadata=_interrupted_provider_metadata(
                    capability,
                    auth_mode=self._auth_mode,
                    termination_reason="cancelled",
                    timeout_s=self._timeout_s,
                ),
            )
        try:
            _require_managed_process_surface(process)
        except BaseException:
            close = getattr(process, "close", None)
            if callable(close):
                close()
            raise
        with self._lock:
            if self._closed:
                process.close()
                raise RuntimeError("CodexAppServerSession closed while its process started")
            self._process = process
        driver = _AppServerDriver(
            process,
            task=task,
            turn_input=turn_input,
            capability=capability,
            auth_mode=self._auth_mode,
            subscription_auth=self._subscription_auth,
            model=self._model,
            model_provider=self._model_provider,
            model_proxy_url=self._model_proxy_url,
            mcp_relay=self._mcp_relay,
            reasoning_effort=self._reasoning_effort,
            expected_version=self._expected_version,
            expected_user_agent=self._expected_user_agent,
            expected_codex_home=self._expected_codex_home,
            timeout_s=self._timeout_s,
        )
        primary_error: BaseException | None = None
        try:
            return driver.run()
        except BaseException as exc:  # noqa: BLE001 - preserve protocol failure over cleanup
            primary_error = exc
            raise
        finally:
            self._finish_process(process, primary_error=primary_error)

    def close(self) -> None:
        """Idempotently stop and reap the process through ``ManagedCliProcess``."""

        with self._lock:
            self._closed = True
            self._initial_turn_input = None
            self._initial_prompt = None
            process = self._process
        if process is not None:
            process.close()

    def _finish_process(
        self,
        process: ManagedCliProcess,
        *,
        primary_error: BaseException | None,
    ) -> None:
        cleanup_error: BaseException | None = None
        try:
            process.close()
            if process.cleanup_incomplete:
                cleanup_error = CodexAppServerError(
                    "Codex app-server process cleanup did not complete"
                )
        except BaseException as exc:  # noqa: BLE001 - never skip fail-closed cleanup
            cleanup_error = exc
        finally:
            with self._lock:
                if self._process is process:
                    self._process = None
        if cleanup_error is None:
            return
        if primary_error is not None:
            _add_exception_note(
                primary_error,
                f"Codex app-server cleanup also failed: {cleanup_error}",
            )
            return
        raise cleanup_error


class _AppServerDriver:
    """One explicit app-server lifecycle with correlated protocol state."""

    def __init__(
        self,
        process: ManagedCliProcess,
        *,
        task: AgentTask,
        turn_input: Sequence[Mapping[str, str]],
        capability: _EnvironmentCapability,
        auth_mode: str,
        subscription_auth: CodexSubscriptionAuth | None,
        model: str,
        model_provider: str,
        model_proxy_url: str,
        mcp_relay: PurePosixPath,
        reasoning_effort: str,
        expected_version: str,
        expected_user_agent: str,
        expected_codex_home: PurePosixPath,
        timeout_s: float,
    ) -> None:
        self._process = process
        self._task = task
        self._turn_input = tuple(dict(item) for item in turn_input)
        self._capability = capability
        self._auth_mode = auth_mode
        self._subscription_auth = subscription_auth
        self._model = model
        self._model_provider = model_provider
        self._model_proxy_url = model_proxy_url
        self._mcp_relay = mcp_relay
        self._reasoning_effort = reasoning_effort
        self._expected_version = expected_version
        self._expected_user_agent = expected_user_agent
        self._expected_codex_home = expected_codex_home
        self._timeout_s = timeout_s
        self._next_request_id = 1
        self._thread_id: str | None = None
        self._turn_id: str | None = None
        self._active_items: dict[str, str] = {}
        self._completed_items: dict[str, Mapping[str, Any]] = {}
        self._last_terminal_agent_message_id: str | None = None
        self._events: list[ExternalEvent] = []
        self._final_text = ""
        self._token_usage: dict[str, Any] | None = None
        self._app_server_initialized = False
        self._validated_user_agent: str | None = None
        self._validated_cli_version: str | None = None
        self._mcp_startup_seen = False
        self._mcp_ready = False
        self._mcp_thread_id: str | None = None
        self._sandbox_config_warning_seen = False
        self._warning_notifications = 0
        self._retry_error_notifications = 0
        # rust-v0.151 emits this same validated TurnError again in the
        # authoritative failed turn/completed notification. Keep it only long
        # enough to correlate that terminal pair; never project it into output.
        self._terminal_turn_error: Mapping[str, Any] | None = None
        self._pending_warning_thread_id: str | None = None
        self._subscription_account_id: str | None = None
        self._subscription_refresh_count = 0

    def run(self) -> ExternalRunOutcome:
        try:
            initialize_id = self._send_request(
                "initialize",
                {
                    "clientInfo": {
                        "name": "alphaapollo",
                        "title": "AlphaApollo Robotics Evaluation",
                        "version": "1",
                    },
                    "capabilities": {
                        "experimentalApi": self._auth_mode == "subscription",
                        "requestAttestation": False,
                        "optOutNotificationMethods": ["thread/status/changed"],
                    },
                },
            )
            initialize = self._read_response(initialize_id)
            self._validate_initialize(initialize)
            self._send_notification("initialized")
            self._app_server_initialized = True
            if self._auth_mode == "subscription":
                self._authenticate_subscription()

            thread_id = self._start_thread()
            turn_id, completed_turn = self._start_and_drive_turn(thread_id)
            self._raise_if_process_interrupted("after completing the turn")
            usage = _normalized_usage(self._token_usage)
            return ExternalRunOutcome(
                final_text=self._final_text,
                events=tuple(self._events),
                termination_reason="final",
                usage=usage,
                provider_metadata={
                    "protocol": "codex_app_server_v2",
                    "auth_mode": self._auth_mode,
                    "user_agent": self._expected_user_agent,
                    "thread_id": thread_id,
                    "turn_id": turn_id,
                    "episode_id": self._capability.episode_id,
                    "mcp_schema_sha256": self._capability.schema_sha256,
                    "turn_status": completed_turn["status"],
                    "sandbox_config_warning_verified": self._sandbox_config_warning_seen,
                    "warning_notifications": self._warning_notifications,
                    "retry_error_notifications": self._retry_error_notifications,
                    **(
                        {
                            "codex_auth_protocol": "chatgptAuthTokens",
                            "subscription_refresh_count": self._subscription_refresh_count,
                        }
                        if self._auth_mode == "subscription"
                        else {}
                    ),
                },
            )
        except _CodexAppServerInterrupted as exc:
            # The interruption is typed only after cli.py, the process-group
            # owner, has made its verdict authoritative. A malformed message or
            # any other protocol error still escapes.
            return ExternalRunOutcome(
                final_text=self._final_text,
                events=tuple(self._events),
                termination_reason=exc.termination_reason,
                usage=_normalized_usage(self._token_usage),
                provider_metadata=_interrupted_provider_metadata(
                    self._capability,
                    auth_mode=self._auth_mode,
                    termination_reason=exc.termination_reason,
                    timeout_s=self._timeout_s,
                    thread_id=self._thread_id,
                    turn_id=self._turn_id,
                    app_server_initialized=self._app_server_initialized,
                    mcp_ready=self._mcp_ready,
                    partial_stream=True,
                    user_agent=self._validated_user_agent,
                    cli_version=self._validated_cli_version,
                    warning_notifications=self._warning_notifications,
                    retry_error_notifications=self._retry_error_notifications,
                ),
            )

    def _authenticate_subscription(self) -> None:
        auth = self._subscription_auth
        if auth is None:
            raise CodexAppServerError("subscription auth authority is unavailable")
        try:
            tokens = auth.login_tokens()
        except BaseException:  # noqa: BLE001 - redact host credential failures
            raise CodexAppServerError("subscription credential login failed") from None
        if not isinstance(tokens, CodexSubscriptionTokens):
            raise CodexAppServerError("subscription credential login returned invalid markers")
        self._subscription_account_id = tokens.account_id
        expected_plan_type = tokens.plan_type or "unknown"
        params: dict[str, Any] = {
            "type": "chatgptAuthTokens",
            "accessToken": tokens.access_token,
            "chatgptAccountId": tokens.account_id,
        }
        if tokens.plan_type is not None:
            params["chatgptPlanType"] = tokens.plan_type
        request_id = self._send_request("account/login/start", params)

        response_seen = False
        completed_seen = False
        updated_seen = False
        while not (response_seen and completed_seen and updated_seen):
            message = self._read_message()
            if _is_response(message):
                if response_seen:
                    raise CodexAppServerError("subscription login returned more than one response")
                result = self._response_result(message, request_id)
                if set(result) != {"type"} or result.get("type") != "chatgptAuthTokens":
                    raise CodexAppServerError("subscription login response changed auth mode")
                response_seen = True
                continue
            method, notification = _notification(message)
            if method == "warning":
                self._handle_warning(notification)
                continue
            if method == "configWarning":
                self._handle_sandbox_config_warning(notification)
                continue
            if method == "remoteControl/status/changed":
                self._handle_remote_control_status(notification)
                continue
            if method == "account/login/completed" and not completed_seen:
                if notification != {
                    "loginId": None,
                    "success": True,
                    "error": None,
                    "onboardingEntrypoint": None,
                }:
                    raise CodexAppServerError("subscription login did not complete successfully")
                completed_seen = True
                continue
            if method == "account/updated" and not updated_seen:
                if set(notification) != {"authMode", "planType"}:
                    raise CodexAppServerError("subscription account update has an invalid shape")
                if notification.get("authMode") != "chatgptAuthTokens":
                    raise CodexAppServerError("subscription account update changed auth mode")
                if notification.get("planType") != expected_plan_type:
                    raise CodexAppServerError("subscription account update changed plan identity")
                updated_seen = True
                continue
            raise CodexAppServerError(
                f"unexpected app-server notification during subscription login: {method!r}"
            )

    def _start_thread(self) -> str:
        sandbox_descriptor = _SANDBOX_WORKSPACE / self._capability.descriptor_path.name
        config = {
            "features": {"apps": False},
            "model_providers": {
                self._model_provider: {
                    "name": "AlphaApollo model proxy",
                    "base_url": self._model_proxy_url,
                    "wire_api": "responses",
                    "requires_openai_auth": self._auth_mode == "subscription",
                    "supports_websockets": False,
                    "supports_standalone_web_search": False,
                    "request_max_retries": 0,
                    "stream_max_retries": 0,
                }
            },
            "mcp_servers": {
                BRIDGE_SERVER_NAME: {
                    "command": str(self._mcp_relay),
                    "args": [
                        "mcp-stdio",
                        "--descriptor",
                        str(sandbox_descriptor),
                        "--episode-id",
                        self._capability.episode_id,
                    ],
                    "enabled_tools": list(_evaluation_tool_ids()),
                    "required": True,
                }
            },
        }
        request_id = self._send_request(
            "thread/start",
            {
                "model": self._model,
                "modelProvider": self._model_provider,
                "cwd": str(_SANDBOX_WORKSPACE),
                "approvalPolicy": "never",
                "developerInstructions": self._task.system,
                "ephemeral": True,
                "experimentalRawEvents": False,
                "allowProviderModelFallback": False,
                "config": config,
            },
        )
        response: Mapping[str, Any] | None = None
        announced_id: str | None = None
        while (
            response is None
            or announced_id is None
            or not self._mcp_ready
            or not self._sandbox_config_warning_seen
        ):
            message = self._read_message()
            if _is_response(message):
                if response is not None:
                    raise CodexAppServerError("thread/start returned more than one response")
                response = self._response_result(message, request_id)
                thread = _required_mapping(response, "thread", "thread/start response")
                self._validate_thread_identity(thread)
                if response.get("model") != self._model:
                    raise CodexAppServerError("thread/start response changed the fixed model")
                if response.get("modelProvider") != self._model_provider:
                    raise CodexAppServerError(
                        "thread/start response changed the fixed model provider"
                    )
                thread_id = _required_text(thread, "id", "thread/start response thread")
                if announced_id is not None and announced_id != thread_id:
                    raise CodexAppServerError(
                        "thread/started id does not match thread/start response"
                    )
            else:
                method, params = _notification(message)
                if method == "warning":
                    expected_thread_id = announced_id
                    if expected_thread_id is None and response is not None:
                        expected_thread_id = _nested_identifier(
                            response, "thread", "thread/start response"
                        )
                    self._handle_warning(params, expected_thread_id=expected_thread_id)
                    continue
                if method == "configWarning":
                    self._handle_sandbox_config_warning(params)
                    continue
                if method == "remoteControl/status/changed":
                    self._handle_remote_control_status(params)
                    continue
                if method == "mcpServer/startupStatus/updated":
                    self._handle_mcp_startup_status(params)
                    continue
                if method != "thread/started" or announced_id is not None:
                    raise CodexAppServerError(
                        f"unexpected app-server notification during thread/start: {method!r}"
                    )
                announced_thread = _required_mapping(params, "thread", "thread/started")
                self._validate_thread_identity(announced_thread)
                announced_id = _required_text(announced_thread, "id", "thread/started thread")
                if response is not None:
                    thread_id = _nested_identifier(response, "thread", "thread/start response")
                    if announced_id != thread_id:
                        raise CodexAppServerError(
                            "thread/started id does not match thread/start response"
                        )
        self._thread_id = announced_id
        if (
            self._pending_warning_thread_id is not None
            and self._pending_warning_thread_id != announced_id
        ):
            raise CodexAppServerError("app-server warning referred to another thread")
        self._pending_warning_thread_id = None
        if self._mcp_thread_id is not None and self._mcp_thread_id != announced_id:
            raise CodexAppServerError("MCP startup status referred to another thread")
        return announced_id

    def _start_and_drive_turn(self, thread_id: str) -> tuple[str, Mapping[str, Any]]:
        turn_input, self._turn_input = [dict(item) for item in self._turn_input], ()
        request_id = self._send_request(
            "turn/start",
            {
                "threadId": thread_id,
                "input": turn_input,
                "model": self._model,
                "effort": self._reasoning_effort,
                "cwd": str(_SANDBOX_WORKSPACE),
                "approvalPolicy": "never",
                "sandboxPolicy": {
                    "type": "externalSandbox",
                    "networkAccess": "restricted",
                },
            },
        )
        response: Mapping[str, Any] | None = None
        announced_id: str | None = None
        settings_updated_seen = False
        while response is None or announced_id is None:
            message = self._read_message()
            if _is_response(message):
                if response is not None:
                    raise CodexAppServerError("turn/start returned more than one response")
                response = self._response_result(message, request_id)
                turn = _required_mapping(response, "turn", "turn/start response")
                turn_id = _required_text(turn, "id", "turn/start response turn")
                if turn.get("status") != "inProgress":
                    raise CodexAppServerError("turn/start did not return an in-progress turn")
                if announced_id is not None and announced_id != turn_id:
                    raise CodexAppServerError("turn/started id does not match turn/start response")
            else:
                method, params = _notification(message)
                if (
                    self._terminal_turn_error is not None
                    and method not in _TERMINAL_ERROR_FOLLOWUP_METHODS
                ):
                    raise CodexAppServerError(
                        "Codex emitted a notification after a terminal turn error"
                    )
                if method == "warning":
                    self._handle_warning(params)
                elif method == "remoteControl/status/changed":
                    self._handle_remote_control_status(params)
                elif method == "mcpServer/startupStatus/updated":
                    self._handle_mcp_startup_status(params, turn_request_sent=True)
                elif (
                    self._auth_mode == "subscription"
                    and method == "thread/settings/updated"
                    and announced_id is None
                    and not settings_updated_seen
                ):
                    self._handle_thread_settings_updated(params)
                    settings_updated_seen = True
                elif method == "turn/started" and announced_id is None:
                    self._require_thread(params)
                    turn = _required_mapping(params, "turn", "turn/started")
                    announced_id = _required_text(turn, "id", "turn/started turn")
                    if turn.get("status") != "inProgress":
                        raise CodexAppServerError("turn/started did not announce an active turn")
                    self._turn_id = announced_id
                    if response is not None:
                        response_turn = _required_mapping(response, "turn", "turn/start response")
                        if announced_id != response_turn.get("id"):
                            raise CodexAppServerError(
                                "turn/started id does not match turn/start response"
                            )
                elif announced_id is not None and method in _TURN_NOTIFICATION_METHODS:
                    completed = self._handle_turn_notification(method, params)
                    if completed is not None:
                        raise CodexAppServerError(
                            "turn/completed arrived before the turn/start response"
                        )
                else:
                    raise CodexAppServerError(
                        f"unexpected app-server notification during turn/start: {method!r}"
                    )
        self._turn_id = announced_id
        while True:
            message = self._read_message()
            if _is_response(message):
                raise CodexAppServerError("unexpected app-server response after turn/start")
            method, params = _notification(message)
            if method not in _TURN_NOTIFICATION_METHODS:
                raise CodexAppServerError(f"unknown app-server notification method {method!r}")
            completed = self._handle_turn_notification(method, params)
            if completed is not None:
                return announced_id, completed

    def _handle_turn_notification(
        self, method: str, params: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        if self._terminal_turn_error is not None and method not in _TERMINAL_ERROR_FOLLOWUP_METHODS:
            raise CodexAppServerError("Codex emitted a notification after a terminal turn error")
        if method == "turn/started":
            raise CodexAppServerError("turn/started was emitted more than once")
        if method == "error":
            self._handle_error_notification(params)
            return None
        if method == "warning":
            self._handle_warning(params)
            return None
        if method == "item/started":
            self._handle_item_started(params)
            return None
        if method == "item/completed":
            self._handle_item_completed(params)
            return None
        if method in _ITEM_DELTA_TYPES:
            self._handle_item_delta(method, params)
            return None
        if method == "account/rateLimits/updated":
            if set(params) != {"rateLimits"}:
                raise CodexAppServerError("Codex rate-limit notification has an invalid shape")
            snapshot = _required_mapping(params, "rateLimits", method)
            if set(snapshot) != _RATE_LIMIT_SNAPSHOT_KEYS:
                raise CodexAppServerError("Codex rate-limit snapshot has an invalid shape")
            return None
        if method == "thread/tokenUsage/updated":
            self._require_turn(params)
            usage = _required_mapping(params, "tokenUsage", method)
            _normalized_usage(dict(usage))
            self._token_usage = copy.deepcopy(dict(usage))
            return None
        if method == "remoteControl/status/changed":
            self._handle_remote_control_status(params)
            return None
        if method == "mcpServer/startupStatus/updated":
            self._handle_mcp_startup_status(params, turn_request_sent=True)
            return None
        if method == "turn/completed":
            return self._handle_turn_completed(params)
        raise CodexAppServerError(f"unknown app-server notification method {method!r}")

    def _handle_error_notification(self, params: Mapping[str, Any]) -> None:
        if set(params) != {"error", "willRetry", "threadId", "turnId"}:
            raise CodexAppServerError("Codex error notification has an invalid shape")
        self._require_turn(params)
        will_retry = params.get("willRetry")
        if type(will_retry) is not bool:
            raise CodexAppServerError("Codex error notification has an invalid retry marker")
        error = _required_mapping(params, "error", "error notification")
        self._validate_turn_error(error)
        if will_retry:
            self._retry_error_notifications += 1
            return
        self._terminal_turn_error = copy.deepcopy(dict(error))

    def _validate_turn_error(self, error: Mapping[str, Any]) -> None:
        if set(error) != _TURN_ERROR_KEYS:
            raise CodexAppServerError("Codex turn error has an invalid shape")
        if not isinstance(error.get("message"), str):
            raise CodexAppServerError("Codex turn error has an invalid message")
        additional_details = error.get("additionalDetails")
        if additional_details is not None and not isinstance(additional_details, str):
            raise CodexAppServerError("Codex turn error has invalid additional details")
        self._validate_codex_error_info(error.get("codexErrorInfo"))
        self._validate_misalignment_error_details(error.get("misalignment"))

    def _validate_codex_error_info(self, error_info: object) -> None:
        if error_info is None:
            return
        if isinstance(error_info, str):
            if error_info in _SIMPLE_CODEX_ERROR_INFO:
                return
            raise CodexAppServerError("Codex turn error has invalid codexErrorInfo")
        if not isinstance(error_info, Mapping) or len(error_info) != 1:
            raise CodexAppServerError("Codex turn error has invalid codexErrorInfo")
        variant, details = next(iter(error_info.items()))
        if variant in _HTTP_CODEX_ERROR_INFO:
            if not isinstance(details, Mapping) or set(details) != {"httpStatusCode"}:
                raise CodexAppServerError("Codex turn error has invalid codexErrorInfo")
            status_code = details.get("httpStatusCode")
            if status_code is not None and (
                isinstance(status_code, bool)
                or not isinstance(status_code, int)
                or not 0 <= status_code <= 65_535
            ):
                raise CodexAppServerError("Codex turn error has invalid codexErrorInfo")
            return
        if variant == "activeTurnNotSteerable":
            if (
                not isinstance(details, Mapping)
                or set(details) != {"turnKind"}
                or not isinstance(details.get("turnKind"), str)
                or details.get("turnKind") not in {"review", "compact"}
            ):
                raise CodexAppServerError("Codex turn error has invalid codexErrorInfo")
            return
        raise CodexAppServerError("Codex turn error has invalid codexErrorInfo")

    def _validate_misalignment_error_details(self, details: object) -> None:
        if details is None:
            return
        if not isinstance(details, Mapping) or set(details) != {
            "errorType",
            "detailedExplanation",
            "steer",
        }:
            raise CodexAppServerError("Codex turn error has invalid misalignment details")
        for field in ("errorType", "detailedExplanation"):
            value = details.get(field)
            if value is not None and not isinstance(value, str):
                raise CodexAppServerError("Codex turn error has invalid misalignment details")
        steer = details.get("steer")
        if steer is None:
            return
        if (
            not isinstance(steer, Mapping)
            or set(steer) != {"message"}
            or not isinstance(steer.get("message"), str)
        ):
            raise CodexAppServerError("Codex turn error has invalid misalignment details")

    def _handle_remote_control_status(self, params: Mapping[str, Any]) -> None:
        if params.get("status") != "disabled" or params.get("environmentId") is not None:
            raise CodexAppServerError("Codex app-server remote control must remain disabled")
        _required_text(params, "installationId", "remoteControl/status/changed")
        _required_text(params, "serverName", "remoteControl/status/changed")

    def _handle_thread_settings_updated(self, params: Mapping[str, Any]) -> None:
        if set(params) != {"threadId", "threadSettings"}:
            raise CodexAppServerError("Codex thread settings update has an invalid shape")
        self._require_thread(params)
        settings = _required_mapping(params, "threadSettings", "thread/settings/updated")
        expected = {
            "cwd": str(_SANDBOX_WORKSPACE),
            "approvalPolicy": "never",
            "approvalsReviewer": "user",
            "sandboxPolicy": {
                "type": "externalSandbox",
                "networkAccess": "restricted",
            },
            "activePermissionProfile": None,
            "model": self._model,
            "modelProvider": self._model_provider,
            "serviceTier": None,
            "effort": self._reasoning_effort,
            "summary": None,
            "collaborationMode": {
                "mode": "default",
                "settings": {
                    "model": self._model,
                    "reasoning_effort": self._reasoning_effort,
                    "developer_instructions": None,
                },
            },
            "multiAgentMode": "explicitRequestOnly",
            "personality": "pragmatic",
        }
        if not _json_exact_equal(dict(settings), expected):
            raise CodexAppServerError("Codex thread settings changed the fixed execution profile")

    def _handle_sandbox_config_warning(self, params: Mapping[str, Any]) -> None:
        if self._sandbox_config_warning_seen:
            raise CodexAppServerError("Codex emitted the sandbox config warning more than once")
        if set(params) != {"summary", "details"}:
            raise CodexAppServerError("Codex sandbox config warning has an invalid shape")
        if (
            params.get("summary") != _EXPECTED_BWRAP_CONFIG_WARNING
            or params.get("details") is not None
        ):
            raise CodexAppServerError("Codex emitted an unexpected sandbox config warning")
        self._sandbox_config_warning_seen = True

    def _handle_warning(
        self,
        params: Mapping[str, Any],
        *,
        expected_thread_id: str | None = None,
    ) -> None:
        if set(params) not in ({"message"}, {"message", "threadId"}):
            raise CodexAppServerError("Codex warning notification has an invalid shape")
        message = params.get("message")
        if not isinstance(message, str) or not message.strip() or "\0" in message:
            raise CodexAppServerError("Codex warning notification has an invalid message")
        thread_id = params.get("threadId")
        if thread_id is not None:
            if not isinstance(thread_id, str) or not thread_id:
                raise CodexAppServerError("Codex warning notification has an invalid thread id")
            bound_thread_id = expected_thread_id or self._thread_id
            if bound_thread_id is not None:
                if thread_id != bound_thread_id:
                    raise CodexAppServerError("app-server warning referred to another thread")
            elif self._pending_warning_thread_id is None:
                self._pending_warning_thread_id = thread_id
            elif thread_id != self._pending_warning_thread_id:
                raise CodexAppServerError("app-server warning changed its pending thread id")
        self._warning_notifications += 1

    def _handle_mcp_startup_status(
        self,
        params: Mapping[str, Any],
        *,
        turn_request_sent: bool = False,
    ) -> None:
        if _required_text(params, "name", "mcpServer/startupStatus/updated") != (
            BRIDGE_SERVER_NAME
        ):
            raise CodexAppServerError("Codex started an undeclared MCP server")
        thread_id = params.get("threadId")
        if thread_id is not None and (not isinstance(thread_id, str) or not thread_id):
            raise CodexAppServerError("MCP startup status has an invalid thread id")
        if isinstance(thread_id, str):
            if self._thread_id is not None and thread_id != self._thread_id:
                raise CodexAppServerError("MCP startup status referred to another thread")
            if self._mcp_thread_id is not None and thread_id != self._mcp_thread_id:
                raise CodexAppServerError("MCP startup status changed its thread id")
            self._mcp_thread_id = thread_id
        status = _required_text(params, "status", "mcpServer/startupStatus/updated")
        if status not in {"starting", "ready"}:
            raise CodexAppServerError(f"AlphaApollo MCP server startup {status}")
        if turn_request_sent and status == "starting":
            raise CodexAppServerError("AlphaApollo MCP server was not ready before turn/start")
        if params.get("error") is not None or params.get("failureReason") is not None:
            raise CodexAppServerError("AlphaApollo MCP startup reported an error")
        if status == "starting" and self._mcp_ready:
            raise CodexAppServerError("AlphaApollo MCP server regressed after becoming ready")
        self._mcp_startup_seen = True
        if status == "ready":
            self._mcp_ready = True

    def _validate_thread_identity(self, thread: Mapping[str, Any]) -> None:
        if thread.get("cliVersion") != self._expected_version:
            raise CodexAppServerError("Codex thread cliVersion does not match its manifest")
        if thread.get("modelProvider") != self._model_provider:
            raise CodexAppServerError("Codex thread changed the fixed model provider")
        if thread.get("cwd") != str(_SANDBOX_WORKSPACE):
            raise CodexAppServerError("Codex thread did not use the isolated workspace")
        if thread.get("ephemeral") is not True:
            raise CodexAppServerError("Codex thread is not ephemeral")
        cli_version = thread.get("cliVersion")
        assert isinstance(cli_version, str)
        self._validated_cli_version = cli_version

    def _handle_item_started(self, params: Mapping[str, Any]) -> None:
        self._require_turn(params)
        item = _required_mapping(params, "item", "item/started")
        item_id, item_type = self._validate_item(item, completed=False)
        if item_id in self._active_items or item_id in self._completed_items:
            raise CodexAppServerError(f"app-server item {item_id!r} started more than once")
        self._active_items[item_id] = item_type

    def _handle_item_completed(self, params: Mapping[str, Any]) -> None:
        self._require_turn(params)
        item = _required_mapping(params, "item", "item/completed")
        item_id, item_type = self._validate_item(item, completed=True)
        if self._active_items.get(item_id) != item_type:
            raise CodexAppServerError(
                f"app-server item {item_id!r} completed without its matching start"
            )
        del self._active_items[item_id]
        self._completed_items[item_id] = copy.deepcopy(dict(item))
        if item_type == "agentMessage":
            text = _required_text(item, "text", "completed agentMessage")
            phase = item.get("phase")
            if phase not in (None, "commentary", "final_answer"):
                raise CodexAppServerError("completed agentMessage has an invalid phase")
            if text:
                self._events.append(ExternalEvent(kind="message", content=text, raw=item))
                self._final_text = text
            if phase != "commentary" and text.strip():
                self._last_terminal_agent_message_id = item_id
        elif item_type == "reasoning":
            text = _reasoning_text(item)
            if text:
                self._events.append(ExternalEvent(kind="reasoning", content=text, raw=item))
        elif item_type == "mcpToolCall":
            self._append_mcp_events(item)

    def _handle_item_delta(self, method: str, params: Mapping[str, Any]) -> None:
        self._require_turn(params)
        item_id = _required_text(params, "itemId", method)
        expected_type = _ITEM_DELTA_TYPES[method]
        if self._active_items.get(item_id) != expected_type:
            raise CodexAppServerError(f"{method} did not refer to an active {expected_type} item")

    def _handle_turn_completed(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        self._require_thread(params)
        turn = _required_mapping(params, "turn", "turn/completed")
        if _required_text(turn, "id", "turn/completed turn") != self._turn_id:
            raise CodexAppServerError("turn/completed referred to another turn")
        status = _required_text(turn, "status", "turn/completed turn")
        if self._terminal_turn_error is not None:
            matches_terminal_error = status == "failed" and _json_exact_equal(
                turn.get("error"), self._terminal_turn_error
            )
            self._terminal_turn_error = None
            if not matches_terminal_error:
                raise CodexAppServerError(
                    "turn/completed did not match the terminal error notification"
                )
            raise CodexAppServerError("Codex app-server turn failed or was interrupted")
        if status == "interrupted":
            self._handle_interrupted_turn(turn)
        if status != "completed" or turn.get("error") not in (None, {}):
            raise CodexAppServerError("Codex app-server turn failed or was interrupted")
        if self._active_items:
            raise CodexAppServerError("turn/completed left app-server items in progress")
        raw_items = turn.get("items")
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            raise CodexAppServerError("turn/completed items must be a sequence")
        items_view = turn.get("itemsView")
        expected_agent_id = self._last_terminal_agent_message_id
        if expected_agent_id is None:
            if items_view != "notLoaded" or raw_items:
                raise CodexAppServerError(
                    "turn/completed without a final agentMessage must use an empty notLoaded view"
                )
        elif items_view == "summary":
            if len(raw_items) != 1 or not isinstance(raw_items[0], Mapping):
                raise CodexAppServerError("turn/completed summary must contain one agentMessage")
            raw_item = raw_items[0]
            item_id, item_type = self._validate_item(raw_item, completed=True)
            if item_type != "agentMessage":
                raise CodexAppServerError("turn/completed summary must contain one agentMessage")
            if item_id != expected_agent_id:
                raise CodexAppServerError(
                    "turn/completed summary is not the last final agentMessage"
                )
            notification_item = self._completed_items.get(item_id)
            if notification_item is None:
                raise CodexAppServerError(
                    "turn/completed summary was not emitted as an item notification"
                )
            if not _json_exact_equal(dict(raw_item), notification_item):
                raise CodexAppServerError(
                    "turn/completed item changed after its completed notification"
                )
            self._final_text = _required_text(
                raw_item,
                "text",
                "turn/completed summary agentMessage",
            )
        else:
            raise CodexAppServerError(
                "turn/completed with a final agentMessage must use the summary view"
            )
        return turn

    def _handle_interrupted_turn(self, turn: Mapping[str, Any]) -> None:
        """Honor an upstream abort only when the process owner also interrupted it."""

        if turn.get("error") is not None:
            raise CodexAppServerError("interrupted turn/completed carried an error")
        if turn.get("itemsView") != "notLoaded":
            raise CodexAppServerError("interrupted turn/completed must use the notLoaded view")
        raw_items = turn.get("items")
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            raise CodexAppServerError("interrupted turn/completed items must be a sequence")
        if raw_items:
            # rust-v0.151.0 emits an empty NotLoaded item view for TurnAborted.
            # Refuse any claimed item instead of letting a malformed or
            # forbidden tool record inherit the process-level verdict.
            raise CodexAppServerError("interrupted turn/completed must not contain items")
        self._raise_if_process_interrupted("after receiving an interrupted turn")
        raise CodexAppServerError("Codex app-server turn was interrupted")

    def _validate_item(self, item: Mapping[str, Any], *, completed: bool) -> tuple[str, str]:
        where = "completed app-server item" if completed else "started app-server item"
        item_id = _required_text(item, "id", where)
        item_type = _required_text(item, "type", where)
        if item_type in _BUILTIN_ITEM_TYPES:
            raise CodexAppServerError(
                f"reviewed MCP-only Codex emitted forbidden built-in item {item_type!r}"
            )
        if item_type not in _ALLOWED_ITEM_TYPES:
            raise CodexAppServerError(f"unknown app-server item type {item_type!r}")
        if item_type == "mcpToolCall":
            self._validate_mcp_item(item, completed=completed)
        return item_id, item_type

    def _validate_mcp_item(self, item: Mapping[str, Any], *, completed: bool) -> None:
        if _required_text(item, "server", "mcpToolCall") != BRIDGE_SERVER_NAME:
            raise CodexAppServerError("Codex called an MCP server other than AlphaApollo")
        tool = _required_text(item, "tool", "mcpToolCall")
        if tool not in _evaluation_tool_ids():
            raise CodexAppServerError(f"Codex called ungranted MCP tool {tool!r}")
        status = _required_text(item, "status", "mcpToolCall")
        if not completed:
            if status != "inProgress":
                raise CodexAppServerError(
                    f"mcpToolCall status must be 'inProgress', got {status!r}"
                )
            return
        if status == "completed":
            if item.get("error") is not None:
                raise CodexAppServerError("completed AlphaApollo MCP tool call returned an error")
            _required_mapping(item, "result", "completed mcpToolCall")
            return
        if status != "failed":
            raise CodexAppServerError(
                f"completed mcpToolCall status must be 'completed' or 'failed', got {status!r}"
            )
        result = item.get("result")
        error_value = item.get("error")
        if result is not None:
            if error_value is not None:
                raise CodexAppServerError("failed mcpToolCall returned both result and error")
            _required_mapping(item, "result", "failed mcpToolCall")
            return
        error = _required_mapping(item, "error", "failed mcpToolCall")
        if set(error) != {"message"}:
            raise CodexAppServerError("failed mcpToolCall error fields do not match the protocol")
        _required_text(error, "message", "failed mcpToolCall error")

    def _append_mcp_events(self, item: Mapping[str, Any]) -> None:
        call_id = _required_text(item, "id", "completed mcpToolCall")
        tool = _required_text(item, "tool", "completed mcpToolCall")
        failed = _required_text(item, "status", "completed mcpToolCall") == "failed"
        result = item.get("result")
        if isinstance(result, Mapping):
            content = flatten_content_blocks(result.get("content"))
        else:
            error = _required_mapping(item, "error", "failed mcpToolCall")
            content = _required_text(error, "message", "failed mcpToolCall error")
        raw = _without_inline_image_data(item)
        self._events.extend(
            (
                ExternalEvent(
                    kind="tool_call",
                    tool_call=ToolCall(
                        id=call_id,
                        name=f"mcp__{BRIDGE_SERVER_NAME}__{tool}",
                        arguments=encode_arguments(item.get("arguments", {})),
                    ),
                    raw=raw,
                ),
                ExternalEvent(
                    kind="tool_result",
                    content=content,
                    call_id=call_id,
                    tool_id=tool,
                    failed=failed,
                    raw=raw,
                ),
            )
        )

    def _validate_initialize(self, result: Mapping[str, Any]) -> None:
        if set(result) != _INITIALIZE_RESULT_KEYS:
            raise CodexAppServerError(
                "initialize response fields do not match the reviewed app-server protocol"
            )
        if result.get("userAgent") != self._expected_user_agent:
            raise CodexAppServerError("Codex app-server userAgent does not match its manifest")
        if result.get("platformFamily") != "unix" or result.get("platformOs") != "linux":
            raise CodexAppServerError("Codex app-server is not the reviewed Linux platform")
        if result.get("codexHome") != str(self._expected_codex_home):
            raise CodexAppServerError("Codex app-server did not use the isolated empty home")
        user_agent = result.get("userAgent")
        assert isinstance(user_agent, str)
        self._validated_user_agent = user_agent

    def _require_thread(self, params: Mapping[str, Any]) -> None:
        if _required_text(params, "threadId", "app-server notification") != self._thread_id:
            raise CodexAppServerError("app-server notification referred to another thread")

    def _require_turn(self, params: Mapping[str, Any]) -> None:
        self._require_thread(params)
        if _required_text(params, "turnId", "app-server notification") != self._turn_id:
            raise CodexAppServerError("app-server notification referred to another turn")

    def _send_request(self, method: str, params: Mapping[str, Any]) -> int:
        request_id = self._next_request_id
        self._next_request_id += 1
        self._write_message({"id": request_id, "method": method, "params": dict(params)})
        return request_id

    def _send_notification(self, method: str) -> None:
        self._write_message({"method": method, "params": {}})

    def _write_message(self, message: Mapping[str, Any]) -> None:
        line = json.dumps(
            dict(message),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        try:
            self._process.write_line(line)
        except BaseException as exc:
            self._raise_if_process_interrupted("while writing", cause=exc)
            raise CodexAppServerError("failed to write an app-server JSONL message") from exc

    def _read_response(self, request_id: int) -> Mapping[str, Any]:
        message = self._read_message()
        if not _is_response(message):
            method, _params = _notification(message)
            raise CodexAppServerError(
                f"unexpected app-server notification while awaiting response: {method!r}"
            )
        return self._response_result(message, request_id)

    def _response_result(self, message: Mapping[str, Any], request_id: int) -> Mapping[str, Any]:
        allowed = {"id", "result"} | ({"jsonrpc"} if "jsonrpc" in message else set())
        if set(message) != allowed:
            if "error" in message:
                error = message.get("error")
                detail = error.get("message") if isinstance(error, Mapping) else "unknown error"
                raise CodexAppServerError(f"app-server request failed: {detail}")
            raise CodexAppServerError("app-server response has an invalid shape")
        if type(message.get("id")) is not type(request_id) or message.get("id") != request_id:
            raise CodexAppServerError("app-server response id does not match its request")
        result = message.get("result")
        if not isinstance(result, Mapping):
            raise CodexAppServerError("app-server response result must be an object")
        return result

    def _read_message(self) -> Mapping[str, Any]:
        while True:
            message = self._read_raw_message()
            if "method" in message and "id" in message:
                if self._terminal_turn_error is not None:
                    raise CodexAppServerError(
                        "Codex issued a server request after a terminal turn error"
                    )
                self._handle_server_request(message)
                continue
            return message

    def _read_raw_message(self) -> Mapping[str, Any]:
        try:
            line = self._process.read_line()
        except BaseException as exc:
            if self._terminal_turn_error is not None:
                self._terminal_turn_error = None
                raise CodexAppServerError(
                    "Codex app-server ended before confirming its terminal turn error"
                ) from None
            self._raise_if_process_interrupted("while reading", cause=exc)
            raise CodexAppServerError("failed to read the app-server JSONL stream") from exc
        if line is None:
            if self._terminal_turn_error is not None:
                self._terminal_turn_error = None
                raise CodexAppServerError(
                    "Codex app-server ended before confirming its terminal turn error"
                )
            reason = self._process.termination_reason
            self._raise_if_process_interrupted("at end of stream")
            suffix = f" after {reason}" if reason is not None else ""
            raise CodexAppServerError(f"Codex app-server reached unexpected EOF{suffix}")
        try:
            message = json.loads(
                line,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_object_keys,
            )
        except (RecursionError, UnicodeDecodeError, ValueError) as exc:
            raise CodexAppServerError("app-server emitted malformed JSON") from exc
        if not isinstance(message, Mapping):
            raise CodexAppServerError("app-server message must be a JSON object")
        if "jsonrpc" in message and message.get("jsonrpc") != "2.0":
            raise CodexAppServerError("app-server emitted an unsupported jsonrpc version")
        if "method" in message and "id" in message:
            allowed = {"id", "method", "params"} | ({"jsonrpc"} if "jsonrpc" in message else set())
            request_id = message.get("id")
            if (
                set(message) != allowed
                or isinstance(request_id, bool)
                or not isinstance(request_id, (int, str))
                or not isinstance(message.get("method"), str)
                or not isinstance(message.get("params"), Mapping)
            ):
                raise CodexAppServerError("app-server server request has an invalid shape")
            return message
        if "method" in message:
            emitted_at_ms = message.get("emittedAtMs")
            if (
                isinstance(emitted_at_ms, bool)
                or not isinstance(emitted_at_ms, int)
                or not 0 < emitted_at_ms <= _MAX_PROTOCOL_TIMESTAMP_MS
            ):
                raise CodexAppServerError("app-server notification has an invalid emittedAtMs")
            allowed = {"method", "emittedAtMs"} | ({"params"} if "params" in message else set())
            allowed |= {"jsonrpc"} if "jsonrpc" in message else set()
            if set(message) != allowed:
                raise CodexAppServerError("app-server notification has an invalid shape")
            return message
        if "id" not in message:
            raise CodexAppServerError("app-server message is neither response nor notification")
        return message

    def _handle_server_request(self, message: Mapping[str, Any]) -> None:
        method = message.get("method")
        if self._auth_mode != "subscription" or method != "account/chatgptAuthTokens/refresh":
            raise CodexAppServerError(
                f"Codex app-server issued forbidden server request {method!r}"
            )
        params = message.get("params")
        assert isinstance(params, Mapping)
        if set(params) != {"reason", "previousAccountId"}:
            raise CodexAppServerError("subscription token refresh request has an invalid shape")
        reason = params.get("reason")
        previous_account_id = params.get("previousAccountId")
        if (
            reason != "unauthorized"
            or not isinstance(previous_account_id, str)
            or self._subscription_account_id is None
            or not secrets.compare_digest(previous_account_id, self._subscription_account_id)
        ):
            raise CodexAppServerError("subscription token refresh request is unauthorized")
        auth = self._subscription_auth
        assert auth is not None
        try:
            tokens = auth.refresh_tokens(
                reason=reason,
                previous_account_id=previous_account_id,
            )
            if not isinstance(tokens, CodexSubscriptionTokens) or not secrets.compare_digest(
                tokens.account_id,
                previous_account_id,
            ):
                raise TypeError("subscription credential refresh returned invalid markers")
        except BaseException:  # noqa: BLE001 - never expose credential authority errors
            self._write_message(
                {
                    "id": message["id"],
                    "error": {
                        "code": -32000,
                        "message": "subscription credential refresh failed",
                    },
                }
            )
            raise CodexAppServerError("subscription credential refresh failed") from None
        self._write_message(
            {
                "id": message["id"],
                "result": {
                    "accessToken": tokens.access_token,
                    "chatgptAccountId": tokens.account_id,
                    "chatgptPlanType": tokens.plan_type,
                },
            }
        )
        self._subscription_refresh_count += 1

    def _raise_if_process_interrupted(
        self,
        where: str,
        *,
        cause: BaseException | None = None,
    ) -> None:
        reason = self._process.termination_reason
        if reason not in _TYPED_PROCESS_INTERRUPTION_REASONS:
            return
        verdict = "cancelled" if reason == "cancelled" else "timed out"
        error = _CodexAppServerInterrupted(
            reason,
            f"Codex app-server was {verdict} {where}",
        )
        if cause is None:
            raise error
        raise error from cause


def _validate_environment_capability(
    *,
    descriptor_path: Path,
    socket_path: Path,
    public_socket_path: Path,
    episode_id: str,
    schema_sha256: str,
    tools: Sequence[Mapping[str, Any]],
) -> _EnvironmentCapability:
    for name, value in (
        ("descriptor_path", descriptor_path),
        ("socket_path", socket_path),
        ("public_socket_path", public_socket_path),
    ):
        if not isinstance(value, Path) or not value.is_absolute():
            raise TypeError(f"{name} must be an absolute Path")
    if descriptor_path.name != TASK_SOCKET_DESCRIPTOR_NAME:
        raise ValueError("Codex requires the canonical task-socket descriptor name")
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("episode_id must be a non-empty string")
    if not isinstance(schema_sha256, str) or _SCHEMA_DIGEST.fullmatch(schema_sha256) is None:
        raise ValueError("schema_sha256 must be a lowercase SHA-256 digest")
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise TypeError("tools must be a sequence of MCP tool mappings")
    copied_tools: list[dict[str, Any]] = []
    names: list[str] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, Mapping):
            raise TypeError(f"MCP tool {index} must be a mapping")
        copied = copy.deepcopy(dict(tool))
        name = copied.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"MCP tool {index} has no non-empty name")
        names.append(name)
        copied_tools.append(copied)
    expected_tools = _evaluation_tool_ids()
    if tuple(names) != expected_tools:
        raise ValueError(
            "Codex app-server requires exactly the robotics evaluation tools in "
            f"canonical order: {list(expected_tools)}"
        )
    if mcp_tool_schema_sha256(copied_tools) != schema_sha256:
        raise ValueError("task-socket MCP schema digest does not match its tool catalog")
    descriptor = TaskSocketDescriptor.read(
        descriptor_path,
        expected_episode_id=episode_id,
        validate_socket=False,
    )
    if Path(descriptor.socket_path) != public_socket_path:
        raise ValueError("task-socket descriptor does not advertise its bound public socket")
    return _EnvironmentCapability(
        descriptor_path=descriptor_path,
        socket_path=socket_path,
        public_socket_path=public_socket_path,
        episode_id=episode_id,
        schema_sha256=schema_sha256,
        tools=tuple(copied_tools),
    )


def _evaluation_tool_ids() -> tuple[str, ...]:
    # Lazy import avoids making the generic external-runtime package initialize
    # the robotics composition package while its own registry is importing.
    from alphaapollo.reasoning.robotics.methods._agentic.grants import EVALUATION_TOOL_IDS

    return EVALUATION_TOOL_IDS


def _loopback_http_url(value: object) -> str:
    value = _non_empty_text(value, "model_proxy_url")
    parsed = urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.port is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.rstrip("/") != "/v1"
    ):
        raise ValueError(
            "model_proxy_url must be an unauthenticated http://127.0.0.1:<port>/v1 URL"
        )
    return value.rstrip("/")


def _absolute_sandbox_path(value: PurePosixPath | str, name: str) -> PurePosixPath:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a sandbox path")
    path = PurePosixPath(value)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise ValueError(f"{name} must be an absolute non-root sandbox path")
    return path


def _non_empty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be a non-empty string without null bytes")
    return value


def _require_managed_process_surface(process: Any) -> None:
    for name in ("write_line", "read_line", "close"):
        if not callable(getattr(process, name, None)):
            raise TypeError("process_opener must return a ManagedCliProcess-compatible owner")
    for name in ("termination_reason", "cleanup_incomplete"):
        if not hasattr(process, name):
            raise TypeError("process owner does not expose shared CLI lifecycle state")


def _is_response(message: Mapping[str, Any]) -> bool:
    return "method" not in message


def _notification(message: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    method = message.get("method")
    if not isinstance(method, str) or not method:
        raise CodexAppServerError("app-server notification has no method")
    params = message.get("params", {})
    if not isinstance(params, Mapping):
        raise CodexAppServerError("app-server notification params must be an object")
    return method, params


def _json_exact_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/number type coercion."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_exact_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_exact_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return bool(left == right)


def _required_mapping(value: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    result = value.get(key)
    if not isinstance(result, Mapping):
        raise CodexAppServerError(f"{where} must contain object field {key!r}")
    return result


def _required_text(value: Mapping[str, Any], key: str, where: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result:
        raise CodexAppServerError(f"{where} must contain non-empty string field {key!r}")
    return result


def _nested_identifier(value: Mapping[str, Any], key: str, where: str) -> str:
    nested = _required_mapping(value, key, where)
    return _required_text(nested, "id", f"{where} {key}")


def _reasoning_text(item: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for field in ("summary", "content"):
        value = item.get(field, [])
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise CodexAppServerError(f"reasoning item {field} must be a sequence")
        if any(not isinstance(part, str) for part in value):
            raise CodexAppServerError(f"reasoning item {field} must contain strings")
        parts.extend(value)
    return "\n".join(part for part in parts if part)


def _normalized_usage(value: Mapping[str, Any] | None) -> dict[str, int]:
    if value is None:
        return {}
    total = value.get("total")
    if not isinstance(total, Mapping):
        raise CodexAppServerError("thread token usage must contain a total object")
    fields = {
        "prompt_tokens": "inputTokens",
        "completion_tokens": "outputTokens",
        "total_tokens": "totalTokens",
        "cached_input_tokens": "cachedInputTokens",
        "reasoning_tokens": "reasoningOutputTokens",
    }
    normalized: dict[str, int] = {}
    for target, source in fields.items():
        item = total.get(source)
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise CodexAppServerError(
                f"thread token usage {source!r} must be a non-negative integer"
            )
        normalized[target] = item
    return normalized


def _without_inline_image_data(item: Mapping[str, Any]) -> dict[str, Any]:
    copied = copy.deepcopy(dict(item))
    result = copied.get("result")
    if not isinstance(result, Mapping):
        return copied
    content = result.get("content")
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes, bytearray)):
        return copied
    redacted: list[Any] = []
    for block in content:
        if isinstance(block, Mapping) and block.get("type") == "image":
            redacted.append(
                {
                    "type": "image",
                    "mimeType": block.get("mimeType"),
                    "data": "<inline image omitted>",
                }
            )
        else:
            redacted.append(block)
    copied["result"] = {**dict(result), "content": redacted}
    return copied


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result
