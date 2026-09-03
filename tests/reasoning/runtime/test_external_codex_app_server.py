# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.robotics import EVALUATION_TOOL_IDS
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.agents._codex import app_server as app_server_module
from alphaapollo.reasoning.runtime.external.agents._codex import (
    subscription as subscription_module,
)
from alphaapollo.reasoning.runtime.external.agents._codex.app_server import (
    CodexAppServerError,
    CodexAppServerSession,
    CodexSubscriptionAuth,
    CodexSubscriptionTokens,
)
from alphaapollo.reasoning.runtime.external.agents._codex.subscription import (
    AuthFileSubscriptionCredentialSource,
    HostCodexSubscription,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME,
    mcp_tool_schema_sha256,
)
from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    ResponsesUpstreamRequest,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    TASK_SOCKET_DESCRIPTOR_NAME,
    TASK_SOCKET_NAME,
)
from alphaapollo.reasoning.runtime.external.cli import (
    CliProcessLaunchCancelled,
    open_cli_process,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome

MODEL = "gpt-5.6-sol"
VERSION = "0.151.0-alpha.7.2"
USER_AGENT = "codex_cli_rs/0.151.0-alpha.7.2"
BWRAP_CONFIG_WARNING = (
    "Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package "
    "manager. See the sandbox prerequisites: "
    "https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex "
    "will use the bundled bubblewrap in the meantime."
)
EPISODE_ID = "robot-episode-7"
THREAD_ID = "019-thread"
TURN_ID = "019-turn"
PUBLIC_SOCKET = Path("/run/alphaapollo/task.sock")
RELAY_ACCESS_TOKEN = "eyJhbGciOiJub25lIn0.eyJzdWIiOiJlcGlzb2RlLTcifQ.relay"
REFRESHED_RELAY_ACCESS_TOKEN = "eyJhbGciOiJub25lIn0.eyJzdWIiOiJlcGlzb2RlLTctcmVmcmVzaGVkIn0.relay"
OPAQUE_ACCOUNT_ID = "episode-account-marker-7"
LAUNCH_ARGV = (
    "/runtime/bin/alphaapollo-codex-supervisor",
    "--relay-port",
    "8787",
    "--",
    "/runtime/bin/codex",
    "app-server",
    "--stdio",
    "--strict-config",
)


class _FakeManagedProcess:
    def __init__(
        self,
        outputs: Sequence[str | BaseException | None],
        *,
        termination_reason: str | None = None,
        cleanup_incomplete: bool = False,
        close_error: BaseException | None = None,
    ) -> None:
        self.outputs = deque(outputs)
        self.writes: list[str] = []
        self.close_calls = 0
        self.termination_reason = termination_reason
        self.cleanup_incomplete = cleanup_incomplete
        self.close_error = close_error

    def write_line(self, line: str) -> None:
        self.writes.append(line)

    def read_line(self) -> str | None:
        if not self.outputs:
            return None
        value = self.outputs.popleft()
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class _FakeOpener:
    def __init__(self, process: _FakeManagedProcess) -> None:
        self.process = process
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        workspace: Path,
        timeout_s: float,
        env: Mapping[str, str] | None,
        cancel: object = None,
    ) -> _FakeManagedProcess:
        self.calls.append(
            {
                "argv": tuple(argv),
                "workspace": workspace,
                "timeout_s": timeout_s,
                "env": dict(env or {}),
                "cancel": cancel,
            }
        )
        return self.process


class _FakeSubscriptionAuth:
    def __init__(
        self,
        *,
        refresh_error: BaseException | None = None,
        plan_type: str | None = "pro",
    ) -> None:
        self.login_calls = 0
        self.refresh_calls: list[dict[str, str]] = []
        self.refresh_error = refresh_error
        self.plan_type = plan_type

    def login_tokens(self) -> CodexSubscriptionTokens:
        self.login_calls += 1
        return CodexSubscriptionTokens(
            access_token=RELAY_ACCESS_TOKEN,
            account_id=OPAQUE_ACCOUNT_ID,
            plan_type=self.plan_type,
        )

    def refresh_tokens(
        self,
        *,
        reason: str,
        previous_account_id: str,
    ) -> CodexSubscriptionTokens:
        self.refresh_calls.append({"reason": reason, "previous_account_id": previous_account_id})
        if self.refresh_error is not None:
            raise self.refresh_error
        return CodexSubscriptionTokens(
            access_token=REFRESHED_RELAY_ACCESS_TOKEN,
            account_id=OPAQUE_ACCOUNT_ID,
            plan_type=self.plan_type,
        )


def _line(message: Mapping[str, Any]) -> str:
    record = dict(message)
    if "method" in record and "id" not in record:
        record.setdefault("emittedAtMs", 1)
    return json.dumps(record, separators=(",", ":"))


def _tools() -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "name": name,
            "description": f"canonical {name}",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        }
        for name in EVALUATION_TOOL_IDS
    )


def _thread_record(*, version: str = VERSION) -> dict[str, Any]:
    return {
        "id": THREAD_ID,
        "cliVersion": version,
        "modelProvider": "alphaapollo",
        "cwd": "/workspace",
        "ephemeral": True,
    }


def _initialize_response(*, user_agent: str = USER_AGENT) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "codexHome": "/home/agent/.codex",
            "platformFamily": "unix",
            "platformOs": "linux",
            "userAgent": user_agent,
        },
    }


def _login_response() -> dict[str, Any]:
    return {"id": 2, "result": {"type": "chatgptAuthTokens"}}


def _login_completed() -> dict[str, Any]:
    return {
        "method": "account/login/completed",
        "params": {
            "loginId": None,
            "success": True,
            "error": None,
            "onboardingEntrypoint": None,
        },
    }


def _account_updated(*, plan_type: str | None = "pro") -> dict[str, Any]:
    return {
        "method": "account/updated",
        "params": {"authMode": "chatgptAuthTokens", "planType": plan_type},
    }


def _thread_response(*, version: str = VERSION, request_id: int = 2) -> dict[str, Any]:
    return {
        "id": request_id,
        "result": {
            "thread": _thread_record(version=version),
            "model": MODEL,
            "modelProvider": "alphaapollo",
        },
    }


def _thread_started(*, version: str = VERSION) -> dict[str, Any]:
    return {
        "method": "thread/started",
        "params": {"thread": _thread_record(version=version)},
    }


def _remote_control_disabled() -> dict[str, Any]:
    return {
        "method": "remoteControl/status/changed",
        "params": {
            "installationId": "isolated-installation",
            "serverName": "disabled",
            "status": "disabled",
            "environmentId": None,
        },
    }


def _sandbox_config_warning() -> dict[str, Any]:
    return {
        "method": "configWarning",
        "params": {"summary": BWRAP_CONFIG_WARNING, "details": None},
    }


def _warning(
    *,
    message: str = "reviewed non-fatal warning",
    thread_id: object = THREAD_ID,
) -> dict[str, Any]:
    return {
        "method": "warning",
        "params": {"message": message, "threadId": thread_id},
    }


def _mcp_status(status: str) -> dict[str, Any]:
    return {
        "method": "mcpServer/startupStatus/updated",
        "params": {
            "name": BRIDGE_SERVER_NAME,
            "status": status,
            "threadId": THREAD_ID,
            "error": None,
            "failureReason": None,
        },
    }


def _turn_response(*, request_id: int = 3) -> dict[str, Any]:
    return {
        "id": request_id,
        "result": {"turn": {"id": TURN_ID, "status": "inProgress", "items": []}},
    }


def _turn_started() -> dict[str, Any]:
    return {
        "method": "turn/started",
        "params": {
            "threadId": THREAD_ID,
            "turn": {"id": TURN_ID, "status": "inProgress", "items": []},
        },
    }


def _thread_settings_updated() -> dict[str, Any]:
    return {
        "method": "thread/settings/updated",
        "params": {
            "threadId": THREAD_ID,
            "threadSettings": {
                "cwd": "/workspace",
                "approvalPolicy": "never",
                "approvalsReviewer": "user",
                "sandboxPolicy": {
                    "type": "externalSandbox",
                    "networkAccess": "restricted",
                },
                "activePermissionProfile": None,
                "model": MODEL,
                "modelProvider": "alphaapollo",
                "serviceTier": None,
                "effort": "low",
                "summary": None,
                "collaborationMode": {
                    "mode": "default",
                    "settings": {
                        "model": MODEL,
                        "reasoning_effort": "low",
                        "developer_instructions": None,
                    },
                },
                "multiAgentMode": "explicitRequestOnly",
                "personality": "pragmatic",
            },
        },
    }


def _item_notification(method: str, item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "method": method,
        "params": {
            "threadId": THREAD_ID,
            "turnId": TURN_ID,
            "item": dict(item),
            ("startedAtMs" if method == "item/started" else "completedAtMs"): 1,
        },
    }


def _mcp_items() -> tuple[dict[str, Any], dict[str, Any]]:
    started = {
        "id": "mcp-1",
        "type": "mcpToolCall",
        "server": BRIDGE_SERVER_NAME,
        "tool": "view_env_state",
        "arguments": {"camera": "front"},
        "status": "inProgress",
        "result": None,
        "error": None,
    }
    completed = {
        **started,
        "status": "completed",
        "result": {
            "content": [{"type": "text", "text": '{"ok":true}'}],
            "structuredContent": {"ok": True},
        },
    }
    return started, completed


def _agent_items() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {"id": "message-1", "type": "agentMessage", "text": ""},
        {"id": "message-1", "type": "agentMessage", "text": "done"},
    )


def _usage_notification() -> dict[str, Any]:
    total = {
        "cachedInputTokens": 2,
        "inputTokens": 11,
        "outputTokens": 7,
        "reasoningOutputTokens": 3,
        "totalTokens": 18,
    }
    return {
        "method": "thread/tokenUsage/updated",
        "params": {
            "threadId": THREAD_ID,
            "turnId": TURN_ID,
            "tokenUsage": {"last": dict(total), "total": total, "modelContextWindow": 4096},
        },
    }


def _rate_limits_notification(*, balance: str | None = None) -> dict[str, Any]:
    return {
        "method": "account/rateLimits/updated",
        "params": {
            "rateLimits": {
                "limitId": "codex",
                "limitName": None,
                "primary": None,
                "secondary": None,
                "credits": (
                    None
                    if balance is None
                    else {"hasCredits": True, "unlimited": False, "balance": balance}
                ),
                "individualLimit": None,
                "spendControlReached": None,
                "planType": None,
                "rateLimitReachedType": None,
            }
        },
    }


def _turn_error(
    *,
    message: str = "upstream error detail",
    codex_error_info: object = "unauthorized",
    additional_details: object = None,
    misalignment: object = None,
) -> dict[str, Any]:
    return {
        "message": message,
        "codexErrorInfo": codex_error_info,
        "additionalDetails": additional_details,
        "misalignment": misalignment,
    }


def _error_notification(
    *,
    error: Mapping[str, Any] | None = None,
    will_retry: object,
    thread_id: str = THREAD_ID,
    turn_id: str = TURN_ID,
) -> dict[str, Any]:
    error_payload = _turn_error() if error is None else dict(error)
    return {
        "method": "error",
        "params": {
            "error": error_payload,
            "willRetry": will_retry,
            "threadId": thread_id,
            "turnId": turn_id,
        },
    }


def _turn_completed(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "method": "turn/completed",
        "params": {
            "threadId": THREAD_ID,
            "turn": {
                "id": TURN_ID,
                "status": "completed",
                "error": None,
                "itemsView": "summary" if items else "notLoaded",
                "items": [dict(item) for item in items],
            },
        },
    }


def _turn_failed(error: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "method": "turn/completed",
        "params": {
            "threadId": THREAD_ID,
            "turn": {
                "id": TURN_ID,
                "status": "failed",
                "error": dict(error),
                "itemsView": "notLoaded",
                "items": [],
            },
        },
    }


def _turn_interrupted(
    *,
    thread_id: str = THREAD_ID,
    turn_id: str = TURN_ID,
    error: object = None,
    items: Sequence[Mapping[str, Any]] = (),
    items_view: str = "notLoaded",
) -> dict[str, Any]:
    return {
        "method": "turn/completed",
        "params": {
            "threadId": thread_id,
            "turn": {
                "id": turn_id,
                "status": "interrupted",
                "error": error,
                "itemsView": items_view,
                "items": [dict(item) for item in items],
            },
        },
    }


def _successful_stream() -> list[str]:
    mcp_started, mcp_completed = _mcp_items()
    agent_started, agent_completed = _agent_items()
    return [
        _line(_initialize_response()),
        _line(_sandbox_config_warning()),
        _line(_remote_control_disabled()),
        _line(_mcp_status("starting")),
        _line(_warning(message="thread-start warning")),
        _line(_thread_response()),
        _line(_thread_started()),
        _line(_mcp_status("ready")),
        _line(_warning(message="pre-turn warning")),
        _line(_turn_response()),
        _line(_turn_started()),
        _line({"method": "warning", "params": {"message": "global turn warning"}}),
        _line(_item_notification("item/started", mcp_started)),
        _line(_item_notification("item/completed", mcp_completed)),
        _line(_item_notification("item/started", agent_started)),
        _line(
            {
                "method": "item/agentMessage/delta",
                "params": {
                    "threadId": THREAD_ID,
                    "turnId": TURN_ID,
                    "itemId": agent_started["id"],
                    "delta": "done",
                },
            }
        ),
        _line(_item_notification("item/completed", agent_completed)),
        _line(_usage_notification()),
        _line(_turn_completed((agent_completed,))),
    ]


def _subscription_stream(
    *extra_turn_messages: Mapping[str, Any],
    plan_type: str | None = "pro",
) -> list[str]:
    mcp_started, mcp_completed = _mcp_items()
    agent_started, agent_completed = _agent_items()
    return [
        _line(_initialize_response()),
        _line(_login_response()),
        _line(_login_completed()),
        _line(_account_updated(plan_type=plan_type)),
        _line(_sandbox_config_warning()),
        _line(_remote_control_disabled()),
        _line(_mcp_status("starting")),
        _line(_thread_response(request_id=3)),
        _line(_thread_started()),
        _line(_mcp_status("ready")),
        _line(_thread_settings_updated()),
        _line(_turn_response(request_id=4)),
        _line(_turn_started()),
        *(_line(message) for message in extra_turn_messages),
        _line(_item_notification("item/started", mcp_started)),
        _line(_item_notification("item/completed", mcp_completed)),
        _line(_item_notification("item/started", agent_started)),
        _line(_item_notification("item/completed", agent_completed)),
        _line(_usage_notification()),
        _line(_turn_completed((agent_completed,))),
    ]


def _protocol_prefix() -> list[str]:
    return [
        _line(_initialize_response()),
        _line(_sandbox_config_warning()),
        _line(_mcp_status("starting")),
        _line(_thread_response()),
        _line(_thread_started()),
        _line(_mcp_status("ready")),
        _line(_turn_response()),
        _line(_turn_started()),
    ]


def _active_turn_prefix_before_response(
    *notifications: Mapping[str, Any],
) -> list[str]:
    prefix = _protocol_prefix()
    turn_response, turn_started = prefix[-2:]
    return [
        *prefix[:-2],
        turn_started,
        *(_line(notification) for notification in notifications),
        turn_response,
    ]


@pytest.fixture
def bound_capability(tmp_path: Path) -> Any:
    descriptor_path = tmp_path / TASK_SOCKET_DESCRIPTOR_NAME
    socket_path = tmp_path / TASK_SOCKET_NAME
    descriptor_path.write_text(
        json.dumps(
            {
                "version": 1,
                "episode_id": EPISODE_ID,
                "owner_uid": os.geteuid(),
                "socket_path": str(PUBLIC_SOCKET),
                "token": "t" * 43,
            }
        ),
        encoding="utf-8",
    )
    descriptor_path.chmod(0o600)
    tools = _tools()
    return {
        "descriptor_path": descriptor_path,
        "socket_path": socket_path,
        "public_socket_path": PUBLIC_SOCKET,
        "episode_id": EPISODE_ID,
        "schema_sha256": mcp_tool_schema_sha256(tools),
        "tools": tools,
    }


def _session(
    process: _FakeManagedProcess,
    capability: Mapping[str, Any],
    **overrides: Any,
) -> tuple[CodexAppServerSession, _FakeOpener]:
    opener = _FakeOpener(process)
    options = {
        "model": MODEL,
        "auth_mode": "api_key",
        "subscription_auth": None,
        "expected_version": VERSION,
        "expected_user_agent": USER_AGENT,
        "launch_argv": LAUNCH_ARGV,
        "process_opener": opener,
        **overrides,
    }
    session = CodexAppServerSession(**options)
    session.bind_environment_capability(**capability)
    return session, opener


def _subscription_session(
    process: _FakeManagedProcess,
    capability: Mapping[str, Any],
    *,
    subscription_auth: CodexSubscriptionAuth | None = None,
) -> tuple[CodexAppServerSession, _FakeOpener, CodexSubscriptionAuth]:
    auth = subscription_auth or _FakeSubscriptionAuth()
    session, opener = _session(
        process,
        capability,
        auth_mode="subscription",
        subscription_auth=auth,
    )
    return session, opener, auth


def _task(*, tools: Sequence[str] = EVALUATION_TOOL_IDS) -> AgentTask:
    return AgentTask(
        task_id="robot-7",
        system="Use only the granted robotics tools.",
        prompt="Place the cup in the drawer.",
        model=MODEL,
        tools=tuple(tools),
    )


def test_app_server_drives_the_strict_mcp_only_lifecycle(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, opener = _session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.final_text == "done"
    assert [event.kind for event in outcome.events] == [
        "tool_call",
        "tool_result",
        "message",
    ]
    assert outcome.events[0].tool_call is not None
    assert outcome.events[0].tool_call.name == "mcp__alphaapollo__view_env_state"
    assert outcome.events[1].content == '{"ok":true}'
    assert outcome.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "cached_input_tokens": 2,
        "reasoning_tokens": 3,
    }
    assert outcome.provider_metadata["sandbox_config_warning_verified"] is True
    assert outcome.provider_metadata["warning_notifications"] == 3
    assert outcome.provider_metadata["retry_error_notifications"] == 0
    assert "thread-start warning" not in repr(outcome.provider_metadata)
    assert "pre-turn warning" not in repr(outcome.provider_metadata)
    assert "global turn warning" not in repr(outcome.provider_metadata)
    assert outcome.provider_metadata["auth_mode"] == "api_key"
    assert "codex_auth_protocol" not in outcome.provider_metadata
    assert opener.calls == [
        {
            "argv": LAUNCH_ARGV,
            "workspace": tmp_path,
            "timeout_s": 600.0,
            "env": {},
            "cancel": None,
        }
    ]
    sent = [json.loads(line) for line in process.writes]
    assert [message["method"] for message in sent] == [
        "initialize",
        "initialized",
        "thread/start",
        "turn/start",
    ]
    assert all("jsonrpc" not in message for message in sent)
    assert sent[0]["params"]["capabilities"] == {
        "experimentalApi": False,
        "requestAttestation": False,
        "optOutNotificationMethods": ["thread/status/changed"],
    }
    assert sent[1] == {"method": "initialized", "params": {}}
    thread = sent[2]["params"]
    assert thread["developerInstructions"] == _task().system
    assert thread["approvalPolicy"] == "never"
    assert "sandbox" not in thread
    assert "dynamicTools" not in thread
    assert "environments" not in thread
    assert set(thread["config"]) == {"features", "model_providers", "mcp_servers"}
    assert thread["config"]["features"] == {"apps": False}
    assert set(thread["config"]["mcp_servers"]) == {BRIDGE_SERVER_NAME}
    mcp = thread["config"]["mcp_servers"][BRIDGE_SERVER_NAME]
    assert mcp == {
        "command": "/runtime/bin/alphaapollo-mcp-relay",
        "args": [
            "mcp-stdio",
            "--descriptor",
            f"/workspace/{TASK_SOCKET_DESCRIPTOR_NAME}",
            "--episode-id",
            EPISODE_ID,
        ],
        "enabled_tools": list(EVALUATION_TOOL_IDS),
        "required": True,
    }
    provider = thread["config"]["model_providers"]["alphaapollo"]
    assert provider["base_url"] == "http://127.0.0.1:8787/v1"
    assert provider["requires_openai_auth"] is False
    assert provider["request_max_retries"] == provider["stream_max_retries"] == 0
    assert not any("key" in key.lower() or "token" in key.lower() for key in provider)
    turn = sent[3]["params"]
    assert turn["input"] == [{"type": "text", "text": _task().prompt}]
    assert turn["approvalPolicy"] == "never"
    assert turn["effort"] == "low"
    assert turn["sandboxPolicy"] == {
        "type": "externalSandbox",
        "networkAccess": "restricted",
    }
    assert process.close_calls == 1


def test_api_mode_counts_a_retry_error_before_turn_response_without_retaining_it(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    secret_message = "private upstream retry message"
    secret_details = "private upstream transport details"
    retry = _error_notification(
        error=_turn_error(
            message=secret_message,
            codex_error_info={"responseStreamDisconnected": {"httpStatusCode": 502}},
            additional_details=secret_details,
        ),
        will_retry=True,
    )
    successful_tail = _successful_stream()[11:]
    process = _FakeManagedProcess([*_active_turn_prefix_before_response(retry), *successful_tail])
    session, _opener = _session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert outcome.final_text == "done"
    assert outcome.provider_metadata["retry_error_notifications"] == 1
    assert secret_message not in repr(outcome)
    assert secret_details not in repr(outcome)
    assert process.close_calls == 1


def test_app_server_accepts_repeated_rate_limit_updates_without_retaining_them(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    private_balance = "private-account-balance"
    successful_tail = _successful_stream()[11:]
    successful_tail.insert(-1, _line(_rate_limits_notification()))
    process = _FakeManagedProcess(
        [
            *_active_turn_prefix_before_response(
                _rate_limits_notification(balance=private_balance)
            ),
            *successful_tail,
        ]
    )
    session, _opener = _session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert private_balance not in repr(outcome)
    assert process.close_calls == 1


@pytest.mark.parametrize(
    "notification",
    [
        {
            **_rate_limits_notification(),
            "params": {
                **_rate_limits_notification()["params"],
                "unexpected": True,
            },
        },
        {
            **_rate_limits_notification(),
            "params": {
                "rateLimits": {
                    **_rate_limits_notification()["params"]["rateLimits"],
                    "unexpected": True,
                }
            },
        },
    ],
)
def test_app_server_rejects_rate_limit_shape_drift(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    notification: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess([*_protocol_prefix(), _line(notification)])
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="rate-limit .*invalid shape"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_rich_initial_observation_uses_ordered_native_turn_input_without_a_sidecar(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    image = "iVBORw0KGgo="
    observation = [
        {"type": "text", "text": "Place the cup in the drawer."},
        {"type": "text", "text": '{"episode_steps_used":0}'},
        {"type": "text", "text": "AGENTVIEW"},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image}"},
        },
    ]
    user_item = {
        "id": "user-1",
        "type": "userMessage",
        "content": [
            {"type": "text", "text": "Place the cup in the drawer."},
            {"type": "text", "text": '{"episode_steps_used":0}'},
            {"type": "text", "text": "AGENTVIEW"},
            {"type": "image", "url": f"data:image/png;base64,{image}"},
        ],
    }
    stream = _successful_stream()
    turn_started_index = next(
        index
        for index, line in enumerate(stream)
        if json.loads(line).get("method") == "turn/started"
    )
    stream[turn_started_index + 1 : turn_started_index + 1] = [
        _line(_item_notification("item/started", user_item)),
        _line(_item_notification("item/completed", user_item)),
    ]
    process = _FakeManagedProcess(stream)
    session, _opener = _session(process, bound_capability)

    prepared = session.prepare_initial_observation(
        observation,
        prompt=_task().prompt,
        workspace=tmp_path,
    )
    outcome = session.run(replace(_task(), prompt=prepared), workspace=tmp_path)

    sent = [json.loads(line) for line in process.writes]
    turn_start = next(message for message in sent if message.get("method") == "turn/start")
    assert prepared == "Place the cup in the drawer."
    assert turn_start["params"]["input"] == [
        {"type": "text", "text": "Place the cup in the drawer."},
        {"type": "text", "text": '{"episode_steps_used":0}'},
        {"type": "text", "text": "AGENTVIEW"},
        {"type": "image", "url": f"data:image/png;base64,{image}"},
    ]
    assert str(tmp_path) not in repr(turn_start["params"]["input"])
    assert image not in repr(outcome)
    assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))


@pytest.mark.parametrize(
    ("observation", "match"),
    [
        (
            [{"type": "localImage", "path": "/private/camera.png"}],
            "unsupported content block type",
        ),
        (
            [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.invalid/camera.png"},
                }
            ],
            "inline data URL",
        ),
        (
            [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,not-base64"},
                }
            ],
            "invalid base64",
        ),
    ],
)
def test_rich_initial_observation_rejects_paths_or_malformed_images_before_launch(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    observation: object,
    match: str,
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, opener = _session(process, bound_capability)

    with pytest.raises(ValueError, match=match):
        session.prepare_initial_observation(
            observation,
            prompt=_task().prompt,
            workspace=tmp_path,
        )

    assert opener.calls == []
    assert process.writes == []
    assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))
    session.close()


def test_rich_initial_observation_enforces_pinned_app_server_text_limit(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, opener = _session(process, bound_capability)
    monkeypatch.setattr(app_server_module, "_MAX_USER_INPUT_TEXT_CHARS", 4)

    with pytest.raises(ValueError, match="app-server text limit"):
        session.prepare_initial_observation(
            [{"type": "text", "text": "12345"}],
            prompt="fallback",
            workspace=tmp_path,
        )

    assert opener.calls == []
    session.close()


def test_rich_initial_observation_leaves_room_for_echoed_jsonl_envelope(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, opener = _session(process, bound_capability)
    monkeypatch.setattr(app_server_module, "_MAX_CODEX_INITIAL_TURN_INPUT_BYTES", 32)

    with pytest.raises(ValueError, match="app-server JSONL limit"):
        session.prepare_initial_observation(
            [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                }
            ],
            prompt="fallback",
            workspace=tmp_path,
        )

    assert opener.calls == []
    session.close()


def test_rich_initial_observation_rejects_non_utf8_text_before_launch(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, opener = _session(process, bound_capability)

    with pytest.raises(ValueError, match="valid UTF-8"):
        session.prepare_initial_observation(
            [{"type": "text", "text": "invalid-surrogate-\ud800"}],
            prompt="fallback",
            workspace=tmp_path,
        )

    assert opener.calls == []
    session.close()


def test_prepared_initial_observation_is_single_use_and_prompt_bound(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, opener = _session(process, bound_capability)
    observation = [{"type": "text", "text": "Environment-owned prompt"}]

    prepared = session.prepare_initial_observation(
        observation,
        prompt=_task().prompt,
        workspace=tmp_path,
    )
    with pytest.raises(RuntimeError, match="already has a pending"):
        session.prepare_initial_observation(
            observation,
            prompt=_task().prompt,
            workspace=tmp_path,
        )
    with pytest.raises(ValueError, match="does not match the prepared"):
        session.run(_task(), workspace=tmp_path)

    assert prepared == "Environment-owned prompt"
    assert opener.calls == []
    session.close()


def test_app_server_rejects_a_contradictory_terminal_item_snapshot(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _successful_stream()
    _agent_started, agent_completed = _agent_items()
    contradictory = {
        **agent_completed,
        "text": "different terminal message",
    }
    lines[-1] = _line(_turn_completed((contradictory,)))
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="changed after its completed notification"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_requires_the_pinned_terminal_summary_view(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _successful_stream()
    terminal = json.loads(lines[-1])
    del terminal["params"]["turn"]["itemsView"]
    lines[-1] = _line(terminal)
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="must use the summary view"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_terminal_summary_must_match_the_last_final_agent_message(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _successful_stream()
    _agent_started, first_completed = _agent_items()
    second_started = {
        "id": "message-2",
        "type": "agentMessage",
        "text": "",
        "phase": "final_answer",
    }
    second_completed = {**second_started, "text": "actually final"}
    terminal_index = len(lines) - 1
    lines[terminal_index:terminal_index] = [
        _line(_item_notification("item/started", second_started)),
        _line(_item_notification("item/completed", second_completed)),
    ]
    lines[-1] = _line(_turn_completed((first_completed,)))
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="not the last final agentMessage"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_terminal_cannot_hide_a_completed_final_agent_message(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _successful_stream()
    lines[-1] = _line(_turn_completed(()))
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="must use the summary view"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_terminal_summary_restores_the_authoritative_final_text(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _successful_stream()
    whitespace_started = {
        "id": "message-2",
        "type": "agentMessage",
        "text": "",
        "phase": None,
    }
    whitespace_completed = {**whitespace_started, "text": "  "}
    terminal_index = len(lines) - 1
    lines[terminal_index:terminal_index] = [
        _line(_item_notification("item/started", whitespace_started)),
        _line(_item_notification("item/completed", whitespace_completed)),
    ]
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.final_text == "done"
    assert process.close_calls == 1


def test_app_server_terminal_snapshot_compares_json_types_exactly(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _successful_stream()
    agent_started, agent_completed = _agent_items()
    agent_started["delivery"] = {"async": True}
    agent_completed["delivery"] = {"async": True}
    for index, line in enumerate(lines):
        message = json.loads(line)
        if message.get("method") in {"item/started", "item/completed"}:
            item = message["params"]["item"]
            if item.get("id") == agent_completed["id"]:
                message["params"]["item"] = (
                    agent_started if message["method"] == "item/started" else agent_completed
                )
                lines[index] = _line(message)
    type_changed = {
        **agent_completed,
        "delivery": {"async": 1},
    }
    lines[-1] = _line(_turn_completed((type_changed,)))
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="changed after its completed notification"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_thread_start_omits_experimental_fields_without_capability(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, _opener = _session(process, bound_capability)

    session.run(_task(), workspace=tmp_path)

    initialize, _initialized, thread_start, _turn_start = (
        json.loads(line) for line in process.writes
    )
    assert initialize["params"]["capabilities"]["experimentalApi"] is False
    assert "dynamicTools" not in thread_start["params"]
    assert "environments" not in thread_start["params"]


def test_app_server_rejects_thread_status_if_codex_ignores_the_opt_out_during_turn_start(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _protocol_prefix()
    lines.insert(
        -1,
        _line(
            {
                "method": "thread/status/changed",
                "params": {
                    "threadId": THREAD_ID,
                    "status": {"type": "active", "activeFlags": []},
                },
            }
        ),
    )
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(
        CodexAppServerError,
        match="unexpected app-server notification during turn/start: 'thread/status/changed'",
    ):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_subscription_mode_logs_in_with_task_local_tokens_and_disables_websockets(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_subscription_stream())
    session, _opener, auth = _subscription_session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    sent = [json.loads(line) for line in process.writes]
    assert [message["method"] for message in sent] == [
        "initialize",
        "initialized",
        "account/login/start",
        "thread/start",
        "turn/start",
    ]
    assert sent[0]["params"]["capabilities"]["experimentalApi"] is True
    assert sent[0]["params"]["capabilities"]["optOutNotificationMethods"] == [
        "thread/status/changed"
    ]
    assert sent[2] == {
        "id": 2,
        "method": "account/login/start",
        "params": {
            "type": "chatgptAuthTokens",
            "accessToken": RELAY_ACCESS_TOKEN,
            "chatgptAccountId": OPAQUE_ACCOUNT_ID,
            "chatgptPlanType": "pro",
        },
    }
    thread_config = sent[3]["params"]["config"]
    assert thread_config["features"] == {"apps": False}
    provider = thread_config["model_providers"]["alphaapollo"]
    assert provider["requires_openai_auth"] is True
    assert provider["supports_websockets"] is False
    assert provider["wire_api"] == "responses"
    assert auth.login_calls == 1
    assert auth.refresh_calls == []
    assert outcome.provider_metadata["auth_mode"] == "subscription"
    assert outcome.provider_metadata["codex_auth_protocol"] == "chatgptAuthTokens"


def test_subscription_mode_rejects_thread_settings_update_drift(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _subscription_stream()
    update_index = next(
        index
        for index, line in enumerate(lines)
        if json.loads(line).get("method") == "thread/settings/updated"
    )
    update = json.loads(lines[update_index])
    update["params"]["threadSettings"]["model"] = "unexpected-model"
    lines[update_index] = _line(update)
    process = _FakeManagedProcess(lines)
    session, _opener, _auth = _subscription_session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="changed the fixed execution profile"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_subscription_mode_uses_the_shared_retry_error_path_without_retaining_it(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    secret_message = "private subscription retry message"
    retry = _error_notification(
        error=_turn_error(
            message=secret_message,
            codex_error_info={"responseStreamConnectionFailed": {"httpStatusCode": None}},
            additional_details="private subscription connection detail",
        ),
        will_retry=True,
    )
    process = _FakeManagedProcess(_subscription_stream(retry))
    session, _opener, _auth = _subscription_session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert outcome.provider_metadata["retry_error_notifications"] == 1
    assert secret_message not in repr(outcome)
    assert process.close_calls == 1


def test_subscription_login_accepts_a_global_warning_without_retaining_its_message(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _subscription_stream()
    lines.insert(
        2,
        _line(_warning(message="subscription login warning", thread_id=None)),
    )
    process = _FakeManagedProcess(lines)
    session, _opener, _auth = _subscription_session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.provider_metadata["warning_notifications"] == 1
    assert "subscription login warning" not in repr(outcome.provider_metadata)
    assert process.close_calls == 1


def test_subscription_login_accepts_the_pinned_sandbox_config_warning(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _subscription_stream()
    warning_index = next(
        index
        for index, line in enumerate(lines)
        if json.loads(line).get("method") == "configWarning"
    )
    warning = lines.pop(warning_index)
    lines.insert(2, warning)
    process = _FakeManagedProcess(lines)
    session, _opener, _auth = _subscription_session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert outcome.provider_metadata["sandbox_config_warning_verified"] is True
    assert process.close_calls == 1


def test_subscription_login_accepts_the_pinned_remote_control_status(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _subscription_stream()
    status_index = next(
        index
        for index, line in enumerate(lines)
        if json.loads(line).get("method") == "remoteControl/status/changed"
    )
    status = lines.pop(status_index)
    lines.insert(2, status)
    process = _FakeManagedProcess(lines)
    session, _opener, _auth = _subscription_session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert process.close_calls == 1


def test_subscription_mode_requires_the_pinned_login_completion_shape(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _subscription_stream()
    lines[2] = _line(
        {
            "method": "account/login/completed",
            "params": {"loginId": None, "success": True, "error": None},
        }
    )
    process = _FakeManagedProcess(lines)
    session, _opener, _auth = _subscription_session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="login did not complete successfully"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_subscription_mode_accepts_pinned_unknown_plan_normalization(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_subscription_stream(plan_type="unknown"))
    auth = _FakeSubscriptionAuth(plan_type=None)
    session, _opener, _auth = _subscription_session(
        process,
        bound_capability,
        subscription_auth=auth,
    )

    outcome = session.run(_task(), workspace=tmp_path)

    login = next(
        message
        for message in map(json.loads, process.writes)
        if message.get("method") == "account/login/start"
    )
    assert "chatgptPlanType" not in login["params"]
    assert outcome.termination_reason == "final"


@pytest.mark.parametrize("refresh_id", [71, "refresh-71"])
def test_subscription_mode_refreshes_only_the_current_opaque_account(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    refresh_id: int | str,
) -> None:
    process = _FakeManagedProcess(
        _subscription_stream(
            {
                "id": refresh_id,
                "method": "account/chatgptAuthTokens/refresh",
                "params": {
                    "reason": "unauthorized",
                    "previousAccountId": OPAQUE_ACCOUNT_ID,
                },
            }
        )
    )
    session, _opener, auth = _subscription_session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert auth.refresh_calls == [
        {
            "reason": "unauthorized",
            "previous_account_id": OPAQUE_ACCOUNT_ID,
        }
    ]
    refresh_responses = [
        message for message in map(json.loads, process.writes) if message.get("id") == refresh_id
    ]
    assert refresh_responses == [
        {
            "id": refresh_id,
            "result": {
                "accessToken": REFRESHED_RELAY_ACCESS_TOKEN,
                "chatgptAccountId": OPAQUE_ACCOUNT_ID,
                "chatgptPlanType": "pro",
            },
        }
    ]


def test_subscription_401_refreshes_host_cache_before_app_server_retry(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_account_id = "workspace-real-401"

    def jwt(payload: Mapping[str, Any]) -> str:
        def encode(value: Mapping[str, Any]) -> str:
            raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
            return base64.urlsafe_b64encode(raw).decode().rstrip("=")

        return f"{encode({'alg': 'none'})}.{encode(payload)}.signature"

    initial_access_token = jwt({"sub": "host-user", "generation": 1})
    rotated_access_token = jwt({"sub": "host-user", "generation": 2})
    id_token = jwt(
        {
            "https://api.openai.com/auth": {
                "chatgpt_account_id": real_account_id,
                "chatgpt_plan_type": "pro",
            }
        }
    )
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "OPENAI_API_KEY": None,
                "tokens": {
                    "id_token": id_token,
                    "access_token": initial_access_token,
                    "refresh_token": "initial-refresh-secret",
                    "account_id": real_account_id,
                },
                "last_refresh": "2026-09-02T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    auth_file.chmod(0o600)
    exchanges: list[str] = []

    def exchange(
        request: subscription_module._CodexRefreshRequest,
    ) -> subscription_module._CodexRefreshResponse:
        exchanges.append(request.refresh_token)
        return subscription_module._CodexRefreshResponse(
            access_token=rotated_access_token,
            refresh_token="rotated-refresh-secret",
        )

    source = AuthFileSubscriptionCredentialSource(
        auth_file,
        refresh_callback=exchange,
    )
    subscription = HostCodexSubscription(source)
    login = subscription.login_tokens()
    authorization_headers: list[str] = []

    class _Response:
        reason = ""

        def __init__(self, status: int) -> None:
            self.status = status

        def getheaders(self) -> list[tuple[str, str]]:
            return []

        def read1(self, _size: int) -> bytes:
            return b""

    class _Connection:
        sock = None

        def __init__(self, _host: str, _port: int, *, timeout: float) -> None:
            assert timeout == 3

        def request(
            self,
            _method: str,
            _path: str,
            *,
            body: bytes,
            headers: Mapping[str, str],
        ) -> None:
            assert body == b"{}"
            authorization_headers.append(headers["authorization"])

        def getresponse(self) -> _Response:
            return _Response(401 if len(authorization_headers) == 1 else 200)

        def close(self) -> None:
            pass

    monkeypatch.setattr(subscription_module.http.client, "HTTPSConnection", _Connection)
    monkeypatch.setattr(subscription_module, "_install_bounded_connector", lambda *a, **k: None)
    monkeypatch.setattr(subscription_module, "_connect_http_connection", lambda *a, **k: None)

    def send_once() -> int:
        response = subscription.transport.send(
            ResponsesUpstreamRequest(
                request_id=f"request-{len(authorization_headers) + 1}",
                body=b"{}",
                headers=(),
                timeout_s=3,
            ),
            threading.Event(),
        )
        status = response.status
        assert list(response.body) == []
        response.close()
        return status

    assert send_once() == 401
    retry = _error_notification(
        error=_turn_error(
            message="private upstream 401",
            codex_error_info={"responseStreamConnectionFailed": {"httpStatusCode": 401}},
        ),
        will_retry=True,
    )
    refresh_id = 73
    refresh_request = {
        "id": refresh_id,
        "method": "account/chatgptAuthTokens/refresh",
        "params": {
            "reason": "unauthorized",
            "previousAccountId": login.account_id,
        },
    }
    process = _FakeManagedProcess(_subscription_stream(retry, refresh_request))
    session, _opener, _auth = _subscription_session(
        process,
        bound_capability,
        subscription_auth=subscription,
    )

    outcome = session.run(_task(), workspace=tmp_path)
    assert send_once() == 200

    persisted = json.loads(auth_file.read_bytes())
    refresh_response = next(
        message for message in map(json.loads, process.writes) if message.get("id") == refresh_id
    )
    assert outcome.termination_reason == "final"
    assert outcome.provider_metadata["retry_error_notifications"] == 1
    assert exchanges == ["initial-refresh-secret"]
    assert source.current().access_token == rotated_access_token
    assert persisted["tokens"]["access_token"] == rotated_access_token
    assert persisted["tokens"]["refresh_token"] == "rotated-refresh-secret"
    assert authorization_headers == [
        f"Bearer {initial_access_token}",
        f"Bearer {rotated_access_token}",
    ]
    assert refresh_response["result"]["accessToken"] != login.access_token
    assert refresh_response["result"]["chatgptAccountId"] == login.account_id
    assert "private upstream 401" not in repr(outcome)
    subscription.close()


@pytest.mark.parametrize(
    "params",
    [
        {"reason": "expired", "previousAccountId": OPAQUE_ACCOUNT_ID},
        {"reason": "unauthorized"},
        {
            "reason": "unauthorized",
            "previousAccountId": OPAQUE_ACCOUNT_ID,
            "unexpected": True,
        },
        {"reason": "unauthorized", "previousAccountId": "another-account"},
    ],
)
def test_subscription_mode_rejects_invalid_refresh_requests(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    params: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        _subscription_stream(
            {
                "id": 72,
                "method": "account/chatgptAuthTokens/refresh",
                "params": params,
            }
        )
    )
    session, _opener, auth = _subscription_session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="refresh"):
        session.run(_task(), workspace=tmp_path)

    assert auth.refresh_calls == []
    assert process.close_calls == 1


def test_subscription_refresh_callback_failure_fails_closed_and_redacts_details(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    refresh_id = 73
    secret_detail = "host access token refresh exploded"
    process = _FakeManagedProcess(
        _subscription_stream(
            {
                "id": refresh_id,
                "method": "account/chatgptAuthTokens/refresh",
                "params": {
                    "reason": "unauthorized",
                    "previousAccountId": OPAQUE_ACCOUNT_ID,
                },
            }
        )
    )
    auth = _FakeSubscriptionAuth(refresh_error=RuntimeError(secret_detail))
    session, _opener, auth = _subscription_session(
        process,
        bound_capability,
        subscription_auth=auth,
    )

    with pytest.raises(CodexAppServerError, match="subscription credential refresh failed"):
        session.run(_task(), workspace=tmp_path)

    assert auth.refresh_calls == [
        {
            "reason": "unauthorized",
            "previous_account_id": OPAQUE_ACCOUNT_ID,
        }
    ]
    assert all(secret_detail not in line for line in process.writes)
    assert process.close_calls == 1


def test_subscription_mode_still_rejects_unknown_server_requests(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        _subscription_stream({"id": 74, "method": "future/serverRequest", "params": {}})
    )
    session, _opener, auth = _subscription_session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="forbidden server request"):
        session.run(_task(), workspace=tmp_path)

    assert auth.refresh_calls == []
    assert process.close_calls == 1


def test_terminal_error_waits_for_matching_failed_completion_and_stays_sanitized(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    secret_message = "private terminal provider error"
    secret_explanation = "private policy explanation"
    secret_steer = "private continuation instruction"
    secret_warning = "private rollout flush warning"
    terminal_error = _turn_error(
        message=secret_message,
        codex_error_info="misalignmentPolicyViolation",
        misalignment={
            "errorType": "private_policy_category",
            "detailedExplanation": secret_explanation,
            "steer": {"message": secret_steer},
        },
    )
    process = _FakeManagedProcess(
        [
            *_active_turn_prefix_before_response(
                _error_notification(error=terminal_error, will_retry=False),
                _warning(message=secret_warning),
            ),
            _line(_turn_failed(terminal_error)),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(
        CodexAppServerError,
        match="turn failed or was interrupted",
    ) as caught:
        session.run(_task(), workspace=tmp_path)

    assert secret_message not in repr(caught.value)
    assert secret_explanation not in repr(caught.value)
    assert secret_steer not in repr(caught.value)
    assert secret_warning not in repr(caught.value)
    assert process.close_calls == 1


@pytest.mark.parametrize(
    ("violation", "message"),
    [
        ("different_error", "did not match the terminal error notification"),
        ("completed_status", "did not match the terminal error notification"),
        ("malformed_warning", "warning notification has an invalid message"),
        ("token_usage", "notification after a terminal turn error"),
        ("item", "notification after a terminal turn error"),
        ("second_error", "notification after a terminal turn error"),
        ("server_request", "server request after a terminal turn error"),
    ],
)
def test_terminal_error_rejects_any_nonmatching_followup(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    violation: str,
    message: str,
) -> None:
    terminal_error = _turn_error(message="private latched terminal detail")
    if violation == "different_error":
        followup = _turn_failed(_turn_error(message="different private detail"))
    elif violation == "completed_status":
        followup = _turn_completed(())
    elif violation == "malformed_warning":
        followup = {
            "method": "warning",
            "params": {"message": 7, "threadId": THREAD_ID},
        }
    elif violation == "token_usage":
        followup = _usage_notification()
    elif violation == "item":
        followup = _item_notification("item/started", _agent_items()[0])
    elif violation == "second_error":
        followup = _error_notification(will_retry=False)
    else:
        followup = {"id": 74, "method": "future/serverRequest", "params": {}}
    process = _FakeManagedProcess(
        [
            *_protocol_prefix(),
            _line(_error_notification(error=terminal_error, will_retry=False)),
            _line(followup),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message) as caught:
        session.run(_task(), workspace=tmp_path)

    assert "private" not in repr(caught.value)
    assert process.close_calls == 1


def test_terminal_error_eof_overrides_a_process_timeout_verdict(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    secret_message = "private terminal error before timeout"
    process = _FakeManagedProcess(
        [
            *_protocol_prefix(),
            _line(
                _error_notification(
                    error=_turn_error(message=secret_message),
                    will_retry=False,
                )
            ),
            None,
        ],
        termination_reason="timeout",
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(
        CodexAppServerError,
        match="ended before confirming its terminal turn error",
    ) as caught:
        session.run(_task(), workspace=tmp_path)

    assert secret_message not in repr(caught.value)
    assert process.close_calls == 1


@pytest.mark.parametrize(
    ("thread_id", "turn_id", "message"),
    [
        ("another-thread", TURN_ID, "another thread"),
        (THREAD_ID, "another-turn", "another turn"),
    ],
)
def test_error_notification_rejects_another_thread_or_turn(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    thread_id: str,
    turn_id: str,
    message: str,
) -> None:
    process = _FakeManagedProcess(
        [
            *_protocol_prefix(),
            _line(
                _error_notification(
                    will_retry=True,
                    thread_id=thread_id,
                    turn_id=turn_id,
                )
            ),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {
                "error": _turn_error(),
                "willRetry": True,
                "threadId": THREAD_ID,
            },
            "invalid shape",
        ),
        (
            {
                **_error_notification(will_retry=True)["params"],
                "unexpected": None,
            },
            "invalid shape",
        ),
        (
            {**_error_notification(will_retry=True)["params"], "willRetry": 1},
            "invalid retry marker",
        ),
        (
            {**_error_notification(will_retry=True)["params"], "error": []},
            "must contain object field 'error'",
        ),
        (
            {
                **_error_notification(will_retry=True)["params"],
                "error": {**_turn_error(), "unexpected": None},
            },
            "turn error has an invalid shape",
        ),
        (
            {
                **_error_notification(will_retry=True)["params"],
                "error": _turn_error(codex_error_info="futureError"),
            },
            "invalid codexErrorInfo",
        ),
        (
            {
                **_error_notification(will_retry=True)["params"],
                "error": _turn_error(
                    codex_error_info={"responseStreamDisconnected": {"httpStatusCode": True}}
                ),
            },
            "invalid codexErrorInfo",
        ),
        (
            {
                **_error_notification(will_retry=True)["params"],
                "error": _turn_error(misalignment={"errorType": None, "detailedExplanation": None}),
            },
            "invalid misalignment details",
        ),
    ],
)
def test_app_server_rejects_malformed_error_notifications(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    params: Mapping[str, Any],
    message: str,
) -> None:
    process = _FakeManagedProcess(
        [*_protocol_prefix(), _line({"method": "error", "params": params})]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize("item_type", ["commandExecution", "fileChange", "webSearch"])
def test_app_server_rejects_builtin_action_items_and_reaps(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    item_type: str,
) -> None:
    forbidden = {"id": "builtin-1", "type": item_type}
    process = _FakeManagedProcess(
        [*_protocol_prefix(), _line(_item_notification("item/started", forbidden))]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="forbidden built-in item"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize(
    "record, message",
    [
        (
            {
                "id": "approval-1",
                "method": "item/commandExecution/requestApproval",
                "params": {},
            },
            "forbidden server request",
        ),
        (
            {
                "method": "thread/status/changed",
                "params": {
                    "threadId": THREAD_ID,
                    "status": {"type": "active", "activeFlags": []},
                },
            },
            "unknown app-server notification",
        ),
        ({"method": "future/unknown", "params": {}}, "unknown app-server notification"),
    ],
)
def test_app_server_rejects_server_requests_and_unknown_notifications(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    record: Mapping[str, Any],
    message: str,
) -> None:
    process = _FakeManagedProcess([*_protocol_prefix(), _line(record)])
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({}, "invalid shape"),
        ({"message": "ok", "unexpected": True}, "invalid shape"),
        ({"message": "  ", "threadId": THREAD_ID}, "invalid message"),
        ({"message": 7, "threadId": THREAD_ID}, "invalid message"),
        ({"message": "bad\0message", "threadId": THREAD_ID}, "invalid message"),
        ({"message": "ok", "threadId": 7}, "invalid thread id"),
        ({"message": "ok", "threadId": ""}, "invalid thread id"),
        ({"message": "ok", "threadId": "another-thread"}, "another thread"),
    ],
)
def test_app_server_rejects_malformed_or_cross_thread_warnings(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    params: Mapping[str, Any],
    message: str,
) -> None:
    process = _FakeManagedProcess(
        [*_protocol_prefix(), _line({"method": "warning", "params": params})]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_rejects_a_warning_for_an_unannounced_thread(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    lines = _successful_stream()
    warning_index = next(
        index for index, line in enumerate(lines) if json.loads(line).get("method") == "warning"
    )
    lines[warning_index] = _line(_warning(message="cross-thread", thread_id="another-thread"))
    process = _FakeManagedProcess(lines)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="another thread"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize(
    "params, message",
    [
        (
            {"summary": "some other warning", "details": None},
            "unexpected sandbox config warning",
        ),
        (
            {"summary": BWRAP_CONFIG_WARNING, "details": "unexpected detail"},
            "unexpected sandbox config warning",
        ),
        (
            {"summary": BWRAP_CONFIG_WARNING, "details": None, "path": "/tmp"},
            "invalid shape",
        ),
    ],
)
def test_app_server_rejects_any_other_config_warning(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    params: Mapping[str, Any],
    message: str,
) -> None:
    process = _FakeManagedProcess(
        [
            _line(_initialize_response()),
            _line({"method": "configWarning", "params": params}),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_rejects_duplicate_sandbox_config_warning(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        [
            _line(_initialize_response()),
            _line(_sandbox_config_warning()),
            _line(_sandbox_config_warning()),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="more than once"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize("timestamp", [None, True, 0, -1, 1.5, 1 << 63])
def test_app_server_rejects_invalid_notification_timestamp(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    timestamp: object,
) -> None:
    status = _mcp_status("starting")
    status["emittedAtMs"] = timestamp
    process = _FakeManagedProcess(
        [
            _line(_initialize_response()),
            _line(_sandbox_config_warning()),
            json.dumps(status, separators=(",", ":")),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="invalid emittedAtMs"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_rejects_missing_notification_timestamp(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        [
            _line(_initialize_response()),
            _line(_sandbox_config_warning()),
            json.dumps(_mcp_status("starting"), separators=(",", ":")),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="invalid emittedAtMs"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize(
    "outputs, termination_reason, message",
    [
        ([None], None, "unexpected EOF"),
        ([TimeoutError("slow")], None, "failed to read"),
        ([RuntimeError("output exceeded")], "output_limited", "failed to read"),
        (["{not json"], None, "malformed JSON"),
        (['{"id":1,"id":1,"result":{}}'], None, "malformed JSON"),
    ],
)
def test_app_server_stream_failures_always_reap(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    outputs: Sequence[str | BaseException | None],
    termination_reason: str | None,
    message: str,
) -> None:
    process = _FakeManagedProcess(outputs, termination_reason=termination_reason)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_shared_process_cancellation_returns_a_typed_partial_outcome(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        [*_protocol_prefix(), None],
        termination_reason="cancelled",
    )
    session, _opener = _session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "cancelled"
    assert outcome.final_text == ""
    assert outcome.provider_metadata["cancelled_by_runtime"] is True
    assert outcome.provider_metadata["partial_stream"] is True
    assert outcome.provider_metadata["app_server_initialized"] is True
    assert outcome.provider_metadata["mcp_ready"] is True
    assert outcome.provider_metadata["user_agent"] == USER_AGENT
    assert outcome.provider_metadata["cli_version"] == VERSION
    assert outcome.provider_metadata["thread_id"] == THREAD_ID
    assert outcome.provider_metadata["turn_id"] == TURN_ID
    assert process.close_calls == 1


@pytest.mark.parametrize("termination_reason", ["cancelled", "timeout"])
def test_correlated_interrupted_turn_uses_the_shared_process_verdict(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    termination_reason: str,
) -> None:
    mcp_started, _mcp_completed = _mcp_items()
    process = _FakeManagedProcess(
        [
            *_protocol_prefix(),
            _line(_item_notification("item/started", mcp_started)),
            _line(_turn_interrupted()),
        ],
        termination_reason=termination_reason,
    )
    session, _opener = _session(process, bound_capability, timeout_s=17)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == termination_reason
    assert outcome.events == ()
    assert outcome.provider_metadata["partial_stream"] is True
    assert outcome.provider_metadata["app_server_initialized"] is True
    assert outcome.provider_metadata["mcp_ready"] is True
    assert outcome.provider_metadata["user_agent"] == USER_AGENT
    assert outcome.provider_metadata["cli_version"] == VERSION
    assert outcome.provider_metadata["thread_id"] == THREAD_ID
    assert outcome.provider_metadata["turn_id"] == TURN_ID
    if termination_reason == "timeout":
        assert outcome.provider_metadata["timeout_s"] == 17
        assert "cancelled_by_runtime" not in outcome.provider_metadata
    else:
        assert outcome.provider_metadata["cancelled_by_runtime"] is True
        assert "timeout_s" not in outcome.provider_metadata
    assert process.close_calls == 1


def test_interrupted_turn_without_a_process_verdict_fails_closed(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        [*_protocol_prefix(), _line(_turn_interrupted())],
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="turn was interrupted"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize("termination_reason", ["cancelled", "timeout"])
@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_turn_interrupted(thread_id="another-thread"), "another thread"),
        (_turn_interrupted(turn_id="another-turn"), "another turn"),
        (_turn_interrupted(error={"message": "boom"}), "carried an error"),
        (_turn_interrupted(items_view="summary"), "notLoaded view"),
        (
            _turn_interrupted(items=({"id": "builtin", "type": "commandExecution"},)),
            "must not contain items",
        ),
    ],
)
def test_process_verdict_does_not_cover_an_invalid_interrupted_turn(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    termination_reason: str,
    record: Mapping[str, Any],
    message: str,
) -> None:
    process = _FakeManagedProcess(
        [*_protocol_prefix(), _line(record)],
        termination_reason=termination_reason,
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


@pytest.mark.parametrize("termination_reason", ["cancelled", "timeout"])
def test_process_verdict_does_not_cover_a_failed_turn(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    termination_reason: str,
) -> None:
    record = _turn_interrupted(error={"message": "upstream failed"})
    record["params"]["turn"]["status"] = "failed"
    process = _FakeManagedProcess(
        [*_protocol_prefix(), _line(record)],
        termination_reason=termination_reason,
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="failed or was interrupted"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_shared_process_timeout_returns_a_typed_partial_outcome(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    secret_retry_message = "private retry message before timeout"
    process = _FakeManagedProcess(
        [
            *_protocol_prefix(),
            _line(_warning(message="warning before timeout")),
            _line(
                _error_notification(
                    error=_turn_error(
                        message=secret_retry_message,
                        codex_error_info={"responseStreamDisconnected": {"httpStatusCode": None}},
                        additional_details="private retry detail before timeout",
                    ),
                    will_retry=True,
                )
            ),
            None,
        ],
        termination_reason="timeout",
    )
    session, _opener = _session(process, bound_capability, timeout_s=17)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "timeout"
    assert outcome.final_text == ""
    assert outcome.provider_metadata["timeout_s"] == 17
    assert outcome.provider_metadata["partial_stream"] is True
    assert outcome.provider_metadata["app_server_initialized"] is True
    assert outcome.provider_metadata["mcp_ready"] is True
    assert outcome.provider_metadata["user_agent"] == USER_AGENT
    assert outcome.provider_metadata["cli_version"] == VERSION
    assert outcome.provider_metadata["thread_id"] == THREAD_ID
    assert outcome.provider_metadata["turn_id"] == TURN_ID
    assert outcome.provider_metadata["warning_notifications"] == 1
    assert outcome.provider_metadata["retry_error_notifications"] == 1
    assert "warning before timeout" not in repr(outcome.provider_metadata)
    assert secret_retry_message not in repr(outcome)
    assert "cancelled_by_runtime" not in outcome.provider_metadata
    assert process.close_calls == 1


def test_shared_process_timeout_is_authoritative_over_a_complete_stream(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        _successful_stream(),
        termination_reason="timeout",
    )
    session, _opener = _session(process, bound_capability, timeout_s=23)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "timeout"
    assert outcome.final_text == "done"
    assert outcome.provider_metadata["timeout_s"] == 23
    assert outcome.provider_metadata["partial_stream"] is True
    assert process.close_calls == 1


@pytest.mark.parametrize("termination_reason", ["cancelled", "timeout"])
def test_pre_initialize_interruption_does_not_claim_unobserved_runtime_identity(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    termination_reason: str,
) -> None:
    process = _FakeManagedProcess([None], termination_reason=termination_reason)
    session, _opener = _session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == termination_reason
    assert outcome.provider_metadata["partial_stream"] is True
    assert outcome.provider_metadata["app_server_initialized"] is False
    assert outcome.provider_metadata["mcp_ready"] is False
    assert "user_agent" not in outcome.provider_metadata
    assert "cli_version" not in outcome.provider_metadata
    if termination_reason == "timeout":
        assert outcome.provider_metadata["timeout_s"] == 600
        assert "cancelled_by_runtime" not in outcome.provider_metadata
    else:
        assert outcome.provider_metadata["cancelled_by_runtime"] is True
        assert "timeout_s" not in outcome.provider_metadata
    assert process.close_calls == 1


def test_pre_launch_cancellation_does_not_spawn_or_claim_runtime_identity(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_successful_stream())
    session, opener = _session(process, bound_capability)
    stop = threading.Event()
    stop.set()

    outcome = session.run(_task(), workspace=tmp_path, cancel=stop)

    assert outcome.termination_reason == "cancelled"
    assert outcome.provider_metadata["partial_stream"] is False
    assert outcome.provider_metadata["app_server_initialized"] is False
    assert outcome.provider_metadata["mcp_ready"] is False
    assert "user_agent" not in outcome.provider_metadata
    assert "cli_version" not in outcome.provider_metadata
    assert opener.calls == []
    assert process.close_calls == 0
    session.close()


def test_launch_cancellation_race_returns_the_same_typed_outcome(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    stop = threading.Event()

    def cancelled_opener(
        _argv: Sequence[str],
        *,
        workspace: Path,
        timeout_s: float,
        env: Mapping[str, str] | None,
        cancel: threading.Event | None = None,
    ) -> _FakeManagedProcess:
        del workspace, timeout_s, env
        assert cancel is stop
        stop.set()
        raise CliProcessLaunchCancelled("interactive CLI process was cancelled before launch")

    session, _unused = _session(
        _FakeManagedProcess(_successful_stream()),
        bound_capability,
        process_opener=cancelled_opener,
    )

    outcome = session.run(_task(), workspace=tmp_path, cancel=stop)

    assert outcome.termination_reason == "cancelled"
    assert outcome.provider_metadata["partial_stream"] is False
    assert outcome.provider_metadata["app_server_initialized"] is False
    assert outcome.provider_metadata["mcp_ready"] is False
    assert "user_agent" not in outcome.provider_metadata
    assert "cli_version" not in outcome.provider_metadata
    session.close()


@pytest.mark.parametrize("termination_reason", ["cancelled", "timeout"])
def test_interruption_verdict_does_not_hide_a_malformed_completed_record(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    termination_reason: str,
) -> None:
    process = _FakeManagedProcess(["{not json"], termination_reason=termination_reason)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="malformed JSON"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_real_app_server_cancellation_reaps_its_complete_process_group(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    pid_path = tmp_path / "app-server-pids"
    ready_path = tmp_path / "app-server-ready"
    script = r"""
import json
import os
import pathlib
import subprocess
import sys
import time

pid_path = pathlib.Path(sys.argv[1])
ready_path = pathlib.Path(sys.argv[2])
version, user_agent, model, thread_id, turn_id, server_name, bwrap_warning = sys.argv[3:]

def receive():
    return json.loads(sys.stdin.readline())

def emit(message):
    if "method" in message and "id" not in message:
        message["emittedAtMs"] = 1
    print(json.dumps(message, separators=(",", ":")), flush=True)

initialize = receive()
emit({
    "id": initialize["id"],
    "result": {
        "codexHome": "/home/agent/.codex",
        "platformFamily": "unix",
        "platformOs": "linux",
        "userAgent": user_agent,
    },
})
receive()
emit({
    "method": "configWarning",
    "params": {"summary": bwrap_warning, "details": None},
})
thread_start = receive()
thread = {
    "id": thread_id,
    "cliVersion": version,
    "modelProvider": "alphaapollo",
    "cwd": "/workspace",
    "ephemeral": True,
}
emit({
    "method": "mcpServer/startupStatus/updated",
    "params": {
        "name": server_name,
        "status": "starting",
        "threadId": thread_id,
        "error": None,
        "failureReason": None,
    },
})
emit({
    "id": thread_start["id"],
    "result": {"thread": thread, "model": model, "modelProvider": "alphaapollo"},
})
emit({"method": "thread/started", "params": {"thread": thread}})
emit({
    "method": "mcpServer/startupStatus/updated",
    "params": {
        "name": server_name,
        "status": "ready",
        "threadId": thread_id,
        "error": None,
        "failureReason": None,
    },
})
turn_start = receive()
turn = {"id": turn_id, "status": "inProgress", "items": []}
emit({"id": turn_start["id"], "result": {"turn": turn}})
emit({
    "method": "turn/started",
    "params": {"threadId": thread_id, "turn": turn},
})
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
pid_path.write_text(f"{os.getpid()}\n{child.pid}\n")
ready_path.write_text("ready")
time.sleep(60)
"""
    stop = threading.Event()
    session = CodexAppServerSession(
        model=MODEL,
        auth_mode="api_key",
        expected_version=VERSION,
        expected_user_agent=USER_AGENT,
        launch_argv=(
            sys.executable,
            "-u",
            "-c",
            script,
            str(pid_path),
            str(ready_path),
            VERSION,
            USER_AGENT,
            MODEL,
            THREAD_ID,
            TURN_ID,
            BRIDGE_SERVER_NAME,
            BWRAP_CONFIG_WARNING,
        ),
        process_opener=open_cli_process,
        timeout_s=30,
    )
    session.bind_environment_capability(**bound_capability)
    outcomes: list[ExternalRunOutcome] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            outcomes.append(session.run(_task(), workspace=tmp_path, cancel=stop))
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    pids: tuple[int, ...] = ()
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                pids = tuple(int(line) for line in pid_path.read_text().splitlines())
            except (FileNotFoundError, ValueError):
                time.sleep(0.01)
                continue
            if ready_path.exists() and len(pids) == 2:
                break
        assert ready_path.exists() and len(pids) == 2

        stop.set()
        worker.join(timeout=5)

        assert not worker.is_alive()
        assert errors == []
        assert len(outcomes) == 1
        assert outcomes[0].termination_reason == "cancelled"
        assert outcomes[0].provider_metadata["cancelled_by_runtime"] is True
        assert outcomes[0].provider_metadata["app_server_initialized"] is True
        assert outcomes[0].provider_metadata["mcp_ready"] is True
        assert all(_pid_exited(pid, timeout_s=5) for pid in pids)
    finally:
        stop.set()
        session.close()
        worker.join(timeout=5)


def test_real_app_server_timeout_reaps_its_complete_process_group(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    pid_path = tmp_path / "timed-out-app-server-pids"
    script = r"""
import json
import os
import pathlib
import subprocess
import sys
import time

pid_path = pathlib.Path(sys.argv[1])
user_agent = sys.argv[2]

initialize = json.loads(sys.stdin.readline())
print(json.dumps({
    "id": initialize["id"],
    "result": {
        "codexHome": "/home/agent/.codex",
        "platformFamily": "unix",
        "platformOs": "linux",
        "userAgent": user_agent,
    },
}, separators=(",", ":")), flush=True)
json.loads(sys.stdin.readline())
json.loads(sys.stdin.readline())
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
pid_path.write_text(f"{os.getpid()}\n{child.pid}\n")
time.sleep(60)
"""
    session = CodexAppServerSession(
        model=MODEL,
        auth_mode="api_key",
        expected_version=VERSION,
        expected_user_agent=USER_AGENT,
        launch_argv=(
            sys.executable,
            "-u",
            "-c",
            script,
            str(pid_path),
            USER_AGENT,
        ),
        process_opener=open_cli_process,
        timeout_s=2,
    )
    session.bind_environment_capability(**bound_capability)

    try:
        outcome = session.run(_task(), workspace=tmp_path)
    finally:
        # ManagedCliProcess remains the only signal/reap owner even if an
        # assertion below fails; the test never sends a raw cleanup signal.
        session.close()

    pids = tuple(int(line) for line in pid_path.read_text().splitlines())
    assert len(pids) == 2
    assert outcome.termination_reason == "timeout"
    assert outcome.provider_metadata["timeout_s"] == 2
    assert outcome.provider_metadata["partial_stream"] is True
    assert outcome.provider_metadata["app_server_initialized"] is True
    assert outcome.provider_metadata["mcp_ready"] is False
    assert outcome.provider_metadata["user_agent"] == USER_AGENT
    assert "cli_version" not in outcome.provider_metadata
    assert "cancelled_by_runtime" not in outcome.provider_metadata
    assert all(_pid_exited(pid, timeout_s=5) for pid in pids)


def _pid_exited(pid: int, *, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize(
    "response, message",
    [
        ({**_initialize_response(), "id": 9}, "response id"),
        (_initialize_response(user_agent="other"), "userAgent"),
    ],
)
def test_app_server_rejects_initialize_identity_drift_before_thread_start(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    response: Mapping[str, Any],
    message: str,
) -> None:
    process = _FakeManagedProcess([_line(response)])
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match=message):
        session.run(_task(), workspace=tmp_path)

    assert [json.loads(line)["method"] for line in process.writes] == ["initialize"]
    assert process.close_calls == 1


def test_app_server_rejects_cli_version_before_robot_turn(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        [_line(_initialize_response()), _line(_thread_response(version="wrong"))]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="cliVersion"):
        session.run(_task(), workspace=tmp_path)

    assert [json.loads(line)["method"] for line in process.writes] == [
        "initialize",
        "initialized",
        "thread/start",
    ]
    assert process.close_calls == 1


@pytest.mark.parametrize(
    ("failed_fields", "expected_content"),
    [
        (
            {
                "result": {
                    "content": [{"type": "text", "text": "action budget exhausted"}],
                    "structuredContent": {"ok": False},
                },
                "error": None,
            },
            "action budget exhausted",
        ),
        (
            {"result": None, "error": {"message": "bridge transport lost"}},
            "bridge transport lost",
        ),
    ],
)
def test_app_server_projects_mcp_failures_and_allows_codex_to_recover(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
    failed_fields: Mapping[str, Any],
    expected_content: str,
) -> None:
    started, completed = _mcp_items()
    completed = {
        **completed,
        "status": "failed",
        **failed_fields,
    }
    agent_started, agent_completed = _agent_items()
    process = _FakeManagedProcess(
        [
            *_protocol_prefix(),
            _line(_item_notification("item/started", started)),
            _line(_item_notification("item/completed", completed)),
            _line(_item_notification("item/started", agent_started)),
            _line(_item_notification("item/completed", agent_completed)),
            _line(_usage_notification()),
            _line(_turn_completed((agent_completed,))),
        ]
    )
    session, _opener = _session(process, bound_capability)

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.final_text == "done"
    assert [event.kind for event in outcome.events] == ["tool_call", "tool_result", "message"]
    assert outcome.events[1].content == expected_content
    assert outcome.events[1].failed is True
    assert outcome.events[1].raw == completed
    assert process.close_calls == 1


def test_app_server_rejects_incoherent_failed_mcp_result_and_reaps(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    started, completed = _mcp_items()
    completed = {**completed, "status": "failed", "error": {"message": "bridge lost"}}
    process = _FakeManagedProcess(
        [
            *_protocol_prefix(),
            _line(_item_notification("item/started", started)),
            _line(_item_notification("item/completed", completed)),
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="failed.*both result and error"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_requires_mcp_ready_before_turn_request(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(
        [
            _line(_initialize_response()),
            _line(_thread_response()),
            _line(_thread_started()),
            None,
        ]
    )
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="unexpected EOF"):
        session.run(_task(), workspace=tmp_path)

    assert [json.loads(line)["method"] for line in process.writes] == [
        "initialize",
        "initialized",
        "thread/start",
    ]
    assert process.close_calls == 1


def test_app_server_fails_closed_when_reaping_is_incomplete(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess(_successful_stream(), cleanup_incomplete=True)
    session, _opener = _session(process, bound_capability)

    with pytest.raises(CodexAppServerError, match="cleanup did not complete"):
        session.run(_task(), workspace=tmp_path)

    assert process.close_calls == 1


def test_app_server_preserves_primary_failure_without_pep678_notes(
    bound_capability: Mapping[str, Any],
) -> None:
    class _LegacyFailure(RuntimeError):
        add_note = None

    primary = _LegacyFailure("legacy primary")
    process = _FakeManagedProcess(
        [],
        close_error=RuntimeError("cleanup also failed"),
    )
    session, _opener = _session(process, bound_capability)

    session._finish_process(process, primary_error=primary)

    assert process.close_calls == 1


def test_capability_requires_exact_catalog_order_and_digest(
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess([])
    opener = _FakeOpener(process)
    session = CodexAppServerSession(
        model=MODEL,
        auth_mode="api_key",
        expected_version=VERSION,
        expected_user_agent=USER_AGENT,
        process_opener=opener,
    )
    reversed_capability = {
        **dict(bound_capability),
        "tools": tuple(reversed(bound_capability["tools"])),
    }

    with pytest.raises(ValueError, match="canonical order"):
        session.bind_environment_capability(**reversed_capability)

    wrong_digest = {**dict(bound_capability), "schema_sha256": "0" * 64}
    with pytest.raises(ValueError, match="digest"):
        session.bind_environment_capability(**wrong_digest)
    assert opener.calls == []


def test_task_must_grant_all_nine_tools_before_process_start(
    tmp_path: Path,
    bound_capability: Mapping[str, Any],
) -> None:
    process = _FakeManagedProcess([])
    session, opener = _session(process, bound_capability)

    with pytest.raises(ValueError, match="grant exactly"):
        session.run(_task(tools=EVALUATION_TOOL_IDS[:-1]), workspace=tmp_path)

    assert opener.calls == []


def test_model_proxy_url_cannot_carry_credentials_or_leave_loopback() -> None:
    for url in (
        "https://127.0.0.1:8787/v1",
        "http://proxy:8787/v1",
        "http://key@127.0.0.1:8787/v1",
        "http://127.0.0.1:8787/other",
    ):
        with pytest.raises(ValueError, match="model_proxy_url"):
            CodexAppServerSession(
                model=MODEL,
                auth_mode="api_key",
                expected_version=VERSION,
                expected_user_agent=USER_AGENT,
                model_proxy_url=url,
            )
