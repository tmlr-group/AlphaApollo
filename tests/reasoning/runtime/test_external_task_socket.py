# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import io
import json
import os
import socket
import stat
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.environment.base import EnvironmentInitResult, EnvironmentTransition
from alphaapollo.common.execution.tools.base import ExecutionContext
from alphaapollo.common.generation.base import ToolCall
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    RuntimeEnvironmentTaskSocket,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_INSTRUCTIONS,
    BRIDGE_MODULE,
    alphaapollo_bridge,
    canonical_mcp_tool_catalog,
    mcp_tool_schema_sha256,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_server import (
    MCP_PROTOCOL_VERSION,
    MCPTaskSocketEndpoint,
    serve_stdio_task_socket,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    TASK_SOCKET_DESCRIPTOR_NAME,
    AuthenticatedTaskSocketClient,
    AuthenticatedTaskSocketServer,
    TaskSocketDescriptor,
    TaskSocketFrameTooLarge,
    TaskSocketProtocolError,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalEvent,
    ExternalRunOutcome,
)


class _EchoHandler:
    def handle_message(self, message: Mapping[str, Any]) -> dict[str, Any]:
        return {"echo": dict(message)}


def _initialize(client: AuthenticatedTaskSocketClient) -> None:
    initialized = client.request(
        {
            "jsonrpc": "2.0",
            "id": "initialize",
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "clientInfo": {"name": "task-socket-test", "version": "1"},
                "capabilities": {},
            },
        }
    )
    assert initialized["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert initialized["result"]["instructions"] == BRIDGE_INSTRUCTIONS
    client.send_message(
        {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {"_meta": {"test": "initialized"}},
        }
    )


def _request(client: AuthenticatedTaskSocketClient, request_id: str, method: str, **params: Any):
    message = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": params,
    }
    response = client.request(message)
    if method == "tools/call":
        acknowledgement = client.request(_delivery_ack(request_id, status="ok"))
        assert acknowledgement["id"] == f"delivery-{request_id}"
        assert acknowledgement["result"] == {}
    return response


def _delivery_ack(request_id: Any, *, status: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": f"delivery-{request_id}",
        "method": "alphaapollo/tool-result-delivered",
        "params": {"requestId": request_id, "status": status},
    }


@pytest.mark.parametrize(
    "params",
    (
        {"protocolVersion": MCP_PROTOCOL_VERSION},
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": [],
            "clientInfo": {"name": "peer", "version": "1"},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"roots": {"listChanged": "yes"}},
            "clientInfo": {"name": "peer", "version": "1"},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"experimental": {"vendor/feature": []}},
            "clientInfo": {"name": "peer", "version": "1"},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"sampling": {"context": True}},
            "clientInfo": {"name": "peer", "version": "1"},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"tasks": {"requests": {"sampling": {"createMessage": False}}}},
            "clientInfo": {"name": "peer", "version": "1"},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "peer"},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "peer", "version": 1},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {
                "name": "peer",
                "version": "1",
                "icons": [{"src": "icon.png", "theme": []}],
            },
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "peer", "version": "1"},
            "_meta": {"progressToken": None},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "peer", "version": "1"},
            "_meta": {"progressToken": 1.5},
        },
    ),
)
def test_malformed_initialize_cannot_reach_an_environment_action(
    params: Mapping[str, Any],
) -> None:
    class _Bridge:
        def dispatch(self, _action: Any, _context: Any) -> None:
            raise AssertionError("malformed initialization must not dispatch a tool")

    session = MCPTaskSocketEndpoint(
        _Bridge(),  # type: ignore[arg-type]
        ExecutionContext(session_id="malformed-initialize"),
        tool_ids=("bash",),
    ).open_connection()
    rejected = session.handle_message(
        {
            "jsonrpc": "2.0",
            "id": "initialize",
            "method": "initialize",
            "params": params,
        }
    )
    assert rejected is not None
    assert rejected["error"]["code"] == -32602

    with pytest.raises(ValueError, match="out of sequence"):
        session.handle_message(
            {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {},
            }
        )
    tool_call = session.handle_message(
        {
            "jsonrpc": "2.0",
            "id": "must-not-run",
            "method": "tools/call",
            "params": {"name": "bash", "arguments": {"command": "move"}},
        }
    )
    assert tool_call is not None
    assert tool_call["error"]["code"] == -32600


def test_initialize_accepts_schema_shaped_capabilities_and_metadata() -> None:
    class _Bridge:
        def dispatch(self, _action: Any, _context: Any) -> None:
            raise AssertionError("the handshake must not dispatch a tool")

    session = MCPTaskSocketEndpoint(
        _Bridge(),  # type: ignore[arg-type]
        ExecutionContext(session_id="schema-initialize"),
        tool_ids=("bash",),
    ).open_connection()
    initialized = session.handle_message(
        {
            "jsonrpc": "2.0",
            "id": "initialize",
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "experimental": {"vendor/feature": {}},
                    "roots": {"listChanged": False},
                    "sampling": {"context": {}, "tools": {}},
                    "elicitation": {"form": {}, "url": {}},
                    "tasks": {
                        "list": {},
                        "cancel": {},
                        "requests": {
                            "sampling": {"createMessage": {}},
                            "elicitation": {"create": {}},
                        },
                    },
                    "vendor/future": ["the schema is intentionally open"],
                },
                "clientInfo": {
                    "name": "peer",
                    "version": "1",
                    "title": "Peer",
                    "icons": [
                        {
                            "src": "data:image/png;base64,AA==",
                            "mimeType": "image/png",
                            "sizes": ["16x16"],
                            "theme": "dark",
                        }
                    ],
                },
                "_meta": {"progressToken": "initialize-progress"},
            },
        }
    )
    assert initialized is not None
    assert initialized["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert (
        session.handle_message(
            {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {"_meta": {"vendor/trace": "ready"}},
            }
        )
        is None
    )
    assert session.handle_message(
        {"jsonrpc": "2.0", "id": "ping", "method": "ping", "params": {}}
    ) == {"jsonrpc": "2.0", "id": "ping", "result": {}}


def test_authenticated_task_socket_is_private_episode_owned_and_idempotent(
    tmp_path: Path,
) -> None:
    descriptor_path = tmp_path / TASK_SOCKET_DESCRIPTOR_NAME
    owner = AuthenticatedTaskSocketServer(
        episode_id="episode-一",
        descriptor_path=descriptor_path,
        handler_factory=_EchoHandler,
    )
    descriptor = TaskSocketDescriptor.read(
        descriptor_path,
        expected_episode_id="episode-一",
    )
    try:
        descriptor_stat = descriptor_path.lstat()
        socket_stat = owner.socket_path.stat()
        assert stat.S_IMODE(descriptor_stat.st_mode) == 0o600
        assert stat.S_IMODE(socket_stat.st_mode) == 0o600
        assert stat.S_ISSOCK(socket_stat.st_mode)
        assert descriptor.owner_uid == os.geteuid() == descriptor_stat.st_uid == socket_stat.st_uid
        assert "token=" not in repr(descriptor)

        with AuthenticatedTaskSocketClient(
            descriptor_path,
            expected_episode_id="episode-一",
        ) as client:
            assert client.request({"value": 7}) == {"echo": {"value": 7}}

        with pytest.raises(TaskSocketProtocolError, match="another Episode"):
            TaskSocketDescriptor.read(
                descriptor_path,
                expected_episode_id="episode-二",
            )
    finally:
        owner.close()
        owner.close()

    assert not descriptor_path.exists()
    assert not owner.socket_path.exists()
    assert owner.is_alive is False
    assert owner.errors == ()


def test_cross_episode_credentials_are_rejected_without_poisoning_the_owner(
    tmp_path: Path,
) -> None:
    first = AuthenticatedTaskSocketServer(
        episode_id="episode-one",
        descriptor_path=tmp_path / "one.json",
        socket_path=tmp_path / "one.sock",
        handler_factory=_EchoHandler,
    )
    second = AuthenticatedTaskSocketServer(
        episode_id="episode-two",
        descriptor_path=tmp_path / "two.json",
        socket_path=tmp_path / "two.sock",
        handler_factory=_EchoHandler,
    )
    try:
        with pytest.raises(TaskSocketProtocolError, match="authentication failed"):
            AuthenticatedTaskSocketClient(
                second.descriptor_path,
                expected_episode_id="episode-two",
                socket_path=first.descriptor.socket_path,
            )

        with AuthenticatedTaskSocketClient(
            first.descriptor_path,
            expected_episode_id="episode-one",
        ) as client:
            assert client.request({"owned": True}) == {"echo": {"owned": True}}
    finally:
        first.close()
        second.close()

    assert first.rejected_authentications == 1
    assert first.errors == ()


def test_task_socket_rejects_duplicate_auth_and_application_keys(tmp_path: Path) -> None:
    owner = AuthenticatedTaskSocketServer(
        episode_id="duplicate-keys",
        descriptor_path=tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        handler_factory=_EchoHandler,
    )
    descriptor = owner.descriptor
    authentication = {
        "kind": "alphaapollo-task-socket-auth",
        "version": descriptor.version,
        "episode_id": descriptor.episode_id,
        "owner_uid": descriptor.owner_uid,
        "token": descriptor.token,
    }
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as rejected:
            rejected.connect(descriptor.socket_path)
            duplicate_auth = json.dumps(authentication)[:-1] + (
                f',"token":{json.dumps(descriptor.token)}}}'
            )
            rejected.sendall(duplicate_auth.encode() + b"\n")
            with rejected.makefile("rb") as reader:
                reply = json.loads(reader.readline())
            assert reply["status"] == "rejected"

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(descriptor.socket_path)
            connection.sendall(json.dumps(authentication).encode() + b"\n")
            with connection.makefile("rb") as reader:
                reply = json.loads(reader.readline())
            assert reply["status"] == "ok"
            connection.sendall(b'{"nested":{"value":1,"value":2}}\n')

        deadline = time.monotonic() + 2.0
        while not owner.errors and time.monotonic() < deadline:
            time.sleep(0.01)
        assert owner.rejected_authentications == 1
        assert len(owner.errors) == 1
        assert isinstance(owner.errors[0], TaskSocketProtocolError)
    finally:
        owner.close()


def test_task_socket_bounds_responses_and_fails_closed(tmp_path: Path) -> None:
    class _Oversized:
        def handle_message(self, _message: Mapping[str, Any]) -> dict[str, Any]:
            return {"content": "x" * 1000}

    owner = AuthenticatedTaskSocketServer(
        episode_id="bounded",
        descriptor_path=tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        handler_factory=_Oversized,
        max_message_bytes=256,
    )
    try:
        with AuthenticatedTaskSocketClient(
            owner.descriptor_path,
            expected_episode_id="bounded",
            max_message_bytes=256,
        ) as client:
            with pytest.raises((EOFError, ConnectionError, OSError)):
                client.request({"small": True})
        deadline = time.monotonic() + 2.0
        while not owner.errors and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(owner.errors) == 1
        assert isinstance(owner.errors[0], TaskSocketFrameTooLarge)
    finally:
        owner.close()


def test_task_socket_caps_authenticated_connections_without_leaking_workers(
    tmp_path: Path,
) -> None:
    owner = AuthenticatedTaskSocketServer(
        episode_id="connection-cap",
        descriptor_path=tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        handler_factory=_EchoHandler,
        max_connections=2,
        idle_timeout_s=2.0,
    )
    clients: list[AuthenticatedTaskSocketClient] = []
    try:
        for _ in range(2):
            clients.append(
                AuthenticatedTaskSocketClient(
                    owner.descriptor_path,
                    expected_episode_id="connection-cap",
                )
            )
        with pytest.raises((EOFError, ConnectionError, OSError, TaskSocketProtocolError)):
            AuthenticatedTaskSocketClient(
                owner.descriptor_path,
                expected_episode_id="connection-cap",
            )
    finally:
        for client in clients:
            client.close()
        owner.close()

    assert owner.is_alive is False
    assert owner.errors == ()


def test_task_socket_idle_timeout_fails_a_pending_action_delivery(tmp_path: Path) -> None:
    class _Result:
        action_attempted = True

        def observation_payload(self) -> dict[str, Any]:
            return {"ok": True, "content": "moved"}

    class _Bridge:
        def __init__(self) -> None:
            self.delivery_failures: list[BaseException] = []

        def dispatch(self, _action: Any, _context: Any) -> _Result:
            return _Result()

        def task_delivery_failed(
            self,
            exc: BaseException,
            *,
            action_attempted: bool,
        ) -> None:
            assert action_attempted is True
            self.delivery_failures.append(exc)

    bridge = _Bridge()
    endpoint = MCPTaskSocketEndpoint(
        bridge,  # type: ignore[arg-type]
        ExecutionContext(session_id="idle-timeout"),
        tool_ids=("bash",),
    )
    owner = AuthenticatedTaskSocketServer(
        episode_id="idle-timeout",
        descriptor_path=tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        handler_factory=endpoint.open_connection,
        idle_timeout_s=0.05,
    )
    client = AuthenticatedTaskSocketClient(
        owner.descriptor_path,
        expected_episode_id="idle-timeout",
    )
    try:
        _initialize(client)
        response = client.request(
            {
                "jsonrpc": "2.0",
                "id": "unacknowledged",
                "method": "tools/call",
                "params": {"name": "bash", "arguments": {"command": "move"}},
            }
        )
        assert response["result"]["structuredContent"]["ok"] is True
        deadline = time.monotonic() + 2.0
        while not bridge.delivery_failures and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(bridge.delivery_failures) == 1
        assert "before confirming" in str(bridge.delivery_failures[0])
    finally:
        client.close()
        owner.close()

    assert owner.is_alive is False
    assert any(isinstance(error, TimeoutError) for error in owner.errors)


def test_runtime_environment_serves_standard_mcp_and_latches_terminal(
    tmp_path: Path,
) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions: list[Mapping[str, Any]] = []

        def step(self, action: Mapping[str, Any]) -> EnvironmentTransition:
            self.actions.append(action)
            function = action["function"]
            tool_id = function["name"]
            arguments = function["arguments"]
            if tool_id != "bash":
                return EnvironmentTransition(
                    observation="unknown",
                    reward=0.0,
                    done=False,
                    env_action_valid=False,
                    metadata={"observation": {"error_code": "unknown_tool"}},
                )
            if not isinstance(arguments.get("command"), str):
                return EnvironmentTransition(
                    observation="invalid",
                    reward=0.0,
                    done=False,
                    env_action_valid=False,
                    metadata={"observation": {"error_code": "invalid_arguments"}},
                )
            return EnvironmentTransition(
                observation='<tool_response>\n{"ok": true, "content": "done"}\n</tool_response>',
                reward=1.0,
                done=True,
                success=True,
                termination_reason="task_success",
            )

    environment = _Environment()
    notified: list[str] = []
    owner = RuntimeEnvironmentTaskSocket(
        environment,
        tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        episode_id="robot-episode",
        tool_ids=("bash",),
        on_terminal=notified.append,
    )
    try:
        with AuthenticatedTaskSocketClient(
            owner.descriptor_path,
            expected_episode_id="robot-episode",
        ) as client:
            _initialize(client)
            listed = _request(
                client,
                "list",
                "tools/list",
                _meta={"progressToken": "list-tools"},
            )
            tools = listed["result"]["tools"]
            assert [tool["name"] for tool in tools] == ["bash"]
            assert listed["result"]["_meta"]["alphaapollo/schema_sha256"] == (owner.schema_sha256)
            assert owner.schema_sha256 == mcp_tool_schema_sha256(tools)

            malformed_list_metadata = _request(
                client,
                "malformed-list-metadata",
                "tools/list",
                _meta=[],
            )
            assert malformed_list_metadata["error"]["code"] == -32602
            assert malformed_list_metadata["error"]["message"] == (
                "MCP tools/list _meta must be an object"
            )
            paginated_list = _request(
                client,
                "paginated-list",
                "tools/list",
                cursor="unexpected-page",
            )
            assert paginated_list["error"]["code"] == -32602
            unknown_list_parameter = _request(
                client,
                "unknown-list-parameter",
                "tools/list",
                _meta={},
                unexpected=True,
            )
            assert unknown_list_parameter["error"]["code"] == -32602

            unknown_method = _request(client, "unknown-method", "resources/list")
            assert unknown_method["error"]["code"] == -32601
            malformed_call = _request(
                client,
                "malformed",
                "tools/call",
                name="bash",
                arguments=[],
            )
            assert malformed_call["error"]["code"] == -32602
            assert environment.actions == []

            unknown_tool = _request(
                client,
                "unknown-tool",
                "tools/call",
                name="not-granted",
                arguments={},
            )
            assert unknown_tool["error"]["code"] == -32602
            assert "not in this Episode catalog" in unknown_tool["error"]["message"]
            assert environment.actions == []
            invalid_arguments = _request(
                client,
                "invalid-arguments",
                "tools/call",
                name="bash",
                arguments={"command": 17},
            )
            assert invalid_arguments["result"]["structuredContent"]["error"] == {
                "code": "invalid_arguments"
            }

            completed = _request(
                client,
                "complete",
                "tools/call",
                name="bash",
                arguments={"command": "finish"},
            )
            assert completed["result"]["structuredContent"] == {
                "ok": True,
                "content": "done",
            }
            assert notified == ["task_success"]

            rejected = _request(
                client,
                "post-terminal",
                "tools/call",
                name="bash",
                arguments={"command": "again"},
            )
            error = rejected["result"]["structuredContent"]["error"]
            assert error["code"] == "environment_terminated"
            assert error["retryable"] is False
            assert error["termination_reason"] == "task_success"
            assert _request(client, "ping", "ping")["result"] == {}
    finally:
        owner.close()

    assert len(environment.actions) == 2
    assert len(owner.transitions) == 2
    assert owner.rejected_post_termination_calls == 1
    assert owner.errors == ()


def test_parallel_mcp_connections_serialize_one_environment(tmp_path: Path) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def step(self, _action: object) -> EnvironmentTransition:
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.04)
            with self.lock:
                self.active -= 1
            return EnvironmentTransition(observation="ok", reward=0.0, done=False)

    environment = _Environment()
    owner = RuntimeEnvironmentTaskSocket(
        environment,
        tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        episode_id="serial",
        tool_ids=("bash",),
    )
    errors: list[BaseException] = []

    def call(index: int) -> None:
        try:
            with AuthenticatedTaskSocketClient(
                owner.descriptor_path,
                expected_episode_id="serial",
            ) as client:
                _initialize(client)
                for _attempt in range(100):
                    result = _request(
                        client,
                        f"call-{index}",
                        "tools/call",
                        name="bash",
                        arguments={"command": "echo hi"},
                    )
                    if "result" in result:
                        assert result["result"]["isError"] is False
                        break
                    assert result["error"] == {
                        "code": -32000,
                        "message": ("Another MCP tool result is awaiting delivery acknowledgement"),
                    }
                    time.sleep(0.005)
                else:
                    raise AssertionError(
                        "parallel MCP call did not acquire the Episode transaction"
                    )
        except BaseException as exc:  # noqa: BLE001 - asserted on the owner thread
            errors.append(exc)

    workers = [threading.Thread(target=call, args=(index,)) for index in range(4)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=5.0)
    finally:
        owner.close()

    assert all(not worker.is_alive() for worker in workers)
    assert errors == []
    assert environment.max_active == 1
    assert len(owner.transitions) == 4


def test_unacknowledged_result_owns_the_episode_across_connections(
    tmp_path: Path,
) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions = 0

        def step(self, _action: object) -> EnvironmentTransition:
            self.actions += 1
            return EnvironmentTransition(observation="moved", reward=0.0, done=False)

    environment = _Environment()
    owner = RuntimeEnvironmentTaskSocket(
        environment,
        tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        episode_id="cross-connection-ack",
        tool_ids=("bash",),
    )
    try:
        with (
            AuthenticatedTaskSocketClient(
                owner.descriptor_path,
                expected_episode_id="cross-connection-ack",
            ) as first,
            AuthenticatedTaskSocketClient(
                owner.descriptor_path,
                expected_episode_id="cross-connection-ack",
            ) as second,
        ):
            _initialize(first)
            _initialize(second)
            initial = first.request(
                {
                    "jsonrpc": "2.0",
                    "id": "first-action",
                    "method": "tools/call",
                    "params": {"name": "bash", "arguments": {"command": "move once"}},
                }
            )
            assert initial["result"]["structuredContent"]["ok"] is True
            assert environment.actions == 1

            forged = second.request(_delivery_ack("first-action", status="ok"))
            assert forged == {
                "jsonrpc": "2.0",
                "id": "delivery-first-action",
                "result": {},
            }
            overlapping = _request(
                second,
                "overlapping-action",
                "tools/call",
                name="bash",
                arguments={"command": "must not move"},
            )
            assert overlapping["error"] == {
                "code": -32000,
                "message": "Another MCP tool result is awaiting delivery acknowledgement",
            }
            assert environment.actions == 1

            acknowledged = first.request(_delivery_ack("first-action", status="ok"))
            assert acknowledged["id"] == "delivery-first-action"
            assert environment.actions == 1
            after_ack = _request(
                second,
                "after-ack",
                "tools/call",
                name="bash",
                arguments={"command": "move twice"},
            )
            assert after_ack["result"]["structuredContent"]["ok"] is True
            assert environment.actions == 2
    finally:
        owner.close()

    assert len(owner.transitions) == 2
    assert owner.errors == ()


def test_stdio_relay_forwards_unwrapped_mcp_json_rpc_without_an_external_process(
    tmp_path: Path,
) -> None:
    class _Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            raise AssertionError("handshake and discovery must not step the Environment")

    owner = RuntimeEnvironmentTaskSocket(
        _Environment(),
        tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        episode_id="relay",
        tool_ids=("bash",),
    )
    messages = (
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "clientInfo": {"name": "relay", "version": "1"},
                "capabilities": {},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {"_meta": {"progressToken": "list-tools"}},
        },
        {"jsonrpc": "2.0", "id": 3, "method": "ping", "params": {}},
    )
    source = io.BytesIO(
        b"".join(
            json.dumps(message, separators=(",", ":")).encode() + b"\n" for message in messages
        )
    )
    destination = io.BytesIO()
    try:
        serve_stdio_task_socket(
            str(owner.descriptor_path),
            episode_id="relay",
            input_stream=source,
            output_stream=destination,
        )
    finally:
        owner.close()

    responses = [json.loads(line) for line in destination.getvalue().splitlines()]
    assert [response["id"] for response in responses] == [1, 2, 3]
    assert responses[1]["result"]["tools"][0]["name"] == "bash"
    assert responses[2]["result"] == {}


def test_stdio_relay_remains_connected_after_a_tool_result_acknowledgement(
    tmp_path: Path,
) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions: list[Mapping[str, Any]] = []

        def step(self, action: Mapping[str, Any]) -> EnvironmentTransition:
            self.actions.append(action)
            return EnvironmentTransition(observation="moved", reward=0.0, done=False)

    environment = _Environment()
    owner = RuntimeEnvironmentTaskSocket(
        environment,
        tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        episode_id="relay-two-calls",
        tool_ids=("bash",),
    )
    messages = (
        {
            "jsonrpc": "2.0",
            "id": "initialize",
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "clientInfo": {"name": "relay", "version": "1"},
                "capabilities": {},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": "move-once",
            "method": "tools/call",
            "params": {"name": "bash", "arguments": {"command": "move once"}},
        },
        {
            "jsonrpc": "2.0",
            "id": "move-twice",
            "method": "tools/call",
            "params": {"name": "bash", "arguments": {"command": "move twice"}},
        },
    )
    source = io.BytesIO(
        b"".join(
            json.dumps(message, separators=(",", ":")).encode() + b"\n" for message in messages
        )
    )
    destination = io.BytesIO()
    try:
        serve_stdio_task_socket(
            str(owner.descriptor_path),
            episode_id="relay-two-calls",
            input_stream=source,
            output_stream=destination,
        )
    finally:
        owner.close()

    responses = [json.loads(line) for line in destination.getvalue().splitlines()]
    assert [response["id"] for response in responses] == [
        "initialize",
        "move-once",
        "move-twice",
    ]
    assert all(response["result"]["isError"] is False for response in responses[1:])
    assert len(environment.actions) == 2
    assert len(owner.transitions) == 2
    assert owner.errors == ()


def test_mcp_connection_eof_before_delivery_ack_seals_the_action_boundary(
    tmp_path: Path,
) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions = 0

        def step(self, _action: object) -> EnvironmentTransition:
            self.actions += 1
            return EnvironmentTransition(observation="moved", reward=0.0, done=False)

    environment = _Environment()
    owner = RuntimeEnvironmentTaskSocket(
        environment,
        tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        episode_id="missing-ack-eof",
        tool_ids=("bash",),
    )
    client = AuthenticatedTaskSocketClient(
        owner.descriptor_path,
        expected_episode_id="missing-ack-eof",
    )
    retry = AuthenticatedTaskSocketClient(
        owner.descriptor_path,
        expected_episode_id="missing-ack-eof",
    )
    try:
        _initialize(client)
        _initialize(retry)
        response = client.request(
            {
                "jsonrpc": "2.0",
                "id": "moved-once",
                "method": "tools/call",
                "params": {"name": "bash", "arguments": {"command": "move"}},
            }
        )
        assert response["result"]["structuredContent"]["ok"] is True
        blocked = _request(
            retry,
            "blocked-before-eof",
            "tools/call",
            name="bash",
            arguments={"command": "must not move"},
        )
        assert blocked["error"]["code"] == -32000
        assert environment.actions == 1
        client.close()

        deadline = time.monotonic() + 2.0
        while not owner.errors and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(owner.errors) == 1
        assert environment.actions == 1

        rejected = _request(
            retry,
            "would-repeat",
            "tools/call",
            name="bash",
            arguments={"command": "move again"},
        )
        assert rejected["result"]["structuredContent"]["error"]["code"] == (
            "environment_terminated"
        )
        assert environment.actions == 1
        assert len(owner.transitions) == 1
    finally:
        client.close()
        retry.close()
        owner.close()


def test_stdio_relay_reports_a_failed_final_hop_before_it_exits(tmp_path: Path) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions = 0

        def step(self, _action: object) -> EnvironmentTransition:
            self.actions += 1
            return EnvironmentTransition(observation="moved", reward=0.0, done=False)

    class _BrokenToolResultOutput(io.BytesIO):
        def __init__(self) -> None:
            super().__init__()
            self.writes = 0

        def write(self, data: bytes) -> int:
            self.writes += 1
            if self.writes == 2:
                raise BrokenPipeError("stdio client closed")
            return super().write(data)

    environment = _Environment()
    owner = RuntimeEnvironmentTaskSocket(
        environment,
        tmp_path / TASK_SOCKET_DESCRIPTOR_NAME,
        episode_id="negative-delivery-ack",
        tool_ids=("bash",),
    )
    messages = (
        {
            "jsonrpc": "2.0",
            "id": "initialize",
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "clientInfo": {"name": "relay", "version": "1"},
                "capabilities": {},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": "move",
            "method": "tools/call",
            "params": {"name": "bash", "arguments": {"command": "move"}},
        },
    )
    source = io.BytesIO(
        b"".join(
            json.dumps(message, separators=(",", ":")).encode() + b"\n" for message in messages
        )
    )
    try:
        with pytest.raises(BrokenPipeError, match="stdio client closed"):
            serve_stdio_task_socket(
                str(owner.descriptor_path),
                episode_id="negative-delivery-ack",
                input_stream=source,
                output_stream=_BrokenToolResultOutput(),
            )
        deadline = time.monotonic() + 2.0
        while not owner.errors and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(owner.errors) == 1
        assert "could not deliver" in str(owner.errors[0])
        assert environment.actions == 1
        assert len(owner.transitions) == 1
    finally:
        owner.close()


def test_schema_identity_is_canonical_and_task_bridge_wiring_is_closed() -> None:
    first = [
        {"name": "b", "inputSchema": {"properties": {"y": 2, "x": 1}}},
        {"inputSchema": {}, "name": "a"},
    ]
    reordered = [
        {"name": "a", "inputSchema": {}},
        {"inputSchema": {"properties": {"x": 1, "y": 2}}, "name": "b"},
    ]
    assert canonical_mcp_tool_catalog(first) == canonical_mcp_tool_catalog(reordered)
    assert mcp_tool_schema_sha256(first) == mcp_tool_schema_sha256(reordered)
    assert alphaapollo_bridge(
        tool_ids=("bash",),
        task_socket="/run/alphaapollo/task.json",
        episode_id="episode-7",
    ) == {
        "command": os.sys.executable,
        "args": [
            "-m",
            BRIDGE_MODULE,
            "--task-socket",
            "/run/alphaapollo/task.json",
            "--episode-id",
            "episode-7",
        ],
    }
    with pytest.raises(ValueError, match="provided together"):
        alphaapollo_bridge(task_socket="/run/alphaapollo/task.json")
    with pytest.raises(ValueError, match="mutually exclusive"):
        alphaapollo_bridge(
            task_socket="/run/alphaapollo/task.json",
            episode_id="episode-7",
            environment_socket="legacy.json",
        )


class _RuntimeTaskEnvironment:
    def __init__(self, lifecycle: list[str]) -> None:
        self.lifecycle = lifecycle
        self.actions: list[Mapping[str, Any]] = []
        self.closed = False

    def init(self, _context: object) -> EnvironmentInitResult:
        self.lifecycle.append("environment_init")
        return EnvironmentInitResult(observation=None)

    def step(self, action: Mapping[str, Any]) -> EnvironmentTransition:
        self.lifecycle.append("environment_step")
        self.actions.append(action)
        return EnvironmentTransition(
            observation='<tool_response>\n{"ok": true, "content": "runtime"}\n</tool_response>',
            reward=0.25,
            done=False,
            metadata={"tool_request": {"tool_id": action["function"]["name"]}},
        )

    def close(self) -> None:
        self.lifecycle.append("environment_close")
        self.closed = True


def _runtime_task() -> AgentTask:
    return AgentTask(
        task_id="task-socket-runtime",
        system="system",
        prompt="prompt",
        tools=("bash",),
    )


def test_external_runtime_selects_and_binds_the_task_socket_before_run(
    tmp_path: Path,
) -> None:
    lifecycle: list[str] = []
    capabilities: list[dict[str, Any]] = []
    environments: list[_RuntimeTaskEnvironment] = []

    class _BoundSession:
        def bind_environment_capability(self, **capability: Any) -> None:
            lifecycle.append("bind")
            capabilities.append(capability)
            descriptor_path = capability["descriptor_path"]
            socket_path = capability["socket_path"]
            assert descriptor_path.is_file()
            assert stat.S_IMODE(descriptor_path.stat().st_mode) == 0o600
            assert stat.S_ISSOCK(socket_path.stat().st_mode)
            assert stat.S_IMODE(socket_path.stat().st_mode) == 0o600
            assert capability["schema_sha256"] == mcp_tool_schema_sha256(capability["tools"])

        def run(self, _task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            del workspace
            lifecycle.append("run")
            capability = capabilities[0]
            call = ToolCall(
                id="runtime-call",
                name="bash",
                arguments='{"command": "echo runtime"}',
            )
            with AuthenticatedTaskSocketClient(
                capability["descriptor_path"],
                expected_episode_id=capability["episode_id"],
            ) as client:
                _initialize(client)
                response = _request(
                    client,
                    "runtime-call",
                    "tools/call",
                    name="bash",
                    arguments={"command": "echo runtime"},
                )
            return ExternalRunOutcome(
                final_text="",
                events=(
                    ExternalEvent(kind="tool_call", tool_call=call),
                    ExternalEvent(
                        kind="tool_result",
                        content=json.dumps(
                            response["result"]["structuredContent"],
                            sort_keys=True,
                        ),
                        call_id=call.id,
                        tool_id=call.name,
                    ),
                ),
                termination_reason="external_error",
            )

        def close(self) -> None:
            lifecycle.append("session_close")

    def environment_factory(_task: AgentTask) -> _RuntimeTaskEnvironment:
        environment = _RuntimeTaskEnvironment(lifecycle)
        environments.append(environment)
        return environment

    result = ExternalAgentRuntime(
        _BoundSession,
        agent="generic",
        model="external",
        workspace_root=tmp_path,
        environment_factory=environment_factory,
        environment_capability_transport="mcp_task_socket",
        environment_tool_ids=("bash",),
    ).run(_runtime_task())

    capability = capabilities[0]
    assert lifecycle.index("bind") < lifecycle.index("run") < lifecycle.index("session_close")
    assert environments[0].actions[0]["function"]["name"] == "bash"
    assert environments[0].closed is True
    assert not capability["descriptor_path"].exists()
    assert not capability["socket_path"].exists()
    assert result.metadata["environment"]["transitions"] == 1
    assert result.metadata["environment_capability"] == {
        "transport": "mcp_task_socket",
        "episode_id": capability["episode_id"],
        "schema_sha256": capability["schema_sha256"],
        "tools": ("bash",),
    }


def test_external_runtime_keeps_legacy_transport_as_the_default(tmp_path: Path) -> None:
    lifecycle: list[str] = []
    environment = _RuntimeTaskEnvironment(lifecycle)

    class _LegacySession:
        def bind_environment_capability(self, **_capability: Any) -> None:
            raise AssertionError("the default transport must not bind a task capability")

        def run(self, _task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            lifecycle.append("legacy_run")
            assert (workspace / ENVIRONMENT_SOCKET_NAME).is_file()
            assert not (workspace / TASK_SOCKET_DESCRIPTOR_NAME).exists()
            return ExternalRunOutcome(final_text="", termination_reason="external_error")

        def close(self) -> None:
            lifecycle.append("legacy_close")

    result = ExternalAgentRuntime(
        _LegacySession,
        agent="generic",
        model="external",
        workspace_root=tmp_path,
        environment_factory=lambda _task: environment,
    ).run(_runtime_task())

    assert result.termination_reason == "external_error"
    assert "environment_capability" not in result.metadata
    assert environment.closed is True
    assert lifecycle.index("legacy_run") < lifecycle.index("legacy_close")


@pytest.mark.parametrize("termination_reason", ["timeout", "external_error"])
def test_external_runtime_closes_task_capability_after_session_failure_outcomes(
    tmp_path: Path,
    termination_reason: str,
) -> None:
    capabilities: list[dict[str, Any]] = []
    closed: list[str] = []
    environment = _RuntimeTaskEnvironment([])

    class _FailureSession:
        def bind_environment_capability(self, **capability: Any) -> None:
            capabilities.append(capability)

        def run(self, _task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            del workspace
            return ExternalRunOutcome(
                final_text="provider stopped",
                termination_reason=termination_reason,
            )

        def close(self) -> None:
            closed.append("session")

    result = ExternalAgentRuntime(
        _FailureSession,
        agent="generic",
        model="external",
        workspace_root=tmp_path,
        environment_factory=lambda _task: environment,
        environment_capability_transport="mcp_task_socket",
        environment_tool_ids=("bash",),
    ).run(_runtime_task())

    assert result.termination_reason == termination_reason
    assert closed == ["session"]
    assert environment.closed is True
    assert not capabilities[0]["descriptor_path"].exists()
    assert not capabilities[0]["socket_path"].exists()


def test_task_socket_runtime_does_not_publish_success_when_workspace_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaapollo.reasoning.runtime import external_agent_runtime as runtime_module

    environment = _RuntimeTaskEnvironment([])

    class _SuccessfulSession:
        def bind_environment_capability(self, **_capability: Any) -> None:
            return None

        def run(self, _task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            assert workspace.parent == tmp_path
            return ExternalRunOutcome(final_text="", termination_reason="final")

        def close(self) -> None:
            return None

    def reject_cleanup(path: str | Path, *_args: Any, **_kwargs: Any) -> None:
        raise OSError(f"cannot remove {Path(path).name}")

    monkeypatch.setattr(runtime_module.shutil, "rmtree", reject_cleanup)
    runtime = ExternalAgentRuntime(
        _SuccessfulSession,
        agent="generic",
        model="external",
        workspace_root=tmp_path,
        environment_factory=lambda _task: environment,
        environment_capability_transport="mcp_task_socket",
        environment_tool_ids=("bash",),
    )

    with pytest.raises(RuntimeError, match="strict external-agent workspace cleanup failed"):
        runtime.run(_runtime_task())

    assert environment.closed is True


def test_external_runtime_preserves_primary_failure_without_pep678_notes(
    tmp_path: Path,
) -> None:
    class _LegacyFailure(RuntimeError):
        add_note = None

    primary = _LegacyFailure("legacy execution failed")
    environment = _RuntimeTaskEnvironment([])

    class _FailureSession:
        def bind_environment_capability(self, **_capability: Any) -> None:
            return None

        def run(self, _task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            assert workspace.parent == tmp_path
            raise primary

        def close(self) -> None:
            raise RuntimeError("session cleanup also failed")

    runtime = ExternalAgentRuntime(
        _FailureSession,
        agent="generic",
        model="external",
        workspace_root=tmp_path,
        environment_factory=lambda _task: environment,
        environment_capability_transport="mcp_task_socket",
        environment_tool_ids=("bash",),
    )

    with pytest.raises(_LegacyFailure, match="legacy execution failed") as captured:
        runtime.run(_runtime_task())

    assert captured.value is primary
    assert environment.closed is True


def test_external_runtime_closes_task_capability_when_binding_fails(tmp_path: Path) -> None:
    capabilities: list[dict[str, Any]] = []
    ran: list[bool] = []
    closed: list[bool] = []
    environment = _RuntimeTaskEnvironment([])

    class _BindingFailureSession:
        def bind_environment_capability(self, **capability: Any) -> None:
            capabilities.append(capability)
            raise RuntimeError("capability bind failed")

        def run(self, _task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            del workspace
            ran.append(True)
            raise AssertionError("run must not start after binding fails")

        def close(self) -> None:
            closed.append(True)

    runtime = ExternalAgentRuntime(
        _BindingFailureSession,
        agent="generic",
        model="external",
        workspace_root=tmp_path,
        environment_factory=lambda _task: environment,
        environment_capability_transport="mcp_task_socket",
        environment_tool_ids=("bash",),
    )

    with pytest.raises(RuntimeError, match="capability bind failed"):
        runtime.run(_runtime_task())

    assert ran == []
    assert closed == [True]
    assert environment.closed is True
    assert not capabilities[0]["descriptor_path"].exists()
    assert not capabilities[0]["socket_path"].exists()


def test_task_socket_transport_configuration_is_explicit_and_closed() -> None:
    class _Session:
        def run(self, _task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            del workspace
            return ExternalRunOutcome(final_text="")

        def close(self) -> None:
            return None

    with pytest.raises(ValueError, match="requires environment_factory"):
        ExternalAgentRuntime(
            _Session,
            agent="generic",
            model="external",
            environment_capability_transport="mcp_task_socket",
            environment_tool_ids=("bash",),
        )
    with pytest.raises(ValueError, match="requires environment_tool_ids"):
        ExternalAgentRuntime(
            _Session,
            agent="generic",
            model="external",
            environment_factory=lambda _task: _RuntimeTaskEnvironment([]),
            environment_capability_transport="mcp_task_socket",
        )
    with pytest.raises(ValueError, match="only valid with mcp_task_socket"):
        ExternalAgentRuntime(
            _Session,
            agent="generic",
            model="external",
            environment_factory=lambda _task: _RuntimeTaskEnvironment([]),
            environment_tool_ids=("bash",),
        )
