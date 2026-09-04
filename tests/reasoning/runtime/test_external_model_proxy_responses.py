# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import base64
import json
import os
import queue
import socket
import ssl
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external.agents._codex.relay import (
    StrictResponsesRelay,
)
from alphaapollo.reasoning.runtime.external.bridge import (
    responses_model_proxy as responses_proxy_module,
)
from alphaapollo.reasoning.runtime.external.bridge import task_socket as task_socket_module
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import BRIDGE_INSTRUCTIONS
from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    MODEL_PROXY_DESCRIPTOR_NAME,
    MODEL_PROXY_SOCKET_NAME,
    PROTOCOL_SCOPE,
    PROTOCOL_VERSION,
    RESPONSES_MODEL_BODY_KIND,
    RESPONSES_MODEL_CANCEL_KIND,
    RESPONSES_MODEL_CANCELLED_KIND,
    RESPONSES_MODEL_END_KIND,
    RESPONSES_MODEL_ERROR_KIND,
    RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME,
    RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
    RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
    RESPONSES_MODEL_PROXY_SOCKET_NAME,
    RESPONSES_MODEL_REQUEST_KIND,
    RESPONSES_MODEL_START_KIND,
    FixedHttpResponsesTransport,
    HostModelProxy,
    HostResponsesModelProxy,
    ModelProxyIdentity,
    ResponsesFunctionTool,
    ResponsesModelProxyFatalError,
    ResponsesModelProxyLimits,
    ResponsesUpstreamRequest,
    ResponsesUpstreamResponse,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    AuthenticatedTaskSocketClient,
)

EPISODE_ID = "episode-codex-responses"
MODEL = "gpt-reviewed"
TOOLS = tuple(
    ResponsesFunctionTool(
        name=name,
        description=f"Reviewed {name} tool",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "additionalProperties": False,
        },
    )
    for name in (
        "vla_act",
        "set_gripper",
        "retreat",
        "move_to",
        "rotate_wrist",
        "view_env_state",
        "segment",
        "detect_objects",
        "finish",
    )
)
SSE_BYTES = b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'


class _RecordingTransport:
    def __init__(
        self,
        *,
        chunks: Iterable[bytes] = (SSE_BYTES,),
        status: int = 200,
        headers: tuple[tuple[str, str], ...] = (
            ("Content-Type", "text/event-stream"),
            ("X-Request-Id", "upstream-1"),
        ),
    ) -> None:
        self.requests: list[Any] = []
        self.cancel_events: list[threading.Event] = []
        self.chunks = chunks
        self.status = status
        self.headers = headers
        self.close_calls = 0
        self.response_close_calls = 0

    def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
        self.requests.append(request)
        self.cancel_events.append(cancel)

        def close_response() -> None:
            self.response_close_calls += 1

        return ResponsesUpstreamResponse(
            status=self.status,
            reason="OK" if self.status == 200 else "Bad Request",
            headers=self.headers,
            body=self.chunks,
            close_callback=close_response,
        )

    def close(self) -> None:
        self.close_calls += 1


def _body(
    *,
    model: str = MODEL,
    tools: list[dict[str, Any]] | None = None,
    input_items: list[dict[str, Any]] | None = None,
    include_instructions: bool = True,
    include_top_level_tools: bool = True,
    extra: dict[str, Any] | None = None,
) -> bytes:
    record: dict[str, Any] = {
        "model": model,
        "input": (
            input_items
            if input_items is not None
            else [{"role": "user", "content": "move the object"}]
        ),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "reasoning": {"effort": "low"},
        "store": False,
        "stream": True,
        "include": ["reasoning.encrypted_content"],
    }
    if include_instructions:
        record["instructions"] = "Use only the evaluation tools."
    if include_top_level_tools:
        record["tools"] = (
            tools if tools is not None else [tool.as_request_record() for tool in TOOLS]
        )
    if extra:
        record.update(extra)
    return json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode()


def _namespace_input(
    *,
    tools: list[dict[str, Any]] | None = None,
    namespaces: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    environment_namespace = {
        "type": "namespace",
        "name": "mcp__alphaapollo",
        "description": BRIDGE_INSTRUCTIONS,
        "tools": tools if tools is not None else [tool.as_request_record() for tool in TOOLS],
    }
    return [
        {
            "id": "at_reviewed_environment_catalog",
            "type": "additional_tools",
            "role": "developer",
            "tools": namespaces if namespaces is not None else [environment_namespace],
        },
        {"type": "message", "role": "user", "content": "move the object"},
    ]


def _stock_0151_discovery_input(*, include_search_output: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [
        {
            "id": "at_captured_stock_wrapper",
            "type": "additional_tools",
            "role": "developer",
            "tools": [
                {
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [
                        {
                            "type": "function",
                            "name": "list_mcp_resources",
                            "description": "Lists resources provided by MCP servers.",
                            "strict": False,
                            "parameters": {"type": "object", "properties": {}},
                        },
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Apply a patch.",
                            "format": {"type": "grammar", "syntax": "lark"},
                        },
                    ],
                },
                {
                    "type": "tool_search",
                    "execution": "client",
                    "description": "Searches over deferred tool metadata.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            ],
        },
        {"type": "message", "role": "user", "content": "move the object"},
    ]
    if include_search_output:
        deferred_tools = []
        for tool in reversed(TOOLS):
            record = tool.as_request_record()
            record["defer_loading"] = True
            deferred_tools.append(record)
        items.extend(
            [
                {
                    "type": "tool_search_call",
                    "id": "ts_capture_1",
                    "call_id": "call_capture_search_1",
                    "execution": "client",
                    "status": "completed",
                    "arguments": {
                        "query": "alphaapollo robotics evaluation tools",
                        "limit": 9,
                    },
                },
                {
                    "type": "tool_search_output",
                    "id": "tso_capture_1",
                    "call_id": "call_capture_search_1",
                    "execution": "client",
                    "status": "completed",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "mcp__alphaapollo",
                            "description": "Tools in the mcp__alphaapollo namespace.",
                            "tools": deferred_tools,
                        }
                    ],
                },
            ]
        )
    return items


def _host(
    tmp_path: Path,
    transport: Any,
    *,
    limits: ResponsesModelProxyLimits | None = None,
) -> HostResponsesModelProxy:
    return HostResponsesModelProxy(
        episode_id=EPISODE_ID,
        descriptor_path=tmp_path / RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME,
        model=MODEL,
        tools=TOOLS,
        transport=transport,
        limits=limits,
    )


def _wire(body: bytes, *, request_id: str = "request-1") -> dict[str, Any]:
    return {
        "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
        "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
        "kind": RESPONSES_MODEL_REQUEST_KIND,
        "episode_id": EPISODE_ID,
        "request_id": request_id,
        "method": "POST",
        "path": "/v1/responses",
        "headers": [
            ["accept", "text/event-stream"],
            ["content-type", "application/json"],
            ["originator", "Codex Desktop"],
            ["x-client-request-id", "sandbox-visible-id"],
        ],
        "body_base64": base64.b64encode(body).decode("ascii"),
    }


def _cancel_wire(request_id: str) -> dict[str, Any]:
    return {
        "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
        "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
        "kind": RESPONSES_MODEL_CANCEL_KIND,
        "episode_id": EPISODE_ID,
        "request_id": request_id,
    }


def _client(host: HostResponsesModelProxy) -> AuthenticatedTaskSocketClient:
    return AuthenticatedTaskSocketClient(
        host.descriptor_path,
        expected_episode_id=EPISODE_ID,
        max_message_bytes=host.max_frame_bytes,
    )


def _read_frames(client: AuthenticatedTaskSocketClient) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    while True:
        frame = client.receive_message()
        assert frame["version"] == RESPONSES_MODEL_PROXY_PROTOCOL_VERSION
        assert frame["scope"] == RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE
        frames.append(frame)
        if frame["kind"] in {RESPONSES_MODEL_END_KIND, RESPONSES_MODEL_ERROR_KIND}:
            return frames


def _wait_for_active_responses_requests(
    host: HostResponsesModelProxy,
    expected: int,
) -> None:
    deadline = time.monotonic() + 2
    active_requests = -1
    while time.monotonic() < deadline:
        with host._lock:  # noqa: SLF001 - assert the request-lifecycle contract
            active_requests = len(host._active)  # noqa: SLF001
        if active_requests == expected:
            return
        time.sleep(0.005)
    assert active_requests == expected


def _start_relay_request(
    relay: StrictResponsesRelay,
    body: bytes,
) -> tuple[socket.socket, threading.Thread, list[BaseException]]:
    peer, client = socket.socketpair()
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            with peer:
                relay.handle_connection(peer)
        except BaseException as exc:  # noqa: BLE001 - asserted by caller
            errors.append(exc)

    thread = threading.Thread(target=serve)
    thread.start()
    client.sendall(_http_request(body))
    return client, thread, errors


def test_v1_and_responses_v2_protocols_are_distinct_and_cannot_mix(
    tmp_path: Path,
) -> None:
    assert (PROTOCOL_VERSION, PROTOCOL_SCOPE) == (1, "bounded-text-image-content")
    assert (
        RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
        RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
    ) == (2, "lossless-responses-http-sse")
    assert MODEL_PROXY_DESCRIPTOR_NAME != RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME
    assert MODEL_PROXY_SOCKET_NAME != RESPONSES_MODEL_PROXY_SOCKET_NAME
    frame_kinds = {
        RESPONSES_MODEL_REQUEST_KIND,
        RESPONSES_MODEL_CANCEL_KIND,
        RESPONSES_MODEL_CANCELLED_KIND,
        RESPONSES_MODEL_START_KIND,
        RESPONSES_MODEL_BODY_KIND,
        RESPONSES_MODEL_END_KIND,
        RESPONSES_MODEL_ERROR_KIND,
    }
    assert frame_kinds == {
        "responses_request",
        "responses_cancel",
        "responses_cancelled",
        "responses_start",
        "responses_body",
        "responses_end",
        "responses_error",
    }
    assert all("codex" not in kind for kind in frame_kinds)

    responses_transport = _RecordingTransport()
    responses_host = _host(tmp_path, responses_transport)
    try:
        with _client(responses_host) as client:
            client.send_message(
                {
                    "version": PROTOCOL_VERSION,
                    "kind": "generate",
                    "episode_id": EPISODE_ID,
                    "identity": {},
                    "request_id": "v1-to-v2",
                    "stream": True,
                    "timeout_ms": 1000,
                    "messages": [],
                }
            )
            [failure] = _read_frames(client)
        assert failure["kind"] == RESPONSES_MODEL_ERROR_KIND
        assert failure["status"] == 403
        assert responses_transport.requests == []
    finally:
        responses_host.close()

    class _V1Provider:
        def __init__(self) -> None:
            self.requests: list[Any] = []
            self.close_calls = 0

        def generate(self, request: Any, _cancel: threading.Event) -> Iterable[Any]:
            self.requests.append(request)
            if False:
                yield None

        def close(self) -> None:
            self.close_calls += 1

    provider = _V1Provider()
    v1_host = HostModelProxy(
        episode_id=EPISODE_ID,
        descriptor_path=tmp_path / MODEL_PROXY_DESCRIPTOR_NAME,
        identity=ModelProxyIdentity(
            provider="reviewed-provider",
            model="reviewed-v1-model",
            endpoint_identity="reviewed-v1-endpoint",
        ),
        provider_handler=provider,
        request_timeout_s=1.0,
    )
    try:
        with AuthenticatedTaskSocketClient(
            v1_host.descriptor_path,
            expected_episode_id=EPISODE_ID,
            max_message_bytes=9 * 1024 * 1024,
        ) as client:
            failure = client.request(_wire(_body(), request_id="v2-to-v1"))
        assert failure["error"]["code"] == "invalid_request"
        assert provider.requests == []
    finally:
        v1_host.close()
    assert provider.close_calls == 1


def _http_request(
    body: bytes,
    *,
    method: str = "POST",
    path: str = "/v1/responses",
    authorization: str = "Bearer sandbox-placeholder-not-provider-key",
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> bytes:
    headers = (
        ("Host", "127.0.0.1:8765"),
        ("Accept", "text/event-stream"),
        ("Content-Type", "application/json"),
        ("Authorization", authorization),
        ("Content-Length", str(len(body))),
        *extra_headers,
    )
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(
        f"{name}: {value}\r\n" for name, value in headers
    )
    return head.encode("latin-1") + b"\r\n" + body


def _relay_request(relay: StrictResponsesRelay, request: bytes) -> bytes:
    peer, client = socket.socketpair()
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            with peer:
                relay.handle_connection(peer)
        except BaseException as exc:  # noqa: BLE001 - asserted by caller
            errors.append(exc)

    thread = threading.Thread(target=serve)
    thread.start()
    with client:
        client.sendall(request)
        response = bytearray()
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            response.extend(chunk)
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert errors == []
    return bytes(response)


def test_real_uds_and_relay_preserve_body_sse_and_safe_headers(tmp_path: Path) -> None:
    transport = _RecordingTransport(
        chunks=(SSE_BYTES[:17], SSE_BYTES[17:]),
        headers=(
            ("Content-Type", "text/event-stream"),
            ("Transfer-Encoding", "chunked"),
            ("Connection", "X-Internal, keep-alive"),
            ("X-Internal", "must-not-cross-relay"),
            ("X-Request-Id", "upstream-1"),
        ),
    )
    body = _body()
    with _host(tmp_path, transport) as host:
        relay = StrictResponsesRelay(
            descriptor_path=host.descriptor_path,
            episode_id=EPISODE_ID,
            limits=ResponsesModelProxyLimits(),
        )
        response = _relay_request(
            relay,
            _http_request(
                body,
                extra_headers=(
                    ("ChatGPT-Account-Id", "sandbox-opaque-account-marker"),
                    ("X-OpenAI-Internal-Codex-Responses-Lite", "sandbox-routing-marker"),
                    ("X-Codex-Turn-State", "provider-sticky-turn-state"),
                ),
            ),
        )

        head, returned_body = response.split(b"\r\n\r\n", 1)
        assert head.startswith(b"HTTP/1.1 200 OK\r\n")
        assert b"Content-Type: text/event-stream" in head
        assert b"X-Request-Id: upstream-1" in head
        assert b"Transfer-Encoding" not in head
        assert b"X-Internal" not in head
        assert b"must-not-cross-relay" not in head
        assert b"Cache-Control" not in head
        assert head.split(b"\r\n") == [
            b"HTTP/1.1 200 OK",
            b"Content-Type: text/event-stream",
            b"X-Request-Id: upstream-1",
            b"Connection: close",
        ]
        assert returned_body == SSE_BYTES

        [upstream_request] = transport.requests
        assert upstream_request.body is body or upstream_request.body == body
        assert upstream_request.body == body
        assert dict(upstream_request.headers) == {
            "accept": "text/event-stream",
            "content-type": "application/json",
            "x-codex-turn-state": "provider-sticky-turn-state",
        }
        assert b"sandbox-placeholder-not-provider-key" not in upstream_request.body
        assert "sandbox-opaque-account-marker" not in repr(upstream_request)
        assert "sandbox-routing-marker" not in repr(upstream_request)

    assert transport.close_calls == 1
    assert transport.response_close_calls == 1


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda record: record.__setitem__("model", "other"), "fixed model"),
        (lambda record: record.__setitem__("provider", "other"), "forbidden"),
        (lambda record: record.__setitem__("prompt", {"id": "pmpt_other"}), "forbidden"),
        (lambda record: record.__setitem__("store", True), "storage"),
        (
            lambda record: record.__setitem__("tool_choice", {"type": "web_search"}),
            "automatic tool choice",
        ),
        (
            lambda record: record["reasoning"].__setitem__("effort", "high"),
            "reviewed low profile",
        ),
        (
            lambda record: record["tools"].append({"type": "web_search"}),
            "reviewed evaluation catalog",
        ),
        (
            lambda record: record["tools"][0].__setitem__("description", "changed"),
            "reviewed catalog",
        ),
        (
            lambda record: record["tools"][0].__setitem__("strict", 0),
            "reviewed catalog",
        ),
    ],
)
def test_host_rejects_identity_tool_and_state_changes_before_upstream(
    tmp_path: Path,
    mutate: Any,
    expected: str,
) -> None:
    transport = _RecordingTransport()
    record = json.loads(_body())
    mutate(record)
    body = json.dumps(record, separators=(",", ":")).encode()
    host = _host(tmp_path, transport)
    try:
        with _client(host) as client:
            client.send_message(_wire(body))
            [frame] = _read_frames(client)
        assert frame["kind"] == "responses_error"
        assert frame["status"] == 403
        assert transport.requests == []
        assert expected in str(host.fatal_error)
        with pytest.raises(ResponsesModelProxyFatalError, match=expected):
            host.raise_if_failed()
    finally:
        host.close()


def test_top_level_environment_tools_are_order_independent(tmp_path: Path) -> None:
    transport = _RecordingTransport()
    tools = [tool.as_request_record() for tool in reversed(TOOLS)]
    with _host(tmp_path, transport) as host, _client(host) as client:
        client.send_message(_wire(_body(tools=tools)))
        frames = _read_frames(client)

    assert frames[-1]["kind"] == "responses_end"
    assert len(transport.requests) == 1


def test_manifest_patch_contract_exposes_non_deferred_namespace_on_first_request(
    tmp_path: Path,
) -> None:
    """Pin the expected patch output; a patched-artifact wire capture must verify it."""

    transport = _RecordingTransport()
    input_items = _namespace_input(tools=[tool.as_request_record() for tool in reversed(TOOLS)])
    body = _body(
        input_items=input_items,
        include_instructions=False,
        include_top_level_tools=False,
        extra={"text": {"verbosity": "low"}},
    )
    with _host(tmp_path, transport) as host, _client(host) as client:
        client.send_message(_wire(body))
        frames = _read_frames(client)

    assert frames[-1]["kind"] == "responses_end"
    assert len(transport.requests) == 1
    assert transport.requests[0].body == body
    assert host.validated_request_count == 1


@pytest.mark.parametrize("include_search_output", [False, True])
def test_stock_0151_deferred_discovery_shape_is_rejected_before_upstream(
    tmp_path: Path,
    include_search_output: bool,
) -> None:
    transport = _RecordingTransport()
    body = _body(
        input_items=_stock_0151_discovery_input(include_search_output=include_search_output),
        include_instructions=False,
        include_top_level_tools=False,
        extra={
            "client_metadata": {
                "session_id": "captured-session",
                "thread_id": "captured-thread",
            },
            "text": {"verbosity": "low"},
            "parallel_tool_calls": False,
            "prompt_cache_key": "captured-cache-key",
            "reasoning": {"context": "all_turns", "effort": "low"},
        },
    )
    host = _host(tmp_path, transport)
    try:
        with _client(host) as client:
            client.send_message(_wire(body))
            [failure] = _read_frames(client)
        assert failure["kind"] == "responses_error"
        assert failure["status"] == 403
        assert transport.requests == []
        with pytest.raises(ResponsesModelProxyFatalError):
            host.raise_if_failed()
    finally:
        host.close()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda tools: tools.pop(),
        lambda tools: tools.append(
            {
                "type": "function",
                "name": "extra_environment_action",
                "description": "Unreviewed action",
                "strict": False,
                "parameters": {"type": "object", "properties": {}},
            }
        ),
        lambda tools: tools.__setitem__(1, dict(tools[0])),
        lambda tools: tools[0].__setitem__("description", "changed"),
        lambda tools: tools[0].__setitem__("strict", True),
        lambda tools: tools[0].__setitem__("defer_loading", False),
        lambda tools: tools[0]["parameters"].__setitem__("additionalProperties", True),
    ],
)
def test_namespace_rejects_missing_duplicate_or_changed_environment_tool(
    tmp_path: Path,
    mutate: Any,
) -> None:
    transport = _RecordingTransport()
    tools = [tool.as_request_record() for tool in TOOLS]
    mutate(tools)
    body = _body(
        input_items=_namespace_input(tools=tools),
        include_top_level_tools=False,
    )
    host = _host(tmp_path, transport)
    try:
        with _client(host) as client:
            client.send_message(_wire(body))
            [failure] = _read_frames(client)
        assert failure["kind"] == "responses_error"
        assert transport.requests == []
    finally:
        host.close()


@pytest.mark.parametrize(
    "extra_capability",
    [
        {
            "type": "namespace",
            "name": "functions",
            "description": "",
            "tools": [],
        },
        {
            "type": "namespace",
            "name": "mcp__other",
            "description": "Unreviewed MCP namespace.",
            "tools": [],
        },
        {
            "type": "tool_search",
            "execution": "client",
            "description": "Discover more tools.",
            "parameters": {"type": "object", "properties": {}},
        },
    ],
)
def test_namespace_rejects_every_extra_model_visible_capability(
    tmp_path: Path,
    extra_capability: dict[str, Any],
) -> None:
    transport = _RecordingTransport()
    environment = _namespace_input()[0]["tools"][0]
    body = _body(
        input_items=_namespace_input(namespaces=[environment, extra_capability]),
        include_top_level_tools=False,
    )
    host = _host(tmp_path, transport)
    try:
        with _client(host) as client:
            client.send_message(_wire(body))
            [failure] = _read_frames(client)
        assert failure["kind"] == "responses_error"
        assert transport.requests == []
    finally:
        host.close()


def test_relay_rejects_method_path_chunking_and_unreviewed_headers_without_uds(
    tmp_path: Path,
) -> None:
    transport = _RecordingTransport()
    with _host(tmp_path, transport) as host:
        relay = StrictResponsesRelay(
            descriptor_path=host.descriptor_path,
            episode_id=EPISODE_ID,
        )
        requests = (
            _http_request(_body(), method="GET"),
            _http_request(_body(), path="/v1/responses?provider=other"),
            _http_request(_body(), extra_headers=(("Transfer-Encoding", "chunked"),)),
            _http_request(_body(), extra_headers=(("Content-Length", "1"),)),
            _http_request(_body(), extra_headers=(("OpenAI-Project", "other"),)),
            _http_request(_body(), extra_headers=(("X-Unknown", "value"),)),
        )
        responses = [_relay_request(relay, request) for request in requests]

    expected_statuses = (b"HTTP/1.1 400", b"HTTP/1.1 404", b"HTTP/1.1 405")
    assert all(response.startswith(expected_statuses) for response in responses)
    assert transport.requests == []


@pytest.mark.parametrize(
    "extra_headers",
    [
        (("authorization", "Bearer duplicate-sandbox-token"),),
        (
            ("ChatGPT-Account-Id", "opaque-account-a"),
            ("chatgpt-account-id", "opaque-account-b"),
        ),
        (
            ("X-OpenAI-Internal-Codex-Responses-Lite", "marker-a"),
            ("x-openai-internal-codex-responses-lite", "marker-b"),
        ),
    ],
)
def test_relay_rejects_duplicate_local_only_headers_without_uds(
    tmp_path: Path,
    extra_headers: tuple[tuple[str, str], ...],
) -> None:
    relay = StrictResponsesRelay(
        descriptor_path=tmp_path / "unused-descriptor.json",
        episode_id=EPISODE_ID,
    )

    response = _relay_request(relay, _http_request(_body(), extra_headers=extra_headers))

    assert response.startswith(b"HTTP/1.1 400 Bad Request")


@pytest.mark.parametrize(
    ("authorization", "extra_headers"),
    [
        ("Bearer sandbox-token\0suffix", ()),
        (
            "Bearer sandbox-token",
            (("ChatGPT-Account-Id", "opaque-account\0suffix"),),
        ),
        (
            "Bearer sandbox-token",
            (("X-OpenAI-Internal-Codex-Responses-Lite", "marker\0suffix"),),
        ),
    ],
)
def test_relay_rejects_malformed_local_only_header_values_without_uds(
    tmp_path: Path,
    authorization: str,
    extra_headers: tuple[tuple[str, str], ...],
) -> None:
    relay = StrictResponsesRelay(
        descriptor_path=tmp_path / "unused-descriptor.json",
        episode_id=EPISODE_ID,
    )

    response = _relay_request(
        relay,
        _http_request(
            _body(),
            authorization=authorization,
            extra_headers=extra_headers,
        ),
    )

    assert response.startswith(b"HTTP/1.1 400 Bad Request")


def test_relay_turns_host_policy_rejection_into_http_403(tmp_path: Path) -> None:
    transport = _RecordingTransport()
    tools = [tool.as_request_record() for tool in TOOLS]
    tools.append({"type": "web_search"})
    host = _host(tmp_path, transport)
    try:
        relay = StrictResponsesRelay(
            descriptor_path=host.descriptor_path,
            episode_id=EPISODE_ID,
        )
        response = _relay_request(relay, _http_request(_body(tools=tools)))
        assert response.startswith(b"HTTP/1.1 403 Forbidden")
        assert b"Responses request rejected by host policy" in response
        assert transport.requests == []
    finally:
        host.close()


def test_relay_request_deadline_cannot_be_extended_by_slow_drip(tmp_path: Path) -> None:
    relay = StrictResponsesRelay(
        descriptor_path=tmp_path / "unused-descriptor.json",
        episode_id=EPISODE_ID,
        limits=ResponsesModelProxyLimits(request_timeout_s=0.3),
    )
    peer, client = socket.socketpair()
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            with peer:
                relay.handle_connection(peer)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    thread = threading.Thread(target=serve)
    started = time.monotonic()
    thread.start()
    with client:
        client.sendall(b"P")
        time.sleep(0.2)
        client.sendall(b"O")
        client.settimeout(0.2)
        response = client.recv(65536)
    elapsed = time.monotonic() - started
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert errors == []
    assert response.startswith(b"HTTP/1.1 408 Request Timeout")
    assert elapsed < 0.45


def test_direct_protocol_streams_non_success_status_and_exact_bytes(tmp_path: Path) -> None:
    raw = b'{"error":{"message":"upstream bytes"}}'
    transport = _RecordingTransport(
        chunks=(raw[:3], raw[3:]),
        status=400,
        headers=(("Content-Type", "application/json"), ("Content-Length", str(len(raw)))),
    )
    with _host(tmp_path, transport) as host, _client(host) as client:
        client.send_message(_wire(_body()))
        frames = _read_frames(client)

    assert frames[0]["kind"] == "responses_start"
    assert frames[0]["status"] == 400
    chunks = [
        base64.b64decode(frame["data_base64"])
        for frame in frames
        if frame["kind"] == "responses_body"
    ]
    assert b"".join(chunks) == raw
    assert frames[-1]["kind"] == "responses_end"
    assert len(transport.requests) == 1


def test_duplicate_request_id_is_rejected_without_a_second_upstream_call(
    tmp_path: Path,
) -> None:
    transport = _RecordingTransport()
    host = _host(tmp_path, transport)
    try:
        with _client(host) as first:
            first.send_message(_wire(_body(), request_id="same"))
            assert _read_frames(first)[-1]["kind"] == "responses_end"
        with _client(host) as second:
            second.send_message(_wire(_body(), request_id="same"))
            [failure] = _read_frames(second)
        assert failure["kind"] == "responses_error"
        assert len(transport.requests) == 1
    finally:
        host.close()


def test_timeout_cancels_upstream_once_and_returns_terminal_error(tmp_path: Path) -> None:
    started = threading.Event()
    observed_cancel = threading.Event()

    class _WaitingTransport(_RecordingTransport):
        def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
            self.requests.append(request)
            self.cancel_events.append(cancel)

            def chunks() -> Iterable[bytes]:
                started.set()
                assert cancel.wait(1)
                observed_cancel.set()
                if False:
                    yield b""

            return ResponsesUpstreamResponse(200, "OK", (), chunks())

    transport = _WaitingTransport()
    limits = ResponsesModelProxyLimits(request_timeout_s=0.05, cleanup_timeout_s=0.5)
    host = _host(tmp_path, transport, limits=limits)
    try:
        with _client(host) as client:
            client.send_message(_wire(_body()))
            frames = _read_frames(client)
        assert started.wait(1)
        assert observed_cancel.wait(1)
        assert frames[0]["kind"] == "responses_start"
        assert frames[-1]["kind"] == "responses_error"
        assert frames[-1]["after_start"] is True
        assert len(transport.requests) == 1
    finally:
        host.close()
    assert transport.close_calls == 1


def test_response_aggregate_limit_fails_after_start_without_buffering(tmp_path: Path) -> None:
    transport = _RecordingTransport(chunks=(b"12345", b"67890"))
    limits = ResponsesModelProxyLimits(
        max_response_chunk_bytes=5,
        max_aggregate_response_bytes=7,
    )
    host = _host(tmp_path, transport, limits=limits)
    try:
        with _client(host) as client:
            client.send_message(_wire(_body()))
            frames = _read_frames(client)
        assert [frame["kind"] for frame in frames] == [
            "responses_start",
            "responses_body",
            "responses_error",
        ]
        assert base64.b64decode(frames[1]["data_base64"]) == b"12345"
        assert frames[-1]["after_start"] is True
    finally:
        host.close()


def test_response_cleanup_failure_is_terminal_before_success(tmp_path: Path) -> None:
    class _BadResponseCleanupTransport(_RecordingTransport):
        def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
            self.requests.append(request)
            self.cancel_events.append(cancel)

            def fail_close() -> None:
                self.response_close_calls += 1
                raise RuntimeError("response cleanup failed")

            return ResponsesUpstreamResponse(
                status=200,
                reason="OK",
                headers=(("Content-Type", "text/event-stream"),),
                body=(SSE_BYTES,),
                close_callback=fail_close,
            )

    transport = _BadResponseCleanupTransport()
    host = _host(tmp_path, transport)
    try:
        with _client(host) as client:
            client.send_message(_wire(_body()))
            frames = _read_frames(client)
        assert [frame["kind"] for frame in frames] == [
            "responses_start",
            "responses_body",
            "responses_error",
        ]
        assert frames[-1]["after_start"] is True
        assert transport.response_close_calls == 1
        with pytest.raises(ResponsesModelProxyFatalError):
            host.raise_if_failed()
    finally:
        host.close()
    assert transport.close_calls == 1


def test_owner_close_surfaces_active_response_cleanup_failure(tmp_path: Path) -> None:
    body_started = threading.Event()

    class _BadResponseCleanupTransport(_RecordingTransport):
        def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
            self.requests.append(request)
            self.cancel_events.append(cancel)

            def chunks() -> Iterable[bytes]:
                body_started.set()
                assert cancel.wait(1)
                if False:
                    yield b""

            def fail_close() -> None:
                self.response_close_calls += 1
                raise RuntimeError("response cleanup failed during owner close")

            return ResponsesUpstreamResponse(
                status=200,
                reason="OK",
                headers=(("Content-Type", "text/event-stream"),),
                body=chunks(),
                close_callback=fail_close,
            )

    transport = _BadResponseCleanupTransport()
    host = _host(tmp_path, transport)
    client = _client(host)
    try:
        client.send_message(_wire(_body()))
        assert client.receive_message()["kind"] == "responses_start"
        assert body_started.wait(1)
        with pytest.raises(ResponsesModelProxyFatalError, match="cleanup") as caught:
            host.close()
        assert isinstance(caught.value.__cause__, RuntimeError)
        assert str(caught.value.__cause__) == "response cleanup failed during owner close"
        host.close()
    finally:
        client.close()
        host.close()
    assert transport.response_close_calls == 1
    assert transport.close_calls == 1


def test_client_disconnect_sets_the_host_cancel_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    cancelled = threading.Event()
    consumer_waiting = threading.Event()

    class _CancellationBarrierQueue(queue.Queue[Any]):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.get_calls = 0

        def get(self, *args: Any, **kwargs: Any) -> Any:
            self.get_calls += 1
            if self.get_calls == 2:
                consumer_waiting.set()
                assert cancelled.wait(1)
                raise queue.Empty
            return super().get(*args, **kwargs)

    monkeypatch.setattr(responses_proxy_module, "Queue", _CancellationBarrierQueue)

    class _DisconnectTransport(_RecordingTransport):
        def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
            self.requests.append(request)
            self.cancel_events.append(cancel)

            def chunks() -> Iterable[bytes]:
                started.set()
                while not cancel.wait(0.005):
                    pass
                cancelled.set()
                if False:
                    yield b""

            return ResponsesUpstreamResponse(200, "OK", (), chunks())

    transport = _DisconnectTransport()
    limits = ResponsesModelProxyLimits(max_connections=2, max_concurrent_requests=1)
    host = _host(tmp_path, transport, limits=limits)
    relay = StrictResponsesRelay(
        descriptor_path=host.descriptor_path,
        episode_id=EPISODE_ID,
        limits=limits,
    )
    client, thread, errors = _start_relay_request(relay, _body())
    assert started.wait(1)
    assert consumer_waiting.wait(1)
    client.close()
    assert cancelled.wait(1)
    thread.join(timeout=2)
    try:
        assert not thread.is_alive()
        assert errors == []
        assert len(transport.requests) == 1
        _wait_for_active_responses_requests(host, 0)
        assert transport.close_calls == 0
        host.raise_if_failed()
    finally:
        host.close()
    assert transport.close_calls == 1


def test_cancel_overtaking_validation_prevents_upstream_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_id = "cancel-before-reserve"
    validation_finished = threading.Event()
    release_validation = threading.Event()
    transport = _RecordingTransport()
    limits = ResponsesModelProxyLimits(max_connections=2, max_concurrent_requests=1)
    host = _host(tmp_path, transport, limits=limits)
    original_validate_request = host._validate_request  # noqa: SLF001

    def validate_with_barrier(message: Mapping[str, Any]) -> ResponsesUpstreamRequest:
        request = original_validate_request(message)
        validation_finished.set()
        assert release_validation.wait(1)
        return request

    monkeypatch.setattr(host, "_validate_request", validate_with_barrier)
    data_client = _client(host)
    try:
        data_client.send_message(_wire(_body(), request_id=request_id))
        assert validation_finished.wait(1)

        with _client(host) as control_client:
            acknowledgement = control_client.request(_cancel_wire(request_id))
        assert acknowledgement["kind"] == RESPONSES_MODEL_CANCELLED_KIND
        assert acknowledgement["status"] == "cancelled"
        with host._lock:  # noqa: SLF001 - assert the cancellation linearization point
            assert host._pending_cancellations == {request_id}  # noqa: SLF001

        release_validation.set()
        [terminal] = _read_frames(data_client)
        assert terminal["kind"] == RESPONSES_MODEL_ERROR_KIND
        assert terminal["status"] == 499
        assert terminal["code"] == "request_cancelled"
        assert terminal["after_start"] is False
        assert transport.requests == []
        _wait_for_active_responses_requests(host, 0)
        with host._lock:  # noqa: SLF001 - consumed tombstones must not accumulate
            assert host._pending_cancellations == set()  # noqa: SLF001
        host.raise_if_failed()
    finally:
        release_validation.set()
        data_client.close()
        host.close()
    assert transport.close_calls == 1


def test_late_cancel_is_not_retained_for_a_completed_request(tmp_path: Path) -> None:
    request_id = "completed-before-cancel"
    transport = _RecordingTransport()
    host = _host(tmp_path, transport)
    try:
        with _client(host) as data_client:
            data_client.send_message(_wire(_body(), request_id=request_id))
            frames = _read_frames(data_client)
        assert frames[-1]["kind"] == RESPONSES_MODEL_END_KIND

        with _client(host) as control_client:
            acknowledgement = control_client.request(_cancel_wire(request_id))
        assert acknowledgement["kind"] == RESPONSES_MODEL_CANCELLED_KIND
        assert acknowledgement["status"] == "not_active"
        with host._lock:  # noqa: SLF001 - late cancellation must remain zero-cost
            assert host._pending_cancellations == set()  # noqa: SLF001
        assert len(transport.requests) == 1
        host.raise_if_failed()
    finally:
        host.close()
    assert transport.close_calls == 1


def test_pending_cancellations_are_bounded_and_cleared_on_close(tmp_path: Path) -> None:
    limits = ResponsesModelProxyLimits(
        max_requests=2,
        max_connections=2,
        max_concurrent_requests=1,
    )
    transport = _RecordingTransport()
    host = _host(tmp_path, transport, limits=limits)
    with _client(host) as control_client:
        first = control_client.request(_cancel_wire("pending-one"))
        duplicate = control_client.request(_cancel_wire("pending-one"))
        second = control_client.request(_cancel_wire("pending-two"))
        overflow = control_client.request(_cancel_wire("pending-overflow"))

    assert first["status"] == "cancelled"
    assert duplicate["status"] == "cancelled"
    assert second["status"] == "cancelled"
    assert overflow["kind"] == RESPONSES_MODEL_ERROR_KIND
    assert overflow["status"] == 403
    assert transport.requests == []
    with host._lock:  # noqa: SLF001 - verify the memory bound itself
        assert host._pending_cancellations == {"pending-one", "pending-two"}  # noqa: SLF001
    with pytest.raises(ResponsesModelProxyFatalError) as caught:
        host.raise_if_failed()
    assert "pending Responses cancellations exceed Episode limit" in str(caught.value.__cause__)

    host.close()
    with host._lock:  # noqa: SLF001 - Episode revocation drops unused tombstones
        assert host._pending_cancellations == set()  # noqa: SLF001
    assert transport.close_calls == 1


def test_cancel_delivery_failure_interrupts_data_drain(tmp_path: Path) -> None:
    upstream_started = threading.Event()
    upstream_cancelled = threading.Event()
    cancel_attempted = threading.Event()

    class _WaitingTransport(_RecordingTransport):
        def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
            self.requests.append(request)
            self.cancel_events.append(cancel)

            def chunks() -> Iterable[bytes]:
                upstream_started.set()
                assert cancel.wait(2)
                upstream_cancelled.set()
                if False:
                    yield b""

            return ResponsesUpstreamResponse(200, "OK", (), chunks())

    class _FailedCancelRelay(StrictResponsesRelay):
        def _send_cancel(self, request_id: str) -> None:
            del request_id
            cancel_attempted.set()
            raise RuntimeError("control cancellation failed")

    transport = _WaitingTransport()
    limits = ResponsesModelProxyLimits(max_connections=2, max_concurrent_requests=1)
    host = _host(tmp_path, transport, limits=limits)
    relay = _FailedCancelRelay(
        descriptor_path=host.descriptor_path,
        episode_id=EPISODE_ID,
        limits=limits,
    )
    client, thread, errors = _start_relay_request(relay, _body())
    try:
        assert upstream_started.wait(1)
        client.close()
        assert cancel_attempted.wait(1)
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert str(errors[0]) == "Responses relay could not deliver cancellation"
        assert not transport.cancel_events[0].is_set()
        _wait_for_active_responses_requests(host, 1)
    finally:
        client.close()
        host.close()
    assert upstream_cancelled.wait(1)
    assert transport.close_calls == 1


@pytest.mark.parametrize("in_flight_kind", ["body", "end"])
def test_client_disconnect_drains_an_in_flight_host_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_flight_kind: str,
) -> None:
    frame_sending = threading.Event()
    chunks = (SSE_BYTES,) if in_flight_kind == "body" else ()
    transport = _RecordingTransport(chunks=chunks)
    original_send_message = task_socket_module._JSONLineConnection.send_message

    def send_message_after_cancel(self: Any, message: Mapping[str, Any]) -> None:
        if message.get("kind") == f"responses_{in_flight_kind}":
            frame_sending.set()
            assert transport.cancel_events[0].wait(1)
        original_send_message(self, message)

    monkeypatch.setattr(
        task_socket_module._JSONLineConnection,
        "send_message",
        send_message_after_cancel,
    )
    limits = ResponsesModelProxyLimits(max_connections=2, max_concurrent_requests=1)
    host = _host(tmp_path, transport, limits=limits)
    relay = StrictResponsesRelay(
        descriptor_path=host.descriptor_path,
        episode_id=EPISODE_ID,
        limits=limits,
    )
    client, thread, errors = _start_relay_request(relay, _body())
    try:
        assert frame_sending.wait(1)
        client.close()
        assert transport.cancel_events[0].wait(1)
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert errors == []
        _wait_for_active_responses_requests(host, 0)
        assert transport.close_calls == 0
        host.raise_if_failed()
    finally:
        client.close()
        host.close()
    assert transport.close_calls == 1


def test_client_disconnect_preserves_the_transport_for_the_next_request(
    tmp_path: Path,
) -> None:
    first_started = threading.Event()
    first_cancelled = threading.Event()

    class _CancelThenSuccessTransport(_RecordingTransport):
        def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
            self.requests.append(request)
            self.cancel_events.append(cancel)
            if len(self.requests) > 1:
                return ResponsesUpstreamResponse(200, "OK", (), (SSE_BYTES,))

            def chunks() -> Iterable[bytes]:
                first_started.set()
                assert cancel.wait(1)
                first_cancelled.set()
                if False:
                    yield b""

            return ResponsesUpstreamResponse(200, "OK", (), chunks())

    transport = _CancelThenSuccessTransport()
    limits = ResponsesModelProxyLimits(max_connections=2, max_concurrent_requests=1)
    host = _host(tmp_path, transport, limits=limits)
    relay = StrictResponsesRelay(
        descriptor_path=host.descriptor_path,
        episode_id=EPISODE_ID,
        limits=limits,
    )
    client, thread, errors = _start_relay_request(relay, _body())
    try:
        assert first_started.wait(1)
        client.close()
        assert first_cancelled.wait(1)
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert errors == []
        _wait_for_active_responses_requests(host, 0)
        assert transport.close_calls == 0
        host.raise_if_failed()

        with _client(host) as next_client:
            next_client.send_message(_wire(_body(), request_id="request-after-cancel"))
            frames = _read_frames(next_client)
        assert [frame["kind"] for frame in frames] == [
            "responses_start",
            "responses_body",
            "responses_end",
        ]
        assert len(transport.requests) == 2
        host.raise_if_failed()
    finally:
        client.close()
        host.close()
    assert transport.close_calls == 1


def test_cancelling_one_concurrent_request_does_not_close_the_other(
    tmp_path: Path,
) -> None:
    cancelled_started = threading.Event()
    cancelled_observed = threading.Event()
    survivor_started = threading.Event()
    release_survivor = threading.Event()

    class _ConcurrentTransport(_RecordingTransport):
        def send(self, request: Any, cancel: threading.Event) -> ResponsesUpstreamResponse:
            self.requests.append(request)
            self.cancel_events.append(cancel)
            if request.request_id == "surviving-request":

                def survivor_chunks() -> Iterable[bytes]:
                    survivor_started.set()
                    assert release_survivor.wait(2)
                    yield SSE_BYTES

                return ResponsesUpstreamResponse(200, "OK", (), survivor_chunks())

            def cancelled_chunks() -> Iterable[bytes]:
                cancelled_started.set()
                assert cancel.wait(2)
                cancelled_observed.set()
                if False:
                    yield b""

            return ResponsesUpstreamResponse(200, "OK", (), cancelled_chunks())

    transport = _ConcurrentTransport()
    limits = ResponsesModelProxyLimits(max_connections=4, max_concurrent_requests=2)
    host = _host(tmp_path, transport, limits=limits)
    relay = StrictResponsesRelay(
        descriptor_path=host.descriptor_path,
        episode_id=EPISODE_ID,
        limits=limits,
    )
    cancelled_client, cancelled_thread, cancelled_errors = _start_relay_request(
        relay,
        _body(),
    )
    survivor_client: AuthenticatedTaskSocketClient | None = None
    survivor_thread: threading.Thread | None = None
    survivor_frames: list[dict[str, Any]] = []
    survivor_errors: list[BaseException] = []
    try:
        assert cancelled_started.wait(1)
        survivor_client = _client(host)
        survivor_client.send_message(_wire(_body(), request_id="surviving-request"))

        def read_survivor() -> None:
            try:
                survivor_frames.extend(_read_frames(survivor_client))
            except BaseException as exc:  # noqa: BLE001 - asserted below
                survivor_errors.append(exc)

        survivor_thread = threading.Thread(target=read_survivor)
        survivor_thread.start()
        assert survivor_started.wait(1)
        _wait_for_active_responses_requests(host, 2)

        cancelled_client.close()
        assert cancelled_observed.wait(1)
        cancelled_thread.join(timeout=2)
        assert not cancelled_thread.is_alive()
        assert cancelled_errors == []
        _wait_for_active_responses_requests(host, 1)
        assert transport.close_calls == 0
        host.raise_if_failed()

        release_survivor.set()
        survivor_thread.join(timeout=2)
        assert not survivor_thread.is_alive()
        assert survivor_errors == []
        assert [frame["kind"] for frame in survivor_frames] == [
            "responses_start",
            "responses_body",
            "responses_end",
        ]
        _wait_for_active_responses_requests(host, 0)
        host.raise_if_failed()
    finally:
        release_survivor.set()
        cancelled_client.close()
        if survivor_client is not None:
            survivor_client.close()
        if survivor_thread is not None:
            survivor_thread.join(timeout=2)
        host.close()
    assert transport.close_calls == 1


def test_cleanup_failure_is_visible_and_close_is_idempotent(tmp_path: Path) -> None:
    class _BadCleanupTransport(_RecordingTransport):
        def close(self) -> None:
            self.close_calls += 1
            raise RuntimeError("cleanup failed")

    transport = _BadCleanupTransport()
    host = _host(tmp_path, transport)
    with pytest.raises(ResponsesModelProxyFatalError, match="cleanup"):
        host.close()
    host.close()
    assert transport.close_calls == 1


def test_limits_reserve_a_control_connection_for_each_active_request() -> None:
    with pytest.raises(ValueError, match="cancellation connection"):
        ResponsesModelProxyLimits(max_connections=1, max_concurrent_requests=1)


def test_host_requires_exactly_nine_environment_tools(tmp_path: Path) -> None:
    transport = _RecordingTransport()
    with pytest.raises(ValueError, match="exactly nine"):
        HostResponsesModelProxy(
            episode_id=EPISODE_ID,
            descriptor_path=tmp_path / RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME,
            model=MODEL,
            tools=TOOLS[:-1],
            transport=transport,
        )
    assert transport.close_calls == 0


def test_startup_failure_closes_host_transport(tmp_path: Path, monkeypatch: Any) -> None:
    def fail_bind(**_kwargs: Any) -> None:
        raise RuntimeError("bind failed")

    monkeypatch.setattr(
        "alphaapollo.reasoning.runtime.external.bridge.responses_model_proxy."
        "AuthenticatedTaskSocketServer",
        fail_bind,
    )
    transport = _RecordingTransport()
    with pytest.raises(RuntimeError, match="bind failed"):
        _host(tmp_path, transport)
    assert transport.close_calls == 1


def test_fixed_http_transport_keeps_route_and_credential_host_only(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    class _Response:
        status = 200
        reason = "OK"

        def getheaders(self) -> list[tuple[str, str]]:
            return [("Content-Type", "text/event-stream")]

        def read1(self, _size: int) -> bytes:
            return b""

    class _Connection:
        sock = None

        def __init__(self, host: str, port: int | None, timeout: float) -> None:
            captured.update(host=host, port=port, timeout=timeout)

        def connect(self) -> None:
            captured["connected"] = True

        def request(
            self,
            method: str,
            path: str,
            *,
            body: bytes,
            headers: dict[str, str],
        ) -> None:
            captured.update(method=method, path=path, body=body, headers=headers)

        def getresponse(self) -> _Response:
            return _Response()

        def close(self) -> None:
            captured["close_calls"] = captured.get("close_calls", 0) + 1

    monkeypatch.setattr("http.client.HTTPSConnection", _Connection)
    transport = FixedHttpResponsesTransport(
        endpoint="https://provider.example/v1/responses",
        authorization="Bearer host-secret",
        fixed_headers={"OpenAI-Beta": "responses=reviewed"},
    )
    request_body = _body()
    response = transport.send(
        type(
            "Request",
            (),
            {
                "body": request_body,
                "headers": (("content-type", "application/json"),),
                "timeout_s": 3.0,
            },
        )(),
        threading.Event(),
    )
    assert list(response.body) == []
    response.close()
    transport.close()

    assert captured["method"] == "POST"
    assert captured["path"] == "/v1/responses"
    assert captured["body"] == request_body
    assert captured["headers"]["authorization"] == "Bearer host-secret"
    assert captured["headers"]["openai-beta"] == "responses=reviewed"
    assert captured["close_calls"] == 1
    assert "host-secret" not in repr(transport)


def test_fixed_http_transport_concurrent_close_waits_for_actual_connection_cleanup(
    monkeypatch: Any,
) -> None:
    close_started = threading.Event()
    release_close = threading.Event()
    transport_close_done = threading.Event()
    close_calls = 0

    class _Response:
        status = 200
        reason = "OK"

        def getheaders(self) -> list[tuple[str, str]]:
            return [("Content-Type", "text/event-stream")]

        def read1(self, _size: int) -> bytes:
            return b""

    class _Connection:
        sock = None

        def __init__(self, _host: str, _port: int | None, timeout: float) -> None:
            assert timeout == 3

        def connect(self) -> None:
            return None

        def request(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def getresponse(self) -> _Response:
            return _Response()

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            close_started.set()
            assert release_close.wait(2)

    monkeypatch.setattr("http.client.HTTPSConnection", _Connection)
    transport = FixedHttpResponsesTransport(
        endpoint="https://provider.example/v1/responses",
        authorization="Bearer host-secret",
    )
    response = transport.send(
        ResponsesUpstreamRequest(
            request_id="request-concurrent-close",
            body=_body(),
            headers=(("content-type", "application/json"),),
            timeout_s=3,
        ),
        threading.Event(),
    )
    response_closer = threading.Thread(target=response.close, daemon=True)
    response_closer.start()
    assert close_started.wait(1)

    def close_transport() -> None:
        transport.close()
        transport_close_done.set()

    transport_closer = threading.Thread(target=close_transport, daemon=True)
    transport_closer.start()
    assert not transport_close_done.wait(0.1)
    release_close.set()
    response_closer.join(timeout=2)
    transport_closer.join(timeout=2)

    assert transport_close_done.is_set()
    assert close_calls == 1


@pytest.mark.parametrize("revoke_with", ["cancel", "transport_close"])
def test_fixed_http_transport_streams_chunked_data_and_revokes_stalled_reads(
    revoke_with: str,
) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    port = listener.getsockname()[1]
    first_chunk_sent = threading.Event()
    release_server = threading.Event()
    server_errors: list[BaseException] = []

    def serve_stalled_chunk() -> None:
        connection: socket.socket | None = None
        try:
            connection, _address = listener.accept()
            connection.settimeout(5)
            request_bytes = b""
            while b"\r\n\r\n" not in request_bytes:
                request_bytes += connection.recv(4096)
            header_bytes, body = request_bytes.split(b"\r\n\r\n", 1)
            content_length = next(
                int(line.split(b":", 1)[1].strip())
                for line in header_bytes.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            )
            while len(body) < content_length:
                body += connection.recv(4096)
            connection.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: keep-alive\r\n\r\n"
                + f"{len(SSE_BYTES):x}\r\n".encode("ascii")
                + SSE_BYTES
                + b"\r\n"
            )
            first_chunk_sent.set()
            release_server.wait(5)
        except BaseException as exc:  # noqa: BLE001 - reported in the owner thread
            server_errors.append(exc)
        finally:
            if connection is not None:
                connection.close()
            listener.close()

    server = threading.Thread(target=serve_stalled_chunk, daemon=True)
    server.start()
    transport = FixedHttpResponsesTransport(
        endpoint=f"http://127.0.0.1:{port}/v1/responses",
        authorization="Bearer host-secret",
        allow_insecure_loopback=True,
    )
    cancel = threading.Event()
    response: ResponsesUpstreamResponse | None = None
    reader: threading.Thread | None = None
    reader_done = threading.Event()
    got_chunk = threading.Event()
    chunks: list[bytes] = []
    reader_errors: list[BaseException] = []
    try:
        response = transport.send(
            ResponsesUpstreamRequest(
                request_id=f"request-{revoke_with}",
                body=_body(),
                headers=(("content-type", "application/json"),),
                timeout_s=5,
            ),
            cancel,
        )
        with transport._lock:  # noqa: SLF001 - verify the live real-socket contract
            (connection_owner,) = transport._connections  # noqa: SLF001
        assert connection_owner.raw_socket is not None
        assert connection_owner.raw_socket.gettimeout() == 5

        def read_body() -> None:
            assert response is not None
            try:
                for chunk in response.body:
                    chunks.append(chunk)
                    got_chunk.set()
            except BaseException as exc:  # noqa: BLE001 - asserted via thread completion
                reader_errors.append(exc)
            finally:
                reader_done.set()

        reader = threading.Thread(target=read_body, daemon=True)
        reader.start()
        assert first_chunk_sent.wait(1)
        assert got_chunk.wait(1), "a complete chunk must stream before the response ends"
        assert chunks == [SSE_BYTES]

        started = time.monotonic()
        if revoke_with == "cancel":
            cancel.set()
        else:
            transport.close()
        assert reader_done.wait(2), "revocation must interrupt a blocked body read"
        assert time.monotonic() - started < 2
        assert not reader_errors or all(
            any(word in str(error) for word in ("cancelled", "revoked")) for error in reader_errors
        )
    finally:
        cancel.set()
        if response is not None:
            response.close()
        transport.close()
        release_server.set()
        if reader is not None:
            reader.join(timeout=2)
        server.join(timeout=2)
    assert not server_errors


def test_fixed_http_transport_cancellation_revokes_a_stalled_request_write() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    port = listener.getsockname()[1]
    accepted = threading.Event()
    release_server = threading.Event()

    def accept_without_reading() -> None:
        connection: socket.socket | None = None
        try:
            connection, _address = listener.accept()
            accepted.set()
            release_server.wait(5)
        finally:
            if connection is not None:
                connection.close()
            listener.close()

    server = threading.Thread(target=accept_without_reading, daemon=True)
    server.start()
    transport = FixedHttpResponsesTransport(
        endpoint=f"http://127.0.0.1:{port}/v1/responses",
        authorization="Bearer host-secret",
        allow_insecure_loopback=True,
    )
    cancel = threading.Event()
    send_done = threading.Event()
    send_errors: list[BaseException] = []

    def send_large_body() -> None:
        try:
            transport.send(
                ResponsesUpstreamRequest(
                    request_id="request-stalled-write",
                    body=b"x" * (8 * 1024 * 1024),
                    headers=(("content-type", "application/json"),),
                    timeout_s=5,
                ),
                cancel,
            )
        except BaseException as exc:  # noqa: BLE001 - asserted via thread completion
            send_errors.append(exc)
        finally:
            send_done.set()

    sender = threading.Thread(target=send_large_body, daemon=True)
    sender.start()
    try:
        assert accepted.wait(1)
        assert not send_done.wait(0.1), "the server must leave the request body stalled"
        started = time.monotonic()
        cancel.set()
        assert send_done.wait(2), "cancellation must interrupt a blocked request write"
        assert time.monotonic() - started < 2
        assert send_errors
    finally:
        cancel.set()
        transport.close()
        release_server.set()
        sender.join(timeout=2)
        server.join(timeout=2)


def test_fixed_http_transport_bounds_the_uncaptured_dial_phase(monkeypatch: Any) -> None:
    dial_timeouts: list[float] = []

    class _DialSocket:
        def settimeout(self, timeout: float) -> None:
            dial_timeouts.append(timeout)

        def connect(self, _address: tuple[Any, ...]) -> None:
            raise TimeoutError("dial stalled")

        def shutdown(self, _how: int) -> None:
            return None

        def close(self) -> None:
            return None

    class _Connection:
        sock = None

        def __init__(self, host: str, port: int | None, timeout: float) -> None:
            self.host = host
            self.port = port
            self.timeout = timeout

        def connect(self) -> None:
            self.sock = self._create_connection(
                (self.host, self.port or 443),
                self.timeout,
                None,
            )

        def close(self) -> None:
            return None

    monkeypatch.setattr("socket.socket", lambda *_args: _DialSocket())
    monkeypatch.setattr("http.client.HTTPSConnection", _Connection)
    transport = FixedHttpResponsesTransport(
        endpoint="https://127.0.0.1/v1/responses",
        authorization="Bearer host-secret",
    )
    request = ResponsesUpstreamRequest(
        request_id="request-stalled-dial",
        body=_body(),
        headers=(("content-type", "application/json"),),
        timeout_s=300,
    )

    with pytest.raises(TimeoutError, match="dial stalled"):
        transport.send(request, threading.Event())
    transport.close()

    assert len(dial_timeouts) == 1
    assert 0 < dial_timeouts[0] <= 5.0


def test_fixed_http_transport_falls_back_to_the_next_resolved_address(
    monkeypatch: Any,
) -> None:
    attempts: list[tuple[Any, ...]] = []

    class _CandidateSocket:
        def __init__(self, *, fails: bool) -> None:
            self.fails = fails
            self.closed = False
            self.timeouts: list[float] = []

        def settimeout(self, timeout: float) -> None:
            self.timeouts.append(timeout)

        def connect(self, address: tuple[Any, ...]) -> None:
            attempts.append(address)
            if self.fails:
                time.sleep(self.timeouts[-1] + 0.001)
                raise TimeoutError("first address was blackholed")

        def shutdown(self, _how: int) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    first = _CandidateSocket(fails=True)
    second = _CandidateSocket(fails=False)
    candidates = iter((first, second))
    monkeypatch.setattr("socket.socket", lambda *_args: next(candidates))
    monkeypatch.setattr(responses_proxy_module, "_TCP_FALLBACK_SLICE_S", 0.01)
    monkeypatch.setattr(
        responses_proxy_module,
        "_resolve_endpoint_addresses",
        lambda *_args, **_kwargs: (
            (socket.AF_INET6, socket.SOCK_STREAM, 0, ("::1", 443, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, ("127.0.0.1", 443)),
        ),
    )
    connection = responses_proxy_module.http.client.HTTPConnection(
        "provider.example",
        443,
        timeout=3,
    )
    owner = responses_proxy_module._HttpConnectionOwner(connection)
    responses_proxy_module._install_bounded_connector(
        connection,
        owner,
        cancel=threading.Event(),
        deadline=time.monotonic() + 2,
    )

    connected = connection._create_connection(  # noqa: SLF001 - exercise installed seam
        ("provider.example", 443),
        3,
        None,
    )
    assert connected is second
    assert attempts == [("::1", 443, 0, 0), ("127.0.0.1", 443)]
    assert first.timeouts[0] == pytest.approx(0.01)
    assert first.closed is True
    assert owner.raw_socket is second
    owner.close()
    assert second.closed is True


def test_fixed_https_transport_restores_the_request_timeout_after_handshake(
    monkeypatch: Any,
) -> None:
    request_timeout_s = 7.0
    raw_timeouts: list[float] = []
    tls_timeouts: list[float] = []
    requested = False

    class _RawSocket:
        def settimeout(self, timeout: float) -> None:
            raw_timeouts.append(timeout)

        def connect(self, _address: tuple[Any, ...]) -> None:
            return None

        def shutdown(self, _how: int) -> None:
            return None

        def close(self) -> None:
            return None

    class _TlsSocket:
        def settimeout(self, timeout: float) -> None:
            tls_timeouts.append(timeout)

        def do_handshake(self) -> None:
            return None

        def shutdown(self, _how: int) -> None:
            return None

        def close(self) -> None:
            return None

    class _Response:
        status = 200
        reason = "OK"

        def getheaders(self) -> list[tuple[str, str]]:
            return [("Content-Type", "text/event-stream")]

        def read1(self, _size: int) -> bytes:
            return b""

    tls_socket = _TlsSocket()

    class _Connection:
        sock = None

        def __init__(self, host: str, port: int | None, timeout: float) -> None:
            self.host = host
            self.port = port or 443
            self.timeout = timeout
            self.source_address = None
            self._context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

        def request(self, *_args: Any, **_kwargs: Any) -> None:
            nonlocal requested
            requested = True
            assert self.sock is tls_socket
            assert tls_timeouts[-1] == request_timeout_s

        def getresponse(self) -> _Response:
            return _Response()

        def close(self) -> None:
            return None

    def wrap_socket(
        _context: ssl.SSLContext,
        raw_socket: Any,
        *,
        server_hostname: str,
        do_handshake_on_connect: bool,
    ) -> _TlsSocket:
        assert isinstance(raw_socket, _RawSocket)
        assert server_hostname == "127.0.0.1"
        assert do_handshake_on_connect is False
        return tls_socket

    monkeypatch.setattr("socket.socket", lambda *_args: _RawSocket())
    monkeypatch.setattr("http.client.HTTPSConnection", _Connection)
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", wrap_socket)
    transport = FixedHttpResponsesTransport(
        endpoint="https://127.0.0.1/v1/responses",
        authorization="Bearer host-secret",
    )
    response = transport.send(
        ResponsesUpstreamRequest(
            request_id="request-successful-tls",
            body=_body(),
            headers=(("content-type", "application/json"),),
            timeout_s=request_timeout_s,
        ),
        threading.Event(),
    )

    assert requested is True
    assert raw_timeouts and 0 < raw_timeouts[-1] <= responses_proxy_module._HTTP_CONNECT_TIMEOUT_S
    assert tls_timeouts[0] <= responses_proxy_module._TLS_HANDSHAKE_POLL_S
    assert tls_timeouts[-1] == request_timeout_s
    response.close()
    transport.close()


def test_fixed_http_transport_bounds_a_real_https_handshake_stall() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    port = listener.getsockname()[1]
    accepted = threading.Event()
    release_server = threading.Event()

    def accept_without_tls() -> None:
        connection: socket.socket | None = None
        try:
            connection, _address = listener.accept()
            accepted.set()
            release_server.wait(5)
        finally:
            if connection is not None:
                connection.close()
            listener.close()

    server = threading.Thread(target=accept_without_tls, daemon=True)
    server.start()
    transport = FixedHttpResponsesTransport(
        endpoint=f"https://127.0.0.1:{port}/v1/responses",
        authorization="Bearer host-secret",
    )
    cancel = threading.Event()
    send_done = threading.Event()
    send_errors: list[BaseException] = []

    def send_request() -> None:
        try:
            transport.send(
                ResponsesUpstreamRequest(
                    request_id="request-stalled-tls",
                    body=_body(),
                    headers=(("content-type", "application/json"),),
                    timeout_s=300,
                ),
                cancel,
            )
        except BaseException as exc:  # noqa: BLE001 - asserted via thread completion
            send_errors.append(exc)
        finally:
            send_done.set()

    sender = threading.Thread(target=send_request, daemon=True)
    sender.start()
    try:
        assert accepted.wait(1)
        started = time.monotonic()
        cancel.set()
        assert send_done.wait(2), "TLS cancellation must retire the connection owner"
        assert time.monotonic() - started < 2
        assert send_errors
        sender.join(timeout=2)
        assert not sender.is_alive()
    finally:
        cancel.set()
        transport.close()
        release_server.set()
        sender.join(timeout=2)
        server.join(timeout=2)


def test_fixed_http_transport_terminates_a_stalled_dns_resolver(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    resolver_runs: list[Any] = []
    resolver_pid_path = tmp_path / "resolver.pid"
    original_runner = responses_proxy_module.host_cli_runner

    def record_run(*args: Any, **kwargs: Any) -> Any:
        run = original_runner(*args, **kwargs)
        resolver_runs.append(run)
        return run

    monkeypatch.setattr(
        responses_proxy_module,
        "_DNS_RESOLVER_PROGRAM",
        "import os, pathlib, time; "
        f"pathlib.Path({str(resolver_pid_path)!r}).write_text(str(os.getpid())); "
        "time.sleep(60)",
    )
    monkeypatch.setattr(responses_proxy_module, "host_cli_runner", record_run)
    transport = FixedHttpResponsesTransport(
        endpoint="https://provider.example/v1/responses",
        authorization="Bearer host-secret",
    )
    cancel = threading.Event()
    send_done = threading.Event()
    send_errors: list[BaseException] = []

    def send_request() -> None:
        try:
            transport.send(
                ResponsesUpstreamRequest(
                    request_id="request-stalled-dns",
                    body=_body(),
                    headers=(("content-type", "application/json"),),
                    timeout_s=300,
                ),
                cancel,
            )
        except BaseException as exc:  # noqa: BLE001 - asserted via thread completion
            send_errors.append(exc)
        finally:
            send_done.set()

    sender = threading.Thread(target=send_request, daemon=True)
    sender.start()
    try:
        resolver_started_deadline = time.monotonic() + 2
        while not resolver_pid_path.exists() and time.monotonic() < resolver_started_deadline:
            time.sleep(0.01)
        assert resolver_pid_path.exists(), "the real resolver child must start before cancellation"
        resolver_pid = int(resolver_pid_path.read_text())
        started = time.monotonic()
        cancel.set()
        assert send_done.wait(2), "DNS cancellation must terminate and reap its resolver"
        assert time.monotonic() - started < 2
        assert send_errors
        assert resolver_runs and resolver_runs[0].cancelled is True
        assert resolver_runs[0].cleanup_incomplete is False
        with pytest.raises(ProcessLookupError):
            os.kill(resolver_pid, 0)
    finally:
        cancel.set()
        transport.close()
        sender.join(timeout=2)


def test_fixed_http_transport_times_out_and_reaps_a_stalled_dns_resolver(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    resolver_runs: list[Any] = []
    resolver_pid_path = tmp_path / "resolver.pid"
    original_runner = responses_proxy_module.host_cli_runner

    def record_run(*args: Any, **kwargs: Any) -> Any:
        run = original_runner(*args, **kwargs)
        resolver_runs.append(run)
        return run

    monkeypatch.setattr(
        responses_proxy_module,
        "_DNS_RESOLVER_PROGRAM",
        "import os, pathlib, time; "
        f"pathlib.Path({str(resolver_pid_path)!r}).write_text(str(os.getpid())); "
        "time.sleep(60)",
    )
    monkeypatch.setattr(responses_proxy_module, "host_cli_runner", record_run)

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="resolution exceeded"):
        responses_proxy_module._resolve_endpoint_addresses(
            "provider.example",
            443,
            cancel=threading.Event(),
            deadline=time.monotonic() + 0.5,
        )

    assert time.monotonic() - started < 2
    assert resolver_runs and resolver_runs[0].timed_out is True
    assert resolver_runs[0].cleanup_incomplete is False
    assert resolver_pid_path.exists()
    resolver_pid = int(resolver_pid_path.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(resolver_pid, 0)


def test_fixed_http_transport_resolves_hostnames_in_the_bounded_helper() -> None:
    addresses = responses_proxy_module._resolve_endpoint_addresses(
        "localhost",
        443,
        cancel=threading.Event(),
        deadline=time.monotonic() + 2,
    )

    assert addresses
    assert all(
        family in {socket.AF_INET, socket.AF_INET6}
        and socktype == socket.SOCK_STREAM
        and sockaddr[1] == 443
        for family, socktype, _proto, sockaddr in addresses
    )


def test_fixed_http_transport_never_retries_a_failed_request(monkeypatch: Any) -> None:
    attempts = 0

    class _Connection:
        def __init__(self, _host: str, _port: int | None, *, timeout: float) -> None:
            assert timeout == 3.0

        def connect(self) -> None:
            pass

        def request(self, *_args: Any, **_kwargs: Any) -> None:
            nonlocal attempts
            attempts += 1
            raise OSError("provider unavailable")

        def close(self) -> None:
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", _Connection)
    transport = FixedHttpResponsesTransport(
        endpoint="https://provider.example/v1/responses",
        authorization="Bearer host-secret",
    )
    request = type(
        "Request",
        (),
        {
            "body": _body(),
            "headers": (("content-type", "application/json"),),
            "timeout_s": 3.0,
        },
    )()

    with pytest.raises(OSError, match="provider unavailable"):
        transport.send(request, threading.Event())
    transport.close()

    assert attempts == 1


def test_host_descriptor_never_serializes_upstream_route_or_credential(tmp_path: Path) -> None:
    transport = FixedHttpResponsesTransport(
        endpoint="https://provider.example/v1/responses",
        authorization="Bearer host-secret",
    )
    with _host(tmp_path, transport) as host:
        descriptor = host.descriptor_path.read_text()
        assert "host-secret" not in descriptor
        assert "provider.example" not in descriptor


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://provider.example/v1/responses",
        "https://provider.example/v1/chat/completions",
        "https://user:secret@provider.example/v1/responses",
        "https://provider.example/v1/responses?deployment=other",
        "https://provider.example:not-a-port/v1/responses",
        "https://provider.example:70000/v1/responses",
    ],
)
def test_fixed_http_transport_rejects_mutable_or_insecure_routes(endpoint: str) -> None:
    with pytest.raises(ValueError):
        FixedHttpResponsesTransport(endpoint=endpoint, authorization="Bearer host-secret")


def test_tool_projection_matches_non_deferred_function_shape() -> None:
    tool = ResponsesFunctionTool.from_function_tool(
        {
            "type": "function",
            "name": "vla_act",
            "description": "Act",
            "inputSchema": {"type": "object", "properties": {}},
        }
    )
    assert tool.as_request_record() == {
        "type": "function",
        "name": "vla_act",
        "description": "Act",
        "strict": False,
        "parameters": {"type": "object", "properties": {}},
    }
