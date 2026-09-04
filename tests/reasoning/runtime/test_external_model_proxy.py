# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import base64
import json
import queue
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external.bridge import model_proxy as model_proxy_module
from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    MODEL_PROXY_DESCRIPTOR_NAME,
    PROTOCOL_VERSION,
    HostModelProxy,
    ModelImageContent,
    ModelMessage,
    ModelProviderError,
    ModelProxyCancelledError,
    ModelProxyChunkEvent,
    ModelProxyCompleteEvent,
    ModelProxyErrorEvent,
    ModelProxyHostError,
    ModelProxyIdentity,
    ModelProxyProtocolError,
    ModelProxyRemoteError,
    ModelTextContent,
    ModelTokenUsage,
    ProviderChunk,
    ProviderComplete,
    SandboxModelProxyClient,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    AuthenticatedTaskSocketClient,
    AuthenticatedTaskSocketServer,
    TaskSocketProtocolError,
)

EPISODE_ID = "episode-model-proxy"
IDENTITY = ModelProxyIdentity(
    provider="openai-compatible",
    model="test/model-v1",
    endpoint_identity="reviewed-endpoint-v1",
)
MESSAGE = ModelMessage(role="user", content=(ModelTextContent("hello"),))


class _StreamingProvider:
    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.close_calls = 0

    def generate(self, request: Any, cancel: threading.Event) -> Iterable[Any]:
        self.requests.append(request)
        assert cancel.is_set() is False
        yield ProviderChunk((ModelTextContent("hel"),))
        yield ProviderChunk(
            (
                ModelImageContent(
                    data=base64.b64encode(b"image").decode("ascii"),
                    mime_type="image/png",
                ),
            )
        )
        yield ProviderComplete(
            finish_reason="stop",
            usage=ModelTokenUsage(input_tokens=3, output_tokens=2, total_tokens=5),
        )

    def close(self) -> None:
        self.close_calls += 1


def _host(
    tmp_path: Path,
    provider: Any,
    *,
    identity: ModelProxyIdentity = IDENTITY,
    timeout_s: float = 1.0,
    max_attempts: int = 3,
    close_timeout_s: float = 2.0,
) -> HostModelProxy:
    return HostModelProxy(
        episode_id=EPISODE_ID,
        descriptor_path=tmp_path / MODEL_PROXY_DESCRIPTOR_NAME,
        identity=identity,
        provider_handler=provider,
        request_timeout_s=timeout_s,
        max_attempts=max_attempts,
        close_timeout_s=close_timeout_s,
    )


def _client(
    host: HostModelProxy,
    *,
    identity: ModelProxyIdentity = IDENTITY,
    timeout_s: float = 1.0,
) -> SandboxModelProxyClient:
    return SandboxModelProxyClient(
        host.descriptor_path,
        episode_id=EPISODE_ID,
        identity=identity,
        request_timeout_s=timeout_s,
    )


def _wire_request(
    request_id: str,
    *,
    identity: ModelProxyIdentity = IDENTITY,
    timeout_ms: int = 1000,
) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "kind": "generate",
        "episode_id": EPISODE_ID,
        "identity": identity.as_record(),
        "request_id": request_id,
        "stream": True,
        "timeout_ms": timeout_ms,
        "messages": [MESSAGE.as_record()],
    }


def test_real_uds_stream_freezes_identity_content_and_monotonic_events(tmp_path: Path) -> None:
    provider = _StreamingProvider()
    host = _host(tmp_path, provider)
    descriptor_path = host.descriptor_path
    socket_path = host.socket_path
    try:
        with _client(host) as client:
            events = list(client.stream(request_id="stream-1", messages=(MESSAGE,)))

        assert [event.sequence for event in events] == [0, 1, 2]
        assert isinstance(events[0], ModelProxyChunkEvent)
        assert events[0].content == (ModelTextContent("hel"),)
        assert isinstance(events[1], ModelProxyChunkEvent)
        assert events[1].content[0].mime_type == "image/png"
        assert isinstance(events[2], ModelProxyCompleteEvent)
        assert events[2].usage == ModelTokenUsage(3, 2, 5)

        [request] = provider.requests
        assert request.episode_id == EPISODE_ID
        assert request.request_id == "stream-1"
        assert request.identity is IDENTITY
        assert request.messages == (MESSAGE,)
        assert request.stream is True
        assert request.timeout_s == 1.0
    finally:
        host.close()
        host.close()

    assert provider.close_calls == 1
    assert not descriptor_path.exists()
    assert not socket_path.exists()


def test_non_streaming_coalesces_chunks_and_duplicate_request_fails_closed(
    tmp_path: Path,
) -> None:
    provider = _StreamingProvider()
    with _host(tmp_path, provider) as host, _client(host) as client:
        result = client.complete(request_id="one", messages=(MESSAGE,))
        assert result.content[0] == ModelTextContent("hel")
        assert isinstance(result.content[1], ModelImageContent)
        assert result.finish_reason == "stop"

        with pytest.raises(ModelProxyRemoteError) as raised:
            client.complete(request_id="one", messages=(MESSAGE,))

    assert raised.value.code == "duplicate_request"
    assert len(provider.requests) == 1


def test_server_owned_retry_is_not_a_client_override(tmp_path: Path) -> None:
    class _RetryingProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, _request: Any, _cancel: threading.Event) -> Iterable[Any]:
            self.calls += 1
            if self.calls == 1:
                raise ModelProviderError("rate_limited")
            yield ProviderChunk((ModelTextContent("ok"),))

    provider = _RetryingProvider()
    with _host(tmp_path, provider, max_attempts=2) as host, _client(host) as client:
        result = client.complete(request_id="retry", messages=(MESSAGE,))

    assert result.content == (ModelTextContent("ok"),)
    assert provider.calls == 2


def test_provider_failure_after_a_chunk_is_not_retried(tmp_path: Path) -> None:
    class _PartialProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, _request: Any, _cancel: threading.Event) -> Iterable[Any]:
            self.calls += 1
            yield ProviderChunk((ModelTextContent("partial"),))
            raise ModelProviderError("unavailable")

    provider = _PartialProvider()
    with _host(tmp_path, provider, max_attempts=3) as host, _client(host) as client:
        events = list(client.stream(request_id="partial", messages=(MESSAGE,)))

    assert isinstance(events[0], ModelProxyChunkEvent)
    assert isinstance(events[1], ModelProxyErrorEvent)
    assert events[1].code == "provider_unavailable"
    assert events[1].retryable is False
    assert provider.calls == 1


def test_timeout_sets_provider_cancellation_and_returns_a_safe_terminal_error(
    tmp_path: Path,
) -> None:
    class _WaitingProvider:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.cancelled = threading.Event()

        def generate(self, _request: Any, cancel: threading.Event) -> Iterable[Any]:
            self.started.set()
            while not cancel.wait(0.005):
                pass
            self.cancelled.set()
            if False:
                yield ProviderComplete()

    provider = _WaitingProvider()
    with _host(tmp_path, provider, timeout_s=0.03) as host, _client(host, timeout_s=0.03) as client:
        with pytest.raises(ModelProxyRemoteError) as raised:
            client.complete(request_id="timeout", messages=(MESSAGE,))

        assert provider.started.wait(1)
        assert provider.cancelled.wait(1)

    assert raised.value.code == "request_timeout"


def test_cancellation_uses_a_second_authenticated_connection(tmp_path: Path) -> None:
    class _WaitingProvider:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.cancelled = threading.Event()

        def generate(self, _request: Any, cancel: threading.Event) -> Iterable[Any]:
            self.started.set()
            while not cancel.wait(0.005):
                pass
            self.cancelled.set()
            if False:
                yield ProviderComplete()

    provider = _WaitingProvider()
    stop = threading.Event()
    outcomes: list[BaseException] = []
    with _host(tmp_path, provider, timeout_s=2) as host, _client(host, timeout_s=2) as client:

        def complete() -> None:
            try:
                client.complete(request_id="cancel", messages=(MESSAGE,), cancel=stop)
            except BaseException as exc:  # noqa: BLE001 - asserted below
                outcomes.append(exc)

        thread = threading.Thread(target=complete)
        thread.start()
        assert provider.started.wait(1)
        stop.set()
        thread.join(timeout=2)

        assert not thread.is_alive()
        assert provider.cancelled.wait(1)

    [outcome] = outcomes
    assert isinstance(outcome, ModelProxyRemoteError)
    assert outcome.code == "request_cancelled"


def test_pre_cancelled_request_never_reaches_the_host(tmp_path: Path) -> None:
    provider = _StreamingProvider()
    stop = threading.Event()
    stop.set()
    with _host(tmp_path, provider) as host, _client(host) as client:
        with pytest.raises(ModelProxyCancelledError):
            list(client.stream(request_id="pre-cancel", messages=(MESSAGE,), cancel=stop))
    assert provider.requests == []


def test_malformed_identity_timeout_and_client_override_fields_are_rejected(
    tmp_path: Path,
) -> None:
    provider = _StreamingProvider()
    wrong_identity = ModelProxyIdentity("other", IDENTITY.model, IDENTITY.endpoint_identity)
    with _host(tmp_path, provider) as host:
        with _client(host, identity=wrong_identity) as wrong_client:
            with pytest.raises(ModelProxyRemoteError) as identity_error:
                wrong_client.complete(request_id="wrong-identity", messages=(MESSAGE,))
        assert identity_error.value.code == "identity_mismatch"

        with _client(host, timeout_s=0.5) as wrong_timeout:
            with pytest.raises(ModelProxyRemoteError) as timeout_error:
                wrong_timeout.complete(request_id="wrong-timeout", messages=(MESSAGE,))
        assert timeout_error.value.code == "timeout_mismatch"

        with AuthenticatedTaskSocketClient(
            host.descriptor_path,
            expected_episode_id=EPISODE_ID,
            max_message_bytes=9 * 1024 * 1024,
        ) as raw:
            overridden = _wire_request("overridden")
            overridden.update(
                {
                    "api_key": "must-not-pass",
                    "url": "https://private.invalid/v1",
                    "headers": {"Authorization": "secret"},
                    "max_retries": 99,
                    # Version 1 must fail instead of silently dropping upstream
                    # agent semantics it cannot yet represent losslessly.
                    "tools": [{"type": "function", "name": "finish"}],
                    "tool_choice": "auto",
                    "reasoning": {"effort": "high"},
                    "previous_response_id": "response-1",
                }
            )
            response = raw.request(overridden)
        assert response["error"]["code"] == "invalid_request"

        with AuthenticatedTaskSocketClient(
            host.descriptor_path,
            expected_episode_id=EPISODE_ID,
            max_message_bytes=9 * 1024 * 1024,
        ) as raw:
            malformed = raw.request(
                {
                    "version": PROTOCOL_VERSION,
                    "kind": "generate",
                    "request_id": "malformed",
                }
            )
        assert malformed["error"]["code"] == "invalid_request"

    assert provider.requests == []


def test_uncooperative_provider_makes_timeout_and_close_fail_loudly(tmp_path: Path) -> None:
    class _UncooperativeProvider:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = threading.Event()
            self.close_calls = 0

        def generate(self, _request: Any, _cancel: threading.Event) -> Iterable[Any]:
            self.started.set()
            self.release.wait()
            if False:
                yield ProviderComplete()

        def close(self) -> None:
            self.close_calls += 1

    provider = _UncooperativeProvider()
    host = _host(
        tmp_path,
        provider,
        timeout_s=0.02,
        close_timeout_s=0.05,
    )
    client = _client(host, timeout_s=0.02)
    try:
        with pytest.raises(ModelProxyRemoteError) as raised:
            client.complete(request_id="uncooperative", messages=(MESSAGE,))
        assert raised.value.code == "provider_cleanup_incomplete"
        assert provider.started.is_set()

        with pytest.raises(RuntimeError, match="provider_cleanup_incomplete"):
            host.close()
        assert provider.close_calls == 0
        assert (
            ModelProxyHostError(request_id="close", code="provider_cleanup_incomplete")
            in host.errors
        )

        provider.release.set()
        deadline = time.monotonic() + 1
        while True:
            try:
                host.close()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        host.close()
        assert provider.close_calls == 1
    finally:
        provider.release.set()
        client.close()
        try:
            host.close()
        except RuntimeError:
            pass


def test_inline_images_are_bounded_and_urls_or_paths_are_not_a_content_type() -> None:
    with pytest.raises(ModelProxyProtocolError, match="inline-base64"):
        ModelMessage(
            role="user",
            content=(
                {
                    "type": "image_url",
                    "url": "https://private.invalid/image.png",
                    "path": "/private/frame.png",
                },
            ),
        )
    with pytest.raises(ValueError, match="invalid base64"):
        ModelImageContent(data="not-base64", mime_type="image/png")


def test_response_content_limit_is_enforced_by_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _LargeProvider:
        def generate(self, _request: Any, _cancel: threading.Event) -> Iterable[Any]:
            yield ProviderChunk((ModelTextContent("123"),))
            yield ProviderChunk((ModelTextContent("456"),))

    with _host(tmp_path, _LargeProvider()) as host, _client(host) as client:
        monkeypatch.setattr(model_proxy_module, "MAX_MODEL_PROJECTED_CONTENT_CHARS", 4)
        events = list(
            client.stream(
                request_id="large",
                messages=(ModelMessage("user", (ModelTextContent("x"),)),),
            )
        )
        with pytest.raises(ModelProxyRemoteError) as sealed:
            client.complete(
                request_id="after-large-response",
                messages=(ModelMessage("user", (ModelTextContent("x"),)),),
            )

    assert isinstance(events[0], ModelProxyChunkEvent)
    assert isinstance(events[1], ModelProxyErrorEvent)
    assert events[1].code == "response_too_large"
    assert sealed.value.code == "proxy_failed"


def test_bounded_provider_queue_put_stops_when_the_consumer_is_cancelled() -> None:
    output: queue.Queue[Any] = queue.Queue(maxsize=1)
    output.put(object())
    cancel = threading.Event()
    outcomes: list[bool] = []

    thread = threading.Thread(
        target=lambda: outcomes.append(
            model_proxy_module._put_provider_event(output, object(), cancel)
        )
    )
    thread.start()
    time.sleep(0.03)
    assert thread.is_alive()

    cancel.set()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert outcomes == [False]


def test_fast_provider_stops_and_proxy_seals_when_stream_consumer_disconnects(
    tmp_path: Path,
) -> None:
    class _FastProvider:
        def __init__(self) -> None:
            self.produced = 0
            self.stopped = threading.Event()

        def generate(self, _request: Any, _cancel: threading.Event) -> Iterable[Any]:
            block = ModelTextContent("x" * (512 * 1024))
            try:
                for _ in range(64):
                    self.produced += 1
                    yield ProviderChunk((block,))
            finally:
                self.stopped.set()

    provider = _FastProvider()
    host = _host(tmp_path, provider, timeout_s=5, close_timeout_s=1)
    raw = AuthenticatedTaskSocketClient(
        host.descriptor_path,
        expected_episode_id=EPISODE_ID,
        max_message_bytes=9 * 1024 * 1024,
    )
    try:
        raw.send_message(_wire_request("disconnect", timeout_ms=5000))
        deadline = time.monotonic() + 2
        while (
            provider.produced < model_proxy_module._PROVIDER_QUEUE_MAX_EVENTS + 1
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        assert provider.produced >= model_proxy_module._PROVIDER_QUEUE_MAX_EVENTS + 1

        raw.close()
        assert provider.stopped.wait(2)
        # Eight MiB allows sixteen 512-KiB chunks. The seventeenth is
        # rejected before queueing even if the producer outruns disconnect.
        assert provider.produced <= 17

        deadline = time.monotonic() + 2
        while host.is_alive and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not host.is_alive
        assert any(
            error.code in {"client_disconnected", "delivery_failed", "response_too_large"}
            for error in host.errors
        )
        host.close()
        host.close()
    finally:
        raw.close()
        try:
            host.close()
        except RuntimeError:
            pass


def test_provider_secrets_private_paths_and_urls_never_cross_the_proxy(tmp_path: Path) -> None:
    api_key = "test-provider-credential-must-not-cross"
    private_path = "/private/episode/socket.sock"
    private_url = "https://credential.internal.example/v1"

    class _FailingProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, _request: Any, _cancel: threading.Event) -> Iterable[Any]:
            self.calls += 1
            raise RuntimeError(f"{api_key} {private_path} {private_url}")
            yield ProviderComplete()  # pragma: no cover

    provider = _FailingProvider()
    with _host(tmp_path, provider) as host, _client(host) as client:
        descriptor = json.loads(host.descriptor_path.read_text(encoding="utf-8"))
        with pytest.raises(ModelProxyRemoteError) as raised:
            client.complete(request_id="secret", messages=(MESSAGE,))
        with pytest.raises(ModelProxyRemoteError) as sealed:
            client.complete(request_id="after-fatal-error", messages=(MESSAGE,))
        public = json.dumps(host.metadata, sort_keys=True)
        audit = repr(host.errors)

    combined = f"{raised.value!s}\n{public}\n{audit}"
    assert api_key not in combined
    assert private_path not in combined
    assert private_url not in combined
    assert descriptor["token"] not in public
    assert descriptor["socket_path"] not in public
    assert host.metadata["identity"] == IDENTITY.as_record()
    assert sealed.value.code == "proxy_failed"
    assert provider.calls == 1

    with pytest.raises(ValueError, match="not a URL or path"):
        ModelProxyIdentity(
            provider="https://private.invalid",
            model=IDENTITY.model,
            endpoint_identity=IDENTITY.endpoint_identity,
        )


def test_cross_episode_and_forged_token_are_rejected_before_model_protocol(
    tmp_path: Path,
) -> None:
    provider = _StreamingProvider()
    with _host(tmp_path, provider) as host:
        with pytest.raises(TaskSocketProtocolError, match="another Episode"):
            AuthenticatedTaskSocketClient(
                host.descriptor_path,
                expected_episode_id="another-episode",
            )

        record = json.loads(host.descriptor_path.read_text(encoding="utf-8"))
        record["token"] = "x" * 48
        forged = tmp_path / "forged-model-descriptor.json"
        forged.write_text(json.dumps(record), encoding="utf-8")
        forged.chmod(0o600)
        with pytest.raises(TaskSocketProtocolError, match="authentication failed"):
            AuthenticatedTaskSocketClient(forged, expected_episode_id=EPISODE_ID)

        with _client(host) as client:
            assert client.complete(request_id="genuine", messages=(MESSAGE,)).content

        deadline = time.monotonic() + 1
        while host.rejected_authentications < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert host.rejected_authentications == 1


def test_client_rejects_non_monotonic_event_sequence_over_real_uds(tmp_path: Path) -> None:
    descriptor = tmp_path / MODEL_PROXY_DESCRIPTOR_NAME

    def handler(_message: Any) -> dict[str, Any]:
        return {
            "version": PROTOCOL_VERSION,
            "type": "complete",
            "request_id": "sequence",
            "sequence": 1,
            "finish_reason": "stop",
            "usage": ModelTokenUsage().as_record(),
        }

    with AuthenticatedTaskSocketServer(
        episode_id=EPISODE_ID,
        descriptor_path=descriptor,
        socket_path=tmp_path / ".sequence.sock",
        handler_factory=lambda: handler,
    ):
        with SandboxModelProxyClient(
            descriptor,
            episode_id=EPISODE_ID,
            identity=IDENTITY,
            request_timeout_s=1,
        ) as client:
            with pytest.raises(ModelProxyProtocolError, match="sequence"):
                list(client.stream(request_id="sequence", messages=(MESSAGE,)))
