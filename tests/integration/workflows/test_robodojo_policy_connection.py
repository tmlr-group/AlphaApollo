"""Native OpenPI loopback regressions; no Isaac Sim, checkpoint, or GPU needed."""

import asyncio
import socket
import threading
import time
from concurrent.futures import Future
from contextlib import contextmanager

import pytest

from alphaapollo.domains.robotics.planning.evaluator import RunScopedVLAAdapter
from alphaapollo.domains.robotics.planning.methods._agentic.vla_provider import AgenticVLAProvider
from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import connect_robodojo_policy
from alphaapollo.domains.robotics.tools.vla import VLARequest
from alphaapollo.workflows.setup.robotics.providers import (
    _robodojo_vla_options,
    _RoboDojoPolicyConnection,
)
from tests.unit.common.execution.robotics.test_robodojo_backend import Policy, setup  # noqa: F401


def options(port=8000, **overrides):
    return _robodojo_vla_options(
        dict(host="127.0.0.1", port=port, checkpoint_sha256="a" * 64, **overrides)
    )


@pytest.fixture
def native():
    # The pinned client is provisioned separately from Apollo (see docs/domains/robotics/setup.md).
    pytest.importorskip("openpi_client.websocket_client_policy")
    from openpi_client import msgpack_numpy

    pytest.importorskip("websockets", minversion="15")
    return msgpack_numpy


@contextmanager
def server(handler, **kwargs):
    """A separate event loop reproduces native synchronous inference blocking pongs."""
    from websockets.asyncio.server import serve

    ready = Future()

    async def run():
        stop = asyncio.Event()
        async with serve(handler, "127.0.0.1", 0, **kwargs) as listener:
            ready.set_result(
                (asyncio.get_running_loop(), stop, listener.sockets[0].getsockname()[1])
            )
            await stop.wait()

    def worker():
        try:
            asyncio.run(run())
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                raise

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    loop, stop, port = ready.result(timeout=3)
    try:
        yield port
    finally:
        loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=3)
        assert not thread.is_alive(), "loopback server leaked"


def test_connection_refused_stops_at_startup_deadline(native):
    # Release an ephemeral port so the OS rejects connection attempts.
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="RoboDojo policy startup exceeded"):
        connect_robodojo_policy(host="127.0.0.1", port=port, startup_timeout_s=0.2)
    assert time.monotonic() - started < 1


def test_websocket_upgrade_timeout_closes_tcp_socket(native):
    disconnected = threading.Event()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(2)

        def no_upgrade():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(2)
                while conn.recv(4096):
                    pass
                disconnected.set()

        thread = threading.Thread(target=no_upgrade, daemon=True)
        thread.start()
        try:
            started = time.monotonic()
            with pytest.raises(TimeoutError):
                connect_robodojo_policy(
                    host="127.0.0.1", port=listener.getsockname()[1], startup_timeout_s=0.1
                )
            assert time.monotonic() - started < 1
            assert disconnected.wait(1)
        finally:
            thread.join(timeout=3)
        assert not thread.is_alive()


@pytest.mark.parametrize("frame", [None, b"\xc1"])
def test_missing_or_malformed_metadata_closes_connection(native, frame):
    disconnected = threading.Event()

    async def handler(ws):
        if frame is not None:
            await ws.send(frame)
        await ws.wait_closed()
        disconnected.set()

    with server(handler) as port:
        started = time.monotonic()
        error = TimeoutError if frame is None else ValueError
        with pytest.raises(error):
            connect_robodojo_policy(host="127.0.0.1", port=port, startup_timeout_s=0.1)
        assert time.monotonic() - started < 1
        assert disconnected.wait(1)


def test_connection_and_metadata_share_one_budget(native, monkeypatch):
    import websockets.sync.client

    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    class Connection:
        def recv(self, timeout):
            assert timeout == pytest.approx(3.0)
            return native.packb(Policy().get_server_metadata())

    def connect(uri, **kwargs):
        assert kwargs["open_timeout"] == 10
        now[0] += 7
        return Connection()

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    policy = connect_robodojo_policy(host="127.0.0.1", port=8000, startup_timeout_s=10)
    assert policy.get_server_metadata()["inferences"] == 0


def test_wrong_policy_identity_closes_connection(native):
    disconnected = threading.Event()

    async def handler(ws):
        metadata = Policy().get_server_metadata()
        metadata["checkpoint_sha256"] = "b" * 64
        await ws.send(native.packb(metadata))
        await ws.wait_closed()
        disconnected.set()

    with server(handler) as port:
        with pytest.raises(ValueError, match="fresh identified"):
            _RoboDojoPolicyConnection(options(port), lambda ref: b"")
        assert disconnected.wait(1)


@pytest.mark.parametrize("inference_timeout", [0.06, 2.0])
def test_slow_native_inference_respects_only_apollo_deadline(
    native,
    setup,  # noqa: F811
    monkeypatch,
    inference_timeout,
):
    import websockets.sync.client
    from websockets.exceptions import ConnectionClosed

    real_connect = websockets.sync.client.connect

    def fast_heartbeat(*args, **kwargs):
        # Scale down the 20s/20s heartbeat to reproduce a 45s compile in 250ms.
        kwargs["ping_interval"] = 0.02
        kwargs.setdefault("ping_timeout", 0.04)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(websockets.sync.client, "connect", fast_heartbeat)
    policy = Policy()
    requests = []
    disconnected = threading.Event()

    async def handler(ws):
        try:
            await ws.send(native.packb(policy.get_server_metadata()))
            request = native.unpackb(await ws.recv())
            requests.append(request)
            time.sleep(0.25)  # Native inference blocks the event loop and pong replies.
            await ws.send(native.packb(policy.infer(request)))
            await ws.wait_closed()
        except ConnectionClosed:
            pass
        finally:
            disconnected.set()

    with server(handler) as port:
        connection = _RoboDojoPolicyConnection(options(port), setup.store.get)
        adapter = RunScopedVLAAdapter(connection, close_policy=connection.close)
        provider = AgenticVLAProvider(
            adapter=adapter, prediction_horizon=50, replan_steps=10, poison=adapter.quarantine
        )
        request = VLARequest("build tower", setup.episode.observe(), 3, timeout_s=inference_timeout)
        try:
            if inference_timeout < 0.25:
                started = time.monotonic()
                with pytest.raises(TimeoutError, match="no retry"):
                    provider.predict(request)
                assert time.monotonic() - started < 0.2
                with pytest.raises(RuntimeError, match="permanently fatal"):
                    provider.predict(request)
                assert disconnected.wait(2)
            else:
                result = provider.predict(request)
                assert len(result.actions) == 3
                assert result.provider == "robodojo_openpi"
                assert result.metadata["replanning"]["native_action_count"] == 50
                assert result.metadata["replanning"]["exposed_action_count"] == 3
        finally:
            connection.close()
        assert disconnected.wait(1)
        assert len(requests) == 1
