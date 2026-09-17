"""Real CPU WebSocket handshakes for explicitly shared OpenPI deployments."""

from __future__ import annotations

import asyncio
import copy
import threading
from queue import Queue

import numpy as np
import pytest

from alphaapollo.common.generation.vla.openpi import OpenPIClientPolicy, _serving
from tests.common.generation.vla.test_openpi import EXPECTED_IDENTITY, _server_metadata

SERVING = {
    "version": 1,
    "mode": "batch",
    "sessions": "connection",
    "rng": "isolated",
    "max_batch_size": 4,
    "max_wait_ms": 5.0,
}


@pytest.fixture
def service():
    """One constructed CPU policy endpoint; no model or GPU is loaded."""
    from openpi_client import msgpack_numpy
    from websockets.asyncio.server import serve

    ready = Queue()

    class Service:
        def __init__(self):
            self.metadata = _server_metadata(serving=copy.deepcopy(SERVING))
            self.connections = 0
            self.closed = 0
            self.calls = []
            self.active = 0
            self.peak = 0
            self.pair = False
            self.error = None

        async def handle(self, socket):
            self.connections += 1
            identity = self.connections
            try:
                # Volatile per-connection data deliberately stays outside alphaapollo.
                await socket.send(
                    msgpack_numpy.Packer().pack({**self.metadata, "session": {"id": identity}})
                )
                async for raw in socket:
                    request = msgpack_numpy.unpackb(raw)
                    self.calls.append((identity, request))
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                    if len(self.calls) >= 2:
                        self.gate.set()
                    try:
                        if self.pair:
                            await asyncio.wait_for(self.gate.wait(), 10)
                        await asyncio.sleep(0.01)
                        await socket.send(
                            msgpack_numpy.Packer().pack(
                                {"actions": np.zeros((10, 7), dtype=np.float32)}
                            )
                        )
                    finally:
                        self.active -= 1
            finally:
                self.closed += 1

        async def run(self):
            self.loop = asyncio.get_running_loop()
            self.stop = asyncio.Event()
            self.gate = asyncio.Event()
            async with serve(self.handle, "127.0.0.1", 0, close_timeout=1) as server:
                self.port = server.sockets[0].getsockname()[1]
                ready.put(None)
                await self.stop.wait()

        def start(self):
            try:
                asyncio.run(self.run())
            except BaseException as error:
                self.error = error
                ready.put(error)

    instance = Service()
    thread = threading.Thread(target=instance.start, daemon=True)
    thread.start()
    error = ready.get(timeout=5)
    if error is not None:
        raise error
    try:
        yield instance
    finally:
        instance.loop.call_soon_threadsafe(instance.stop.set)
        thread.join(5)
        assert not thread.is_alive()
        assert instance.error is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("version", True),
        ("version", 2),
        ("mode", "serial"),
        ("sessions", "global"),
        ("rng", "global"),
        ("max_batch_size", True),
        ("max_batch_size", 1),
        ("max_batch_size", 2.0),
        ("max_wait_ms", True),
        ("max_wait_ms", -1),
        ("max_wait_ms", float("nan")),
        ("max_wait_ms", float("inf")),
    ],
)
def test_shared_capability_contract_is_type_strict(key, value):
    metadata = {**SERVING, key: value}
    with pytest.raises(ValueError, match="shared OpenPI"):
        _serving(metadata)


@pytest.mark.parametrize("value", [None, {}, {**SERVING, "unknown": True}])
def test_missing_or_unknown_shared_contract_is_rejected(value):
    with pytest.raises(ValueError, match="shared OpenPI"):
        _serving(value)


def test_real_shared_handshake_and_response(service):
    policy = OpenPIClientPolicy(
        host="127.0.0.1",
        port=service.port,
        expected=EXPECTED_IDENTITY,
        startup_timeout_s=3,
        infer_timeout_s=3,
        shared=True,
    )
    try:
        assert policy.provenance["server_reported"]["alphaapollo"]["serving"] == SERVING
        result = policy.infer({"prompt": "constructed input"})
        assert result["actions"].shape == (10, 7)
    finally:
        policy.close()
    assert len(service.calls) == 1


@pytest.mark.parametrize("shared", [False, True])
def test_legacy_service_allowed_only_when_sharing_is_not_requested(service, shared):
    service.metadata["alphaapollo"].pop("serving")
    kwargs = dict(
        host="127.0.0.1",
        port=service.port,
        expected=EXPECTED_IDENTITY,
        startup_timeout_s=3,
        infer_timeout_s=3,
        shared=shared,
    )
    if shared:
        with pytest.raises(ValueError, match="shared OpenPI"):
            OpenPIClientPolicy(**kwargs)
    else:
        OpenPIClientPolicy(**kwargs).close()
    assert not service.calls


def test_shared_option_is_validated_before_network():
    with pytest.raises(ValueError, match="shared must be a bool"):
        OpenPIClientPolicy(
            host="unreachable.invalid",
            port=1,
            expected=EXPECTED_IDENTITY,
            startup_timeout_s=1,
            infer_timeout_s=1,
            shared="true",
        )
