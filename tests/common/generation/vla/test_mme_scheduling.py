"""Real CPU WebSocket scheduling around synchronous, event-controlled models."""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import pytest

from alphaapollo.common.generation.vla.mme import MMEServer


class Slow:
    def __init__(self, operation):
        self.operation = operation
        self.entered = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = []
        self.threads = []

    def call(self, operation):
        self.calls.append(operation)
        self.threads.append(threading.get_ident())
        if operation == self.operation:
            self.entered.set()
            if not self.release.wait(5):
                raise TimeoutError("test did not release the synchronous model operation")
            self.finished.set()

    def reset(self):
        self.call("reset")

    def add_buffer(self, observation):
        self.call("add_buffer")

    def infer(self, observation):
        self.call("infer")
        return {"actions": np.zeros((20, 8), dtype=np.float32)}


def payload(operation):
    if operation == "reset":
        return {"reset": True}
    if operation == "add_buffer":
        return {
            "add_buffer": True,
            "images": np.zeros((2, 1, 2, 3, 3), dtype=np.uint8),
            "state": np.zeros((2, 8), dtype=np.float32),
            "exec_start_idx": 1,
        }
    return {
        "observation/image": np.zeros((2, 3, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((2, 3, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "public instruction",
    }


async def send(socket, operation):
    from openpi_client import msgpack_numpy

    await socket.send(msgpack_numpy.Packer().pack(payload(operation)))


async def prepare(socket, operation):
    await socket.recv()  # Receive metadata and establish the first connection's lease.
    for preceding in ("reset", "add_buffer"):
        if preceding == operation:
            break
        await send(socket, preceding)
        await asyncio.wait_for(socket.recv(), 2)


async def reject(uri):
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed

    async with connect(uri, open_timeout=2, close_timeout=1) as other:
        with pytest.raises(ConnectionClosed) as closed:
            await asyncio.wait_for(other.recv(), 2)
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == 1013


@pytest.mark.parametrize("operation", ["reset", "add_buffer", "infer"])
def test_slow_model_keeps_real_ping_and_lease_rejection_responsive(operation):
    from openpi_client import msgpack_numpy
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    async def run():
        policy = Slow(operation)
        service = MMEServer(policy, {})
        loop_thread = threading.get_ident()
        try:
            async with serve(service.handle, "127.0.0.1", 0, close_timeout=1) as server:
                uri = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(uri, close_timeout=1) as socket:
                    await prepare(socket, operation)
                    await send(socket, operation)
                    assert await asyncio.wait_for(asyncio.to_thread(policy.entered.wait, 2), 3)
                    assert not policy.finished.is_set()
                    assert not policy.release.is_set()
                    # These are actual WebSocket control frames while the model
                    # is still synchronously blocked in another OS thread.
                    pong = await socket.ping(b"model-call-pending")
                    await asyncio.wait_for(pong, 2)
                    await reject(uri)
                    assert not policy.finished.is_set()
                    assert not policy.release.is_set()
                    assert all(identifier != loop_thread for identifier in policy.threads)
                    policy.release.set()
                    response = msgpack_numpy.unpackb(await asyncio.wait_for(socket.recv(), 2))
                    if operation == "infer":
                        assert response["actions"].shape == (20, 8)
                    else:
                        assert response == {f"{operation}_finished": True}
                    assert not service._fatal
        finally:
            policy.release.set()

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["reset", "add_buffer", "infer"])
def test_cancelling_pending_model_quarantines_before_and_after_thread_finishes(operation):
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    async def run():
        policy = Slow(operation)
        service = MMEServer(policy, {})
        handlers = []

        async def handle(socket):
            handlers.append(asyncio.current_task())
            await service.handle(socket)

        try:
            async with serve(handle, "127.0.0.1", 0, close_timeout=1) as server:
                uri = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(uri, close_timeout=1) as socket:
                    await prepare(socket, operation)
                    await send(socket, operation)
                    assert await asyncio.wait_for(asyncio.to_thread(policy.entered.wait, 2), 3)
                    assert not policy.finished.is_set()
                    owner = handlers[0]
                    owner.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await owner
                    assert service._owner is None
                    assert service._fatal
                    # Cancelling asyncio.to_thread doesn't cancel its synchronous
                    # work. No new session may touch that still-running policy.
                    assert not policy.finished.is_set()
                    await reject(uri)
                    policy.release.set()
                    assert await asyncio.wait_for(asyncio.to_thread(policy.finished.wait, 2), 3)
                    await reject(uri)
                    assert policy.calls.count(operation) == 1
        finally:
            policy.release.set()

    asyncio.run(run())
