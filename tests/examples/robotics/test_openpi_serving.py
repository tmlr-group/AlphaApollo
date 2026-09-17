"""Real CPU WebSocket contracts for the shared OpenPI batching server."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import threading
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

client = pytest.importorskip("websockets.asyncio.client")
wire = pytest.importorskip("openpi_client.msgpack_numpy")
PATH = Path(__file__).resolve().parents[3] / "examples/robotics/services/openpi_serving.py"
SPEC = importlib.util.spec_from_file_location("tested_openpi_serving", PATH)
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)
Server = module.Server


class Adapter:
    def __init__(self, *, gate=None, failure=False):
        self.gate = gate
        self.entered = threading.Event()
        self.failure = failure
        self.calls = []
        self.threads = set()

    def prepare(self, obs, key):
        self.threads.add(threading.get_ident())
        if obs.get("bad"):
            raise ValueError("invalid observation")
        sequence = 0 if key is None else key
        return SimpleNamespace(inputs=obs["value"], rng=sequence, key=sequence + 1)

    def infer(self, prepared):
        self.threads.add(threading.get_ident())
        self.calls.append([(item.inputs, item.rng) for item in prepared])
        self.entered.set()
        if self.gate is not None and not self.gate.wait(3):
            raise TimeoutError("test did not release inference")
        if self.failure:
            self.failure = False
            raise RuntimeError("batch failed")
        return [
            {"actions": np.full((10, 7), item.inputs + item.rng, dtype=np.float32)}
            for item in prepared
        ]


@asynccontextmanager
async def running(adapter, **options):
    server = Server(policy=adapter, host="127.0.0.1", port=0, **options)
    task = asyncio.create_task(server.run())
    await asyncio.wait_for(server.ready.wait(), 3)
    port = server._server.sockets[0].getsockname()[1]
    try:
        yield server, f"ws://127.0.0.1:{port}"
    finally:
        if adapter.gate is not None:
            adapter.gate.set()
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 5)
        assert task.cancelled()
        assert server.stats()["active_connections"] == 0


@asynccontextmanager
async def connection(uri):
    async with client.connect(uri) as socket:
        metadata = wire.unpackb(await socket.recv())
        yield socket, metadata


async def infer(socket, value):
    await socket.send(wire.packb({"value": value}))
    return wire.unpackb(await socket.recv())


async def until(predicate):
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition did not become true")


def test_batch():
    async def scenario():
        adapter = Adapter()
        async with running(adapter, max_wait_ms=30) as (server, uri):
            async with connection(uri) as (left, metadata):
                async with connection(uri) as (right, other):
                    assert metadata == other
                    assert metadata["alphaapollo"]["serving"] == {
                        "version": 1,
                        "mode": "batch",
                        "sessions": "connection",
                        "rng": "isolated",
                        "max_batch_size": 2,
                        "max_wait_ms": 30.0,
                    }
                    first, second = await asyncio.gather(infer(left, 10), infer(right, 20))
                    np.testing.assert_array_equal(first["actions"], np.full((10, 7), 10))
                    np.testing.assert_array_equal(second["actions"], np.full((10, 7), 20))
                    assert first["server_timing"]["batch_size"] == 2
                    assert first["server_timing"]["batch_id"] == second["server_timing"]["batch_id"]
                    assert (
                        first["server_timing"]["request_id"]
                        != second["server_timing"]["request_id"]
                    )
                third = await infer(left, 10)
                assert third["actions"][0, 0] == 11
            # New runs get fresh connection state without reloading the model.
            async with connection(uri) as (fresh, _):
                fourth = await infer(fresh, 10)
                assert fourth["actions"][0, 0] == 10
            assert adapter.calls == [[(10, 0), (20, 0)], [(10, 1)], [(10, 0)]]
            assert len(adapter.threads) == 1
            assert threading.get_ident() not in adapter.threads
            stats = server.stats()
            assert stats["batch_sizes"] == {"2": 1, "1": 2}
            assert stats["requests"] == stats["inference_requests"] == 4
            assert [row["sequence"] for row in stats["recent"]] == [1, 1, 2, 1]
            assert all(len(row["action_sha256"]) == 64 for row in stats["recent"])

    asyncio.run(scenario())


def test_prepare():
    async def scenario():
        adapter = Adapter()
        async with running(adapter, max_wait_ms=30) as (server, uri):
            async with connection(uri) as (bad, _), connection(uri) as (good, _):
                await bad.send(wire.packb({"bad": True}))
                await good.send(wire.packb({"value": 9}))
                error, response = await asyncio.gather(bad.recv(), good.recv())
                assert "invalid observation" in error
                assert wire.unpackb(response)["actions"][0, 0] == 9
                assert adapter.calls == [[(9, 0)]]
                assert server.stats()["batch_sizes"] == {"1": 1}
                assert server.stats()["counts"]["failed"] == 1

    asyncio.run(scenario())


def test_failure():
    async def scenario():
        adapter = Adapter(failure=True)
        async with running(adapter, max_wait_ms=30) as (server, uri):
            async with connection(uri) as (left, _), connection(uri) as (right, _):
                await left.send(wire.packb({"value": 1}))
                await right.send(wire.packb({"value": 2}))
                errors = await asyncio.gather(left.recv(), right.recv())
                assert all("batch failed" in error for error in errors)
            async with connection(uri) as (fresh, _):
                assert (await infer(fresh, 3))["actions"][0, 0] == 3
            assert server.stats()["counts"]["failed"] == 2

    asyncio.run(scenario())


def test_cancel():
    async def scenario():
        adapter = Adapter()
        async with running(adapter, max_wait_ms=100) as (server, uri):
            async with connection(uri) as (cancelled, _):
                await cancelled.send(wire.packb({"value": 1, "array": np.zeros((2, 2))}))
                await until(lambda: server.stats()["queued"] == 1)
            await until(lambda: server.stats()["queued"] == 0)
            async with connection(uri) as (fresh, _):
                assert (await infer(fresh, 8))["actions"][0, 0] == 8
            assert adapter.calls == [[(8, 0)]]
            assert server.stats()["counts"]["cancelled"] == 1

    asyncio.run(scenario())


def test_responsive():
    async def scenario():
        gate = threading.Event()
        adapter = Adapter(gate=gate)
        async with running(adapter, max_wait_ms=1) as (server, uri):
            async with connection(uri) as (slow, _):
                await slow.send(wire.packb({"value": 1}))
                assert await asyncio.to_thread(adapter.entered.wait, 2)
                pong = await slow.ping()
                await asyncio.wait_for(pong, 0.5)
                async with connection(uri) as (_, metadata):
                    assert metadata["alphaapollo"]["serving"]["rng"] == "isolated"

                def fetch(path):
                    with urllib.request.urlopen(
                        uri.replace("ws:", "http:") + path, timeout=1
                    ) as response:
                        return response.status, response.read()

                status, body = await asyncio.to_thread(fetch, "/healthz")
                assert status == 200 and body == b"OK\n"
                status, body = await asyncio.to_thread(fetch, "/stats")
                assert status == 200 and json.loads(body)["requests"] == 1
                await slow.close()
                gate.set()
                await until(lambda: server.stats()["inference_requests"] == 1)
            async with connection(uri) as (fresh, _):
                assert (await infer(fresh, 5))["actions"][0, 0] == 5

    asyncio.run(scenario())


def test_capacity():
    async def scenario():
        gate = threading.Event()
        adapter = Adapter(gate=gate)
        async with running(adapter, max_wait_ms=100, queue_size=2) as (server, uri):
            async with (
                connection(uri) as (one, _),
                connection(uri) as (two, _),
                connection(uri) as (three, _),
                connection(uri) as (four, _),
                connection(uri) as (five, _),
            ):
                await one.send(wire.packb({"value": 1}))
                await two.send(wire.packb({"value": 2}))
                assert await asyncio.to_thread(adapter.entered.wait, 2)
                await three.send(wire.packb({"value": 3}))
                await four.send(wire.packb({"value": 4}))
                await until(lambda: server.stats()["queued"] == 2)
                await five.send(wire.packb({"value": 5}))
                assert "queue is full" in await five.recv()
                gate.set()
                responses = await asyncio.gather(*(sock.recv() for sock in (one, two, three, four)))
                assert [wire.unpackb(value)["actions"][0, 0] for value in responses] == [1, 2, 3, 4]
                assert server.stats()["counts"]["rejected"] == 1
                assert len(adapter.calls) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "options",
    [
        {"max_batch_size": True},
        {"max_batch_size": 1},
        {"max_batch_size": 2.0},
        {"queue_size": 1},
        {"max_wait_ms": float("nan")},
        {"max_wait_ms": float("inf")},
        {"max_wait_ms": -1},
        {"max_wait_ms": True},
        {"metadata": {"alphaapollo": {"serving": {}}}},
    ],
)
def test_options(options):
    with pytest.raises(ValueError):
        Server(policy=Adapter(), **options)


def test_shutdown():
    async def scenario():
        gate = threading.Event()
        adapter = Adapter(gate=gate)
        server = Server(policy=adapter, host="127.0.0.1", port=0, max_wait_ms=0)
        task = asyncio.create_task(server.run())
        await asyncio.wait_for(server.ready.wait(), 3)
        uri = f"ws://127.0.0.1:{server._server.sockets[0].getsockname()[1]}"
        try:
            async with connection(uri) as (socket, _):
                await socket.send(wire.packb({"value": 1}))
                assert await asyncio.to_thread(adapter.entered.wait, 2)
                task.cancel()
                await asyncio.sleep(0.03)
                assert not task.done(), "in-flight model call must drain before shutdown"
                gate.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 3)
            assert server.stats()["closing"] is True
            assert server.stats()["active_connections"] == 0
            assert not any(thread.is_alive() for thread in server._executor._threads)
        finally:
            gate.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_retention():
    async def scenario():
        adapter = Adapter()
        async with running(adapter, max_wait_ms=0) as (server, uri):
            async with connection(uri) as (socket, _):
                for _ in range(260):
                    await infer(socket, 0)
            stats = server.stats()
            assert stats["requests"] == stats["inference_requests"] == 260
            assert stats["batch_sizes"] == {"1": 260}
            assert len(stats["recent"]) == stats["recent_limit"] == 256
            assert stats["recent"][0]["sequence"] == 5

    asyncio.run(scenario())


def test_malformed():
    async def scenario():
        adapter = Adapter()
        adapter.infer = lambda prepared: []
        async with running(adapter, max_wait_ms=30) as (server, uri):
            async with connection(uri) as (left, _), connection(uri) as (right, _):
                await left.send(wire.packb({"value": 1}))
                await right.send(wire.packb({"value": 2}))
                errors = await asyncio.gather(left.recv(), right.recv())
                assert all("output count" in error for error in errors)
                assert server.stats()["counts"]["failed"] == 2

    asyncio.run(scenario())
