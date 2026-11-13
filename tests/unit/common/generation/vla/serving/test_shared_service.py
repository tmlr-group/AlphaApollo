"""Real upstream dispatcher and protocol with a CPU model; no simulator or GPU claim."""

import asyncio
import importlib
import json
import socket
import time
from pathlib import Path

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.predict import (
    PredictPolicy,
    validate_service_options,
)


@pytest.fixture
def harness(monkeypatch):
    """Load the service against the installed pinned harness checkout."""
    vla_eval = pytest.importorskip("vla_eval")
    from alphacore.environments.robotics.protocol import RobotEvidenceError

    root = Path(vla_eval.__file__).resolve().parents[2]
    if root.name == "vla-evaluation-harness":
        monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(root.parent))
    try:
        return importlib.import_module("alphaapollo.domains.robotics.policy.serving.harness")
    except (RobotEvidenceError, RuntimeError) as exc:
        pytest.skip(f"pinned harness checkout unavailable: {exc}")


class Model(PredictPolicy):
    """Counts inferences per session and records model-thread concurrency."""

    def __init__(self, delay=0.01):
        self.delay = delay
        self.inflight = self.peak = 0
        self.calls = []

    def predict_batch(self, requests):
        self.inflight += 1
        self.peak = max(self.peak, self.inflight)
        self.calls.append(len(requests))
        time.sleep(self.delay)
        responses = []
        for session, observation in requests:
            session.state["calls"] = session.state.get("calls", 0) + 1
            responses.append(
                {
                    "actions": np.array([observation["value"], session.state["calls"]]),
                    "session_id": session.id,
                }
            )
        self.inflight -= 1
        return responses


def free_ports(count):
    sockets = [socket.socket() for _ in range(count)]
    try:
        for item in sockets:
            item.bind(("127.0.0.1", 0))
        return [item.getsockname()[1] for item in sockets]
    finally:
        for item in sockets:
            item.close()


def test_service_options_reject_the_single_request_path():
    good = dict(
        max_batch=2, window_ms=10.0, max_pending=4, request_timeout_s=1.0, port=1, harness_port=2
    )
    validate_service_options(**good)
    for change, message in (
        ({"max_batch": 1}, "max_batch >= 2"),
        ({"harness_port": None}, "harness_port"),
        ({"harness_port": 1}, "differ"),
        ({"max_pending": 1}, "max_pending"),
        ({"request_timeout_s": 0}, "request_timeout_s"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_service_options(**{**good, **change})


def test_native_clients_share_batches_and_keep_isolated_sessions(harness):
    from vla_eval.connection import Connection
    from vla_eval.model_servers.serve import serve_async

    model = Model()

    async def run():
        server = harness.HarnessPolicyServer(model, max_batch=4, window_ms=15)
        async with anyio_group() as group:
            port = await group.start(serve_async, server, "127.0.0.1", 0)

            async def client(index):
                connection = Connection(f"ws://127.0.0.1:{port}", timeout=5, max_retries=1)
                await connection.connect()
                try:
                    await connection.start_episode({"task": {"index": index}})
                    for call in range(4):
                        result = await connection.act({"value": index})
                        np.testing.assert_array_equal(result["actions"], [index, call + 1])
                    await connection.end_episode({"success": True})
                finally:
                    await connection.close()

            await asyncio.wait_for(asyncio.gather(*(client(i) for i in range(4))), timeout=15)
            group.cancel_scope.cancel()
        return server.snapshot()

    stats = asyncio.run(run())
    assert stats["requests"] == 16
    assert any(size > 1 for size in stats["batch_histogram"])
    assert not stats["failed"]


def anyio_group():
    import anyio

    return anyio.create_task_group()


def contexts(count):
    from vla_eval.model_servers.base import SessionContext

    result = []
    for index in range(count):
        context = SessionContext(str(index), "")
        context.received = []

        async def send(action, received=context.received):
            received.append(action)

        context._send_action_fn = send
        result.append(context)
    return result


async def _serve(server, scenario):
    async with anyio_group() as group:
        await server.on_serve_start(group)
        try:
            return await scenario()
        finally:
            group.cancel_scope.cancel()


def test_cancelled_request_does_not_overlap_the_next_model_call(harness):
    """The #628 defect: on max_batch=1 a cancelled request leaves its model call running."""
    model = Model(delay=0.5)
    first, second = contexts(2)

    async def scenario():
        request = asyncio.create_task(server.on_observation({"value": 1}, first))
        await asyncio.sleep(0.1)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await server.on_observation({"value": 2}, second)

    server = harness.HarnessPolicyServer(model, max_batch=2, window_ms=10.0)
    asyncio.run(_serve(server, scenario))
    assert model.peak == 1
    assert second.received and not server.failed


def test_a_disconnected_running_request_keeps_its_capacity_until_the_model_finishes(harness):
    """Review of #663: a client disconnect must not free capacity for still-running work."""
    model = Model(delay=0.5)
    first, second, third, later = contexts(4)

    async def scenario():
        running = asyncio.create_task(server.on_observation({"value": 1}, first))
        await asyncio.sleep(0.1)  # the model call is now in flight
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        assert server.snapshot()["accepted"] == 1
        waiting = asyncio.create_task(server.on_observation({"value": 2}, second))
        await asyncio.sleep(0.05)
        # Had the disconnect freed its slot, this third request would be admitted.
        with pytest.raises(RuntimeError, match="max_pending"):
            await server.on_observation({"value": 3}, third)
        await waiting
        await asyncio.sleep(0.05)
        assert server.snapshot()["accepted"] == 0
        await server.on_observation({"value": 4}, later)

    server = harness.HarnessPolicyServer(model, max_batch=2, window_ms=1.0, max_pending=2)
    asyncio.run(_serve(server, scenario))
    assert model.peak == 1 and second.received and later.received and not third.received
    assert server.snapshot()["accepted"] == 0 and not server.failed


def test_a_disconnected_queued_request_is_counted_until_discarded(harness):
    model = Model(delay=0.4)
    first, queued, extra, later = contexts(4)

    async def scenario():
        running = asyncio.create_task(server.on_observation({"value": 1}, first))
        await asyncio.sleep(0.1)  # first is on the model
        waiting = asyncio.create_task(server.on_observation({"value": 2}, queued))
        await asyncio.sleep(0.05)  # second is queued behind it
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        assert server.snapshot()["accepted"] == 2
        with pytest.raises(RuntimeError, match="max_pending"):
            await server.on_observation({"value": 3}, extra)
        await running
        await asyncio.sleep(0.1)  # the dispatcher discards the queued request without model work
        assert server.snapshot()["accepted"] == 0
        await server.on_observation({"value": 4}, later)

    server = harness.HarnessPolicyServer(model, max_batch=2, window_ms=1.0, max_pending=2)
    asyncio.run(_serve(server, scenario))
    assert model.peak == 1, "model work never overlaps beyond one batch at a time"
    assert later.received and not extra.received
    assert sum(model.calls) == 2  # first and later; abandoned work consumes no RNG


def test_request_past_the_deadline_fails_and_latches(harness):
    model = Model(delay=0.4)
    (context,) = contexts(1)

    async def scenario():
        with pytest.raises(TimeoutError):
            await server.on_observation({"value": 1}, context)
        await asyncio.sleep(0.5)
        with pytest.raises(RuntimeError, match="quarantined"):
            await server.on_observation({"value": 1}, context)

    server = harness.HarnessPolicyServer(model, max_batch=2, request_timeout_s=0.05)
    asyncio.run(_serve(server, scenario))
    assert server.failed and server.snapshot()["failed"]


def test_openpi_and_native_clients_share_one_dispatcher_with_one_session_each(harness, tmp_path):
    pytest.importorskip("openpi_client")
    from openpi_client import msgpack_numpy
    from vla_eval.connection import Connection
    from websockets.asyncio.client import connect

    openpi_port, native_port = free_ports(2)
    model = Model(delay=0.02)
    service = harness.SharedPolicyService(
        model,
        metadata={"checkpoint_sha256": "a" * 64},
        host="127.0.0.1",
        port=openpi_port,
        harness_port=native_port,
        max_batch=4,
        window_ms=20,
        stats_output=tmp_path / "stats.json",
        keepalive_s=0.2,
    )
    seen = {}

    async def openpi_client(index, idle=0.0):
        async with connect(f"ws://127.0.0.1:{openpi_port}") as client:
            metadata = msgpack_numpy.unpackb(await client.recv())
            assert metadata["service_id"] == service.service_id
            assert metadata["max_batch"] == 4 and metadata["harness_port"] == native_port
            seen[index] = metadata["session_id"]
            for call in range(3):
                if idle:
                    # An idle OpenPI connection, as during an LLM turn, outlives keepalive pings.
                    await asyncio.sleep(idle)
                await client.send(msgpack_numpy.Packer().pack({"value": index}))
                result = msgpack_numpy.unpackb(await client.recv())
                np.testing.assert_array_equal(result["actions"], [index, call + 1])
                assert result["session_id"] == metadata["session_id"]
                assert result["service_id"] == service.service_id

    async def native_client(index):
        client = Connection(f"ws://127.0.0.1:{native_port}", timeout=5, max_retries=1)
        await client.connect()
        try:
            await client.start_episode({"task": {"name": str(index)}})
            for call in range(3):
                result = await client.act({"value": index})
                np.testing.assert_array_equal(result["actions"], [index, call + 1])
            await client.end_episode({"success": True})
        finally:
            await client.close()

    async def health():
        import urllib.request

        def read():
            with urllib.request.urlopen(f"http://127.0.0.1:{openpi_port}/healthz") as reply:
                body = json.loads(reply.read().decode())
                assert body == {"status": "ok", "service_id": service.service_id}
                return reply.status

        return await asyncio.to_thread(read)

    async def run():
        stop = asyncio.Event()
        serving = asyncio.create_task(service.serve(stop))
        try:
            async with asyncio.timeout(15):
                while True:
                    if serving.done():
                        await serving
                    try:
                        ready = await connect(f"ws://127.0.0.1:{openpi_port}")
                        await ready.close()
                        break
                    except OSError:
                        await asyncio.sleep(0.01)
                assert await health() == 200
                await asyncio.gather(
                    openpi_client(0), native_client(1), openpi_client(2), openpi_client(3, idle=0.5)
                )
                # A second connection starts a new session and a new inference sequence.
                await openpi_client(0)
        finally:
            stop.set()
            await asyncio.wait_for(serving, 5)

    asyncio.run(run())
    assert len(set(seen.values())) == 3
    assert sum(model.calls) == 15 and any(size > 1 for size in model.calls)
    stats = __import__("json").loads((tmp_path / "stats.json").read_text())
    assert stats["requests"] == 15 and stats["service_id"] == service.service_id
    for port in (openpi_port, native_port):
        with socket.socket() as client:
            assert client.connect_ex(("127.0.0.1", port)) != 0


def test_latched_failure_reports_unhealthy_and_stops_the_service(harness):
    pytest.importorskip("openpi_client")
    from openpi_client import msgpack_numpy
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed

    openpi_port, native_port = free_ports(2)

    class Failing(Model):
        def predict_batch(self, requests):
            raise RuntimeError("accelerator fault")

    service = harness.SharedPolicyService(
        Failing(),
        metadata={},
        host="127.0.0.1",
        port=openpi_port,
        harness_port=native_port,
        max_batch=2,
    )

    async def run():
        import urllib.error
        import urllib.request

        serving = asyncio.create_task(service.serve(asyncio.Event()))
        async with asyncio.timeout(15):
            while True:
                try:
                    ready = await connect(f"ws://127.0.0.1:{openpi_port}")
                    await ready.close()
                    break
                except OSError:
                    await asyncio.sleep(0.01)
            async with connect(f"ws://127.0.0.1:{openpi_port}") as client:
                await client.recv()
                await client.send(msgpack_numpy.Packer().pack({"value": 1}))
                with pytest.raises(ConnectionClosed):
                    await client.recv()
            try:
                status = await asyncio.to_thread(
                    lambda: urllib.request.urlopen(f"http://127.0.0.1:{openpi_port}/healthz").status
                )
            except urllib.error.HTTPError as error:
                status = error.code
                body = json.loads(error.read().decode())
                assert body == {"status": "failed", "service_id": service.service_id}
            except OSError:
                status = None
            with pytest.raises(RuntimeError, match="restart its service"):
                await serving
        return status

    assert asyncio.run(run()) in {503, None}
    assert service.snapshot()["failed"]


def test_disconnected_running_request_still_has_a_service_deadline(harness):
    model = Model(delay=0.4)
    first, second = contexts(2)
    server = harness.HarnessPolicyServer(model, max_batch=2, request_timeout_s=0.15)

    async def scenario():
        request = asyncio.create_task(server.on_observation({"value": 1}, first))
        await asyncio.sleep(0.05)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await asyncio.sleep(0.15)
        assert server.failed
        assert server.snapshot()["accepted"] == 1
        with pytest.raises(RuntimeError, match="quarantined"):
            await server.on_observation({"value": 2}, second)
        await asyncio.sleep(0.3)
        assert server.snapshot()["accepted"] == 0

    asyncio.run(_serve(server, scenario))
    assert sum(model.calls) == 1 and not second.received


def test_failed_service_refuses_new_websocket_handshakes(harness):
    from http import HTTPStatus
    from types import SimpleNamespace
    from unittest.mock import Mock

    service = harness.SharedPolicyService(
        Model(),
        metadata={},
        host="127.0.0.1",
        port=18830,
        harness_port=18831,
        max_batch=2,
    )
    service.server = SimpleNamespace(snapshot=lambda: {"failed": True})
    connection = Mock()
    service._health(connection, SimpleNamespace(path="/"))
    assert connection.respond.call_args.args[0] == HTTPStatus.SERVICE_UNAVAILABLE
