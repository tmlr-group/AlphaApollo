"""Real WebSocket/native OpenPI clients against a constructed CPU batch model."""

import asyncio
import json
import socket
import time
import urllib.request
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.batch_server import BatchPolicyServer
from alphaapollo.domains.robotics.policy.serving.predict import PredictPolicy


def test_idle_server_survives_poll_timeout_and_writes_final_stats(tmp_path):
    pytest.importorskip("websockets.asyncio.server")

    class UnusedPolicy(PredictPolicy):
        def predict(self, observation, session):
            pytest.fail("An idle service must not call the model")

    async def run():
        stats_path = tmp_path / "stats.json"
        server = BatchPolicyServer(
            UnusedPolicy(),
            metadata={},
            host="127.0.0.1",
            port=0,
            max_batch=1,
            window_ms=0,
            stats_output=stats_path,
        )
        stop = asyncio.Event()
        task = asyncio.create_task(server.serve(stop))

        async def wait_until_listening():
            while not stats_path.exists():
                if task.done():
                    await task
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait_until_listening(), timeout=5)
            # Python 3.10 raises asyncio.TimeoutError, not built-in TimeoutError.
            await asyncio.sleep(1.2)
            assert not task.done(), "The idle polling timeout stopped the service"
            assert json.loads(stats_path.read_text())["serving_seconds"] >= 1
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=3)
        stats = json.loads(stats_path.read_text())
        assert stats["requests"] == 0
        assert stats["batch_histogram"] == {}
        assert stats["failed"] is False

    asyncio.run(run())


def test_single_only_extension_serves_native_client_without_batch_override():
    pytest.importorskip("openpi_client")
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    class Single(PredictPolicy):
        def predict(self, observation, session):
            session.state["calls"] = session.state.get("calls", 0) + 1
            return {"actions": observation["state"], "calls": session.state["calls"]}

    async def run():
        from websockets.asyncio.server import serve

        from alphaapollo.domains.robotics.policy.serving.batching import MicroBatcher

        server = BatchPolicyServer(
            Single(), metadata={}, host="127.0.0.1", port=0, max_batch=1, window_ms=0
        )
        server.batcher = MicroBatcher(server._predict, max_batch=1, window_ms=0, max_pending=8)
        try:
            async with serve(server.handler, "127.0.0.1", 0) as listener:
                port = listener.sockets[0].getsockname()[1]

                def client_calls():
                    client = WebsocketClientPolicy(host="127.0.0.1", port=port)
                    try:
                        return [client.infer({"state": [i]}) for i in range(2)]
                    finally:
                        client._ws.close()

                results = await asyncio.gather(
                    asyncio.to_thread(client_calls), asyncio.to_thread(client_calls)
                )
                assert results == [[{"actions": [0], "calls": 1}, {"actions": [1], "calls": 2}]] * 2
                assert server.batcher.snapshot()["batch_histogram"] == {1: 4}
        finally:
            server.batcher.close()

    asyncio.run(run())


def test_native_clients_batch_and_keep_connection_state_isolated(tmp_path):
    pytest.importorskip("openpi_client")
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import connect_robodojo_policy

    sizes = []

    class Model:
        def new_session(self):
            return SimpleNamespace(id=uuid.uuid4().hex, index=0)

        def predict_batch(self, requests):
            sizes.append(len(requests))
            responses = []
            for session, obs in requests:
                responses.append({"actions": np.asarray(obs["state"]), "index": session.index})
                session.index += 1
            return responses

    def call(port, value):
        client = connect_robodojo_policy(host="127.0.0.1", port=port, startup_timeout_s=5)
        try:
            sid = client.get_server_metadata()["session_id"]
            for index in range(2):
                result = client.infer({"state": np.asarray([value, index])})
                assert result["index"] == index
                np.testing.assert_array_equal(result["actions"], [value, index])
            return sid
        finally:
            client._ws.close()

    async def run():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = BatchPolicyServer(
            Model(),
            metadata={"constructed": True},
            host="127.0.0.1",
            port=port,
            max_batch=4,
            window_ms=50,
            stats_output=tmp_path / "stats.json",
        )
        stop = asyncio.Event()
        task = asyncio.create_task(server.serve(stop))
        try:
            sessions = await asyncio.gather(*[asyncio.to_thread(call, port, i) for i in range(8)])
            assert len(set(sessions)) == 8

            def health():
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
                    return response.status, response.read()

            assert await asyncio.to_thread(health) == (200, b"OK\n")
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=3)
        assert server.batcher.snapshot()["requests"] == 16

    asyncio.run(run())
    assert max(sizes) > 1 and max(sizes) <= 4
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["requests"] == 16
    assert stats["batch_histogram"] == {str(size): sizes.count(size) for size in set(sizes)}
    assert stats["failed"] is False


@pytest.mark.parametrize("disconnect", [False, True])
def test_request_timeout_or_disconnect_releases_handler(disconnect):
    pytest.importorskip("openpi_client")
    from openpi_client import msgpack_numpy
    from websockets.asyncio.client import connect

    class SlowModel:
        def new_session(self):
            return SimpleNamespace(id=uuid.uuid4().hex)

        def predict_batch(self, requests):
            time.sleep(0.2)
            return [{"actions": [1]} for _ in requests]

    async def run():
        from websockets.asyncio.server import serve

        from alphaapollo.domains.robotics.policy.serving.batching import MicroBatcher

        server = BatchPolicyServer(
            SlowModel(),
            metadata={},
            host="127.0.0.1",
            port=0,
            max_batch=2,
            window_ms=1,
            request_timeout_s=0.02,
        )
        server.batcher = MicroBatcher(
            server.policy.predict_batch,
            max_batch=2,
            window_ms=1,
            max_pending=4,
        )
        try:
            async with serve(server.handler, "127.0.0.1", 0) as listener:
                port = listener.sockets[0].getsockname()[1]
                async with connect(f"ws://127.0.0.1:{port}") as client:
                    await client.recv()
                    await client.send(msgpack_numpy.Packer().pack({"state": [1]}))
                    if disconnect:
                        await client.close()
                    await asyncio.wait_for(client.wait_closed(), 1)
                    if not disconnect:
                        assert client.close_code == 1011
        finally:
            server.batcher.close()

    asyncio.run(run())
