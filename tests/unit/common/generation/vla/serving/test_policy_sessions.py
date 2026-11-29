"""Real upstream protocol/dispatcher with a CPU model; no simulator or GPU claim."""

import asyncio
import threading
import time

import anyio
import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.predict import PredictPolicy


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("disconnect", [True, False])
def test_blocked_model_retains_its_slot_after_waiter_exits(batch, disconnect):
    pytest.importorskip("vla_eval")
    from vla_eval.model_servers.base import SessionContext

    from alphaapollo.domains.robotics.policy.serving.harness import HarnessPolicyServer

    started, release = threading.Event(), threading.Event()

    class Model(PredictPolicy):
        def predict_batch(self, requests):
            started.set()
            assert release.wait(5)
            return [{"actions": [0]} for _ in requests]

    async def run():
        server = HarnessPolicyServer(
            Model(), max_batch=batch, max_pending=2, request_timeout_s=0.15
        )
        async with anyio.create_task_group() as group:
            await server.on_serve_start(group)
            contexts = [SessionContext(str(i), "") for i in range(2)]
            try:
                requests = [
                    asyncio.create_task(server.on_observation({}, context)) for context in contexts
                ]
                assert await asyncio.to_thread(started.wait, 2)
                if disconnect:
                    for task in requests:
                        task.cancel()
                outcomes = await asyncio.wait_for(
                    asyncio.gather(*requests, return_exceptions=True), 1
                )
                assert all(
                    isinstance(e, asyncio.CancelledError if disconnect else TimeoutError)
                    for e in outcomes
                )
                with pytest.raises(
                    RuntimeError, match="max_pending" if disconnect else "quarantined"
                ):
                    await server.on_observation({}, contexts[0])
                if disconnect:
                    with anyio.fail_after(2):
                        while not server.snapshot()["failed"]:
                            await anyio.sleep(0.01)
                    with pytest.raises(RuntimeError, match="quarantined"):
                        await server.on_observation({}, contexts[0])
            finally:
                release.set()
                group.cancel_scope.cancel()

    asyncio.run(run())


@pytest.mark.parametrize("fixed", [False, True])
def test_ordered_task_rng_matches_sequential_openpi_draws(openpi_policy, fixed):
    pytest.importorskip("vla_eval")
    from vla_eval.connection import Connection
    from vla_eval.model_servers.serve import serve_async

    from alphaapollo.domains.robotics.policy.serving.harness import HarnessPolicyServer
    from alphaapollo.domains.robotics.policy.serving.openpi_batch import OpenPIBatchPolicy

    # Reference OpenPI advances its key once per inference, across env resets.
    key = openpi_policy._rng
    expected = []
    for _ in range(4):
        key, draw = openpi_policy.jax.random.split(key)
        expected.append(np.asarray(openpi_policy.jax.random.normal(draw, (1, 3, 2)))[0])

    async def run():
        model = OpenPIBatchPolicy(openpi_policy, max_batch=8, fixed_batch=fixed)
        server = HarnessPolicyServer(model, max_batch=8, service_id="test")
        async with anyio.create_task_group() as group:
            port = await group.start(serve_async, server, "127.0.0.1", 0)

            async def stream():
                session_ids = set()
                async with Connection(f"ws://127.0.0.1:{port}", timeout=10) as client:
                    for episode in range(2):
                        await client.start_episode(
                            {
                                "task": {
                                    "alphaapollo_policy_task": "microwave",
                                    "rollout_index": episode,
                                }
                            }
                        )
                        for step in range(2):
                            response = await client.act({"state": [0, 0]})
                            np.testing.assert_array_equal(
                                response["actions"], expected[2 * episode + step]
                            )
                            session_ids.add(response["alphaapollo_policy_session_id"])
                            assert response["alphaapollo_policy_scope"] == "task"
                            timing = response["batch_timing"]
                            assert timing["bucket_size"] == (
                                8 if fixed else 1 << (timing["batch_size"] - 1).bit_length()
                            )
                        await client.end_episode({"success": True})
                assert len(session_ids) == 1
                return session_ids.pop()

            # Independent connections may evaluate the same task concurrently.
            left, right = await asyncio.gather(stream(), stream())
            assert left != right
            async with Connection(f"ws://127.0.0.1:{port}", timeout=10) as client:
                await client.start_episode(
                    {"task": {"alphaapollo_policy_task": "microwave", "rollout_index": 1}}
                )
                with pytest.raises(RuntimeError, match="missing or out-of-order"):
                    await client.act({"state": [0, 0]})
            group.cancel_scope.cancel()

    asyncio.run(run())


def test_native_harness_clients_share_actual_batches_and_isolated_sessions():
    pytest.importorskip("vla_eval")
    from vla_eval.connection import Connection
    from vla_eval.model_servers.serve import serve_async

    from alphaapollo.domains.robotics.policy.serving.harness import HarnessPolicyServer

    class Model(PredictPolicy):
        def predict_batch(self, requests):
            time.sleep(0.01)
            responses = []
            for session, observation in requests:
                session.state["calls"] = session.state.get("calls", 0) + 1
                responses.append(
                    {"actions": np.array([observation["value"], session.state["calls"]])}
                )
            return responses

    async def run():
        server = HarnessPolicyServer(Model(), max_batch=4, window_ms=15)
        async with anyio.create_task_group() as group:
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
        stats = server.snapshot()
        assert stats["requests"] == 16
        assert any(size > 1 for size in stats["batch_histogram"])
        assert not stats["failed"]

    asyncio.run(run())


def test_native_batch_interface_rejects_a_single_only_model():
    pytest.importorskip("vla_eval")
    from alphaapollo.domains.robotics.policy.serving.harness import HarnessPolicyServer

    class Single(PredictPolicy):
        def predict(self, observation, session):
            return {"actions": [0.0]}

    with pytest.raises(ValueError, match="predict_batch"):
        HarnessPolicyServer(Single(), max_batch=2)


def test_openpi_and_native_clients_share_one_dispatcher_and_close(tmp_path):
    pytest.importorskip("vla_eval")
    pytest.importorskip("openpi_client")
    import json
    import socket

    from openpi_client import msgpack_numpy
    from vla_eval.connection import Connection
    from websockets.asyncio.client import connect

    from alphaapollo.domains.robotics.planning.manifests import validate_location_free_identity
    from alphaapollo.domains.robotics.policy.serving.harness import SharedPolicyService

    class Model(PredictPolicy):
        batches = []

        def predict_batch(self, requests):
            time.sleep(0.02)
            self.batches.append([obs["protocol"] for _, obs in requests])
            return [{"actions": np.array([obs["value"]])} for _, obs in requests]

    # Keep both reservations open until we have two different ports.
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        openpi_port, native_port = first.getsockname()[1], second.getsockname()[1]
    model = Model()
    stats_path = tmp_path / "stats.json"
    server = SharedPolicyService(
        model,
        metadata={},
        host="127.0.0.1",
        port=openpi_port,
        harness_port=native_port,
        max_batch=4,
        window_ms=20,
        stats_output=stats_path,
    )

    async def run():
        stop = asyncio.Event()
        service = asyncio.create_task(server.serve(stop))
        try:
            async with asyncio.timeout(10):
                while True:
                    if service.done():
                        await service
                    try:
                        ready = await connect(f"ws://127.0.0.1:{openpi_port}")
                        await ready.close()
                        break
                    except OSError:
                        await asyncio.sleep(0.01)

                async def openpi_client(index):
                    async with connect(f"ws://127.0.0.1:{openpi_port}") as client:
                        metadata = msgpack_numpy.unpackb(await client.recv())
                        validate_location_free_identity(metadata["alphaapollo"], path="$.observed")
                        assert (
                            metadata["alphaapollo"]["harness_service_id"]
                            == server.harness_service_id
                        )
                        for _ in range(4):
                            await client.send(
                                msgpack_numpy.Packer().pack({"value": index, "protocol": "openpi"})
                            )
                            result = msgpack_numpy.unpackb(await client.recv())
                            np.testing.assert_array_equal(result["actions"], [index])
                            assert (
                                result["alphaapollo_harness_service_id"]
                                == server.harness_service_id
                            )

                async def native_client(index):
                    client = Connection(f"ws://127.0.0.1:{native_port}", timeout=5, max_retries=1)
                    await client.connect()
                    try:
                        await client.start_episode({"task": {"name": str(index)}})
                        for _ in range(4):
                            result = await client.act({"value": index, "protocol": "native"})
                            np.testing.assert_array_equal(result["actions"], [index])
                            assert (
                                result["alphaapollo_harness_service_id"]
                                == server.harness_service_id
                            )
                        await client.end_episode({"success": True})
                    finally:
                        await client.close()

                await asyncio.gather(
                    openpi_client(0), native_client(1), openpi_client(2), native_client(3)
                )
        finally:
            stop.set()
            await asyncio.wait_for(service, 5)

    asyncio.run(run())
    assert any(set(batch) == {"openpi", "native"} for batch in model.batches)
    stats = json.loads(stats_path.read_text())
    assert stats["requests"] == 16
    assert stats["implementation"] == "vla_eval.PredictModelServer"
    # Both sockets must be closed once the owner exits.
    for port in (openpi_port, native_port):
        with socket.socket() as client:
            assert client.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.parametrize("batch", [1, 2])
def test_cancelled_dispatch_keeps_capacity_and_skips_abandoned_inputs(batch):
    pytest.importorskip("vla_eval")
    from vla_eval.model_servers.base import SessionContext

    from alphaapollo.domains.robotics.policy.serving.harness import HarnessPolicyServer

    release = threading.Event()
    seen, replies = [], []

    class Model(PredictPolicy):
        def predict_batch(self, requests):
            for _, value in requests:
                seen.append(value["i"])
            if not release.wait(5):
                raise RuntimeError("test model was never released")
            return [{"actions": [1]} for _ in requests]

    async def run():
        async def send(reply):
            replies.append(reply)

        server = HarnessPolicyServer(
            Model(), max_batch=batch, max_pending=batch, request_timeout_s=4
        )

        def start(i):
            ctx = SessionContext(str(i), str(i))
            ctx._send_action_fn = send
            return asyncio.create_task(server.on_observation({"i": i}, ctx))

        async with anyio.create_task_group() as group:
            await server.on_serve_start(group)
            try:
                first = start(0)
                with anyio.fail_after(3):
                    while not seen:
                        await anyio.sleep(0.005)
                abandoned = first if batch == 1 else start(1)
                await anyio.sleep(0.02)
                abandoned.cancel()
                await asyncio.gather(abandoned, return_exceptions=True)
                with pytest.raises(RuntimeError, match="max_pending"):
                    await start(2)
                release.set()
                if batch == 2:
                    await first
                with anyio.fail_after(3):
                    while server.snapshot()["accepted"]:
                        await anyio.sleep(0.005)
                await start(3)
                assert seen == [0, 3]
                assert len(replies) == batch
            finally:
                release.set()
                group.cancel_scope.cancel()

    asyncio.run(run())
