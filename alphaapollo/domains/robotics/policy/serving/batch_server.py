"""Batched websocket policy server.

With a harness port, serving delegates to :class:`SharedPolicyService`; without one,
sessions share this server's batching queue.
"""

import asyncio
import json
import logging
import signal
import time
from http import HTTPStatus
from pathlib import Path

from .batching import validate_batch_options
from .predict import prediction_callable


class BatchPolicyServer:
    def __init__(
        self,
        policy,
        *,
        metadata,
        host,
        port,
        max_batch,
        window_ms,
        max_pending=128,
        request_timeout_s=300.0,
        stats_output=None,
        harness_port=None,
    ):
        validate_batch_options(max_batch, window_ms, max_pending, request_timeout_s)
        self._predict = prediction_callable(policy, max_batch)
        self.policy, self.metadata = policy, metadata
        self.host, self.port = host, port
        self.max_batch, self.window_ms, self.max_pending = max_batch, window_ms, max_pending
        self.timeout = request_timeout_s
        self.stats_output = Path(stats_output) if stats_output else None
        self.batcher = None
        self.harness_port = harness_port
        self._native = None
        self.harness_service_id = None
        if harness_port is not None:
            from .harness import SharedPolicyService

            self._native = SharedPolicyService(
                policy,
                metadata=metadata,
                host=host,
                port=port,
                harness_port=harness_port,
                max_batch=max_batch,
                window_ms=window_ms,
                max_pending=max_pending,
                request_timeout_s=request_timeout_s,
                stats_output=stats_output,
            )
            self.metadata = self._native.metadata
            self.harness_service_id = self._native.service_id

    async def handler(self, websocket):
        from openpi_client import msgpack_numpy
        from websockets.exceptions import ConnectionClosed

        session = self.policy.new_session()
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack({**self.metadata, "session_id": session.id}))
        disconnected = asyncio.create_task(websocket.wait_closed())
        try:
            async for message in websocket:
                future = self.batcher.submit((session, msgpack_numpy.unpackb(message)))
                response = asyncio.wrap_future(future)
                try:
                    done, _ = await asyncio.wait(
                        [response, disconnected],
                        timeout=self.timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if disconnected in done:
                        return
                    if response not in done:
                        raise TimeoutError("Batch policy request timed out")
                    await websocket.send(packer.pack(response.result()))
                finally:
                    # Cancel queued work. An already running accelerator call may
                    # finish, but can never send its result to a later connection.
                    if response.done() and not response.cancelled():
                        response.exception()
                    else:
                        response.cancel()
        except ConnectionClosed:
            pass
        except Exception:
            logging.exception("Policy session failed")
            await websocket.close(code=1011, reason="Batch policy request failed")
        finally:
            disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)

    async def serve(self, stop: asyncio.Event | None = None):
        if self._native is not None:
            return await self._native.serve(stop)
        from websockets.asyncio.server import serve

        from .batching import MicroBatcher

        owns_signals = stop is None
        stop = stop or asyncio.Event()
        loop = asyncio.get_running_loop()
        installed = []
        for signum in (signal.SIGTERM, signal.SIGINT) if owns_signals else ():
            try:
                loop.add_signal_handler(signum, stop.set)
                installed.append(signum)
            except (NotImplementedError, ValueError):
                pass
        started = time.monotonic()
        self.batcher = MicroBatcher(
            self._predict,
            max_batch=self.max_batch,
            window_ms=self.window_ms,
            max_pending=self.max_pending,
        )
        try:
            async with serve(
                self.handler,
                self.host,
                self.port,
                compression=None,
                max_size=64 * 1024 * 1024,
                max_queue=1,
                close_timeout=1,
                process_request=self._health,
            ):
                while not stop.is_set():
                    self._write_stats(started)
                    if self.batcher.snapshot()["failed"]:
                        raise RuntimeError("Batch model failed; see policy service log")
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=1)
                    except asyncio.TimeoutError:
                        pass
        finally:
            for signum in installed:
                loop.remove_signal_handler(signum)
            try:
                self.batcher.close()
            finally:
                self._write_stats(started)

    @staticmethod
    def _health(connection, request):
        if request.path == "/healthz":
            return connection.respond(HTTPStatus.OK, "OK\n")
        return None

    def _write_stats(self, started):
        if self.stats_output is not None:
            temporary = self.stats_output.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        **self.batcher.snapshot(),
                        "serving_seconds": time.monotonic() - started,
                        "load_seconds": self.metadata.get("load_seconds"),
                        "warmup_inferences": self.metadata.get("warmup_inferences", 0),
                    },
                    indent=2,
                )
                + "\n"
            )
            temporary.replace(self.stats_output)

    def serve_forever(self):
        asyncio.run(self.serve())
