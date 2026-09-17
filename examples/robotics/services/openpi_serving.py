"""OpenPI-compatible WebSockets with connection RNG and bounded dynamic batches.

Only the executor thread touches the batching adapter. Closing a connection
discards its queued work and results; closing the server drains an already
running model call before joining that thread. GPU calls cannot be interrupted
safely inside a Python thread.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import signal
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any


@dataclass
class Session:
    number: int
    key: Any = None
    calls: int = 0


@dataclass(eq=False)
class Request:
    number: int
    session: Session
    observation: dict
    future: asyncio.Future
    cancelled: threading.Event
    queued: float


class Server:
    """Keep one model resident while independent connections share batches."""

    def __init__(
        self,
        *,
        policy: Any,
        host: str = "127.0.0.1",
        port: int = 8000,
        metadata: dict | None = None,
        max_batch_size: int = 2,
        max_wait_ms: float = 5.0,
        queue_size: int = 64,
    ) -> None:
        if type(max_batch_size) is not int or max_batch_size < 2:
            raise ValueError("max_batch_size must be an integer >= 2")
        if type(queue_size) is not int or queue_size < max_batch_size:
            raise ValueError("queue_size must be an integer >= max_batch_size")
        if (
            isinstance(max_wait_ms, bool)
            or not isinstance(max_wait_ms, (int, float))
            or not math.isfinite(max_wait_ms)
            or max_wait_ms < 0
        ):
            raise ValueError("max_wait_ms must be finite and nonnegative")
        self.policy = policy
        self.host, self.port = host, port
        self.max_batch_size = max_batch_size
        self.max_wait_ms = float(max_wait_ms)
        self.queue_size = queue_size
        self.metadata = copy.deepcopy(metadata or {})
        provenance = self.metadata.setdefault("alphaapollo", {})
        if not isinstance(provenance, dict) or "serving" in provenance:
            raise ValueError("metadata must leave alphaapollo.serving to this server")
        provenance["serving"] = {
            "version": 1,
            "mode": "batch",
            "sessions": "connection",
            "rng": "isolated",
            "max_batch_size": max_batch_size,
            "max_wait_ms": float(max_wait_ms),
        }
        self.ready = asyncio.Event()
        self._available = asyncio.Event()
        self._pending: deque[Request] = deque()
        self._sessions = 0
        self._active = 0
        self._inferences = 0
        self._requests = 0
        self._batches = 0
        self._counts: Counter = Counter()
        self._sizes: Counter = Counter()
        self._records: deque[dict] = deque(maxlen=256)
        self._executor = None
        self._dispatcher = None
        self._server = None
        self._closing = False

    def stats(self) -> dict:
        return {
            "version": 1,
            "requests": self._requests,
            "inference_requests": self._inferences,
            "active_connections": self._active,
            "batches": self._batches,
            "batch_sizes": dict(self._sizes),
            "counts": dict(self._counts),
            "queued": len(self._pending),
            "closing": self._closing,
            "recent": list(self._records),
            "recent_limit": self._records.maxlen,
        }

    def _execute(self, requests: list[Request]) -> tuple[list, int, float]:
        """Prepare failures are local; one model call serves all valid rows."""
        prepared, selected, results = [], [], [None] * len(requests)
        for index, request in enumerate(requests):
            if request.cancelled.is_set():
                continue
            try:
                item = self.policy.prepare(request.observation, request.session.key)
                prepared.append(item)
                selected.append(index)
            except Exception as exc:
                results[index] = (None, None, exc)
        started = time.monotonic()
        if prepared:
            try:
                outputs = self.policy.infer(prepared)
                if not isinstance(outputs, list) or len(outputs) != len(prepared):
                    raise ValueError("batch output count differs from request count")
                for index, item, output in zip(selected, prepared, outputs, strict=True):
                    if not isinstance(output, dict) or "actions" not in output:
                        raise ValueError("batch result must contain actions")
                    results[index] = (output, item.key, None)
            except Exception as exc:
                for index, item in zip(selected, prepared, strict=True):
                    results[index] = (None, item.key, exc)
        return results, len(prepared), time.monotonic() - started

    async def _dispatch(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._closing:
            await self._available.wait()
            while self._pending and not self._closing:
                deadline = self._pending[0].queued + self.max_wait_ms / 1000
                while len(self._pending) < self.max_batch_size and not self._closing:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    self._available.clear()
                    try:
                        await asyncio.wait_for(self._available.wait(), remaining)
                    except asyncio.TimeoutError:
                        break
                requests = [
                    self._pending.popleft()
                    for _ in range(min(self.max_batch_size, len(self._pending)))
                ]
                if not requests:
                    continue
                started = time.time()
                results, size, seconds = await loop.run_in_executor(
                    self._executor, self._execute, requests
                )
                finished = time.time()
                self._inferences += size
                if size:
                    self._batches += 1
                    self._sizes[str(size)] += 1
                batch = self._batches if size else None
                for request, result in zip(requests, results, strict=True):
                    if request.cancelled.is_set() or request.future.done():
                        continue
                    if result is None:
                        request.future.cancel()
                        continue
                    output, key, error = result
                    request.session.key = key
                    if error is not None:
                        self._counts["failed"] += 1
                        request.future.set_exception(error)
                        continue
                    # Serialization and hashing failures also fail only this row.
                    try:
                        import numpy as np

                        actions = np.asarray(output["actions"])
                        record = {
                            "request": request.number,
                            "session": request.session.number,
                            "sequence": request.session.calls,
                            "batch": batch,
                            "batch_size": size,
                            "started": started,
                            "finished": finished,
                            "action_shape": list(actions.shape),
                            "action_dtype": str(actions.dtype),
                            "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                        }
                        output = dict(output)
                        output["server_timing"] = {
                            "infer_ms": seconds * 1000,
                            "batch_size": size,
                            "batch_id": batch,
                            "request_id": request.number,
                        }
                        self._records.append(record)
                        self._counts["succeeded"] += 1
                        request.future.set_result(output)
                    except Exception as exc:
                        self._counts["failed"] += 1
                        request.future.set_exception(exc)
            self._available.clear()

    async def _handle(self, websocket) -> None:
        from openpi_client import msgpack_numpy
        from websockets.exceptions import ConnectionClosed

        self._sessions += 1
        self._active += 1
        session = Session(self._sessions)
        closed = asyncio.create_task(websocket.wait_closed())
        request = None
        try:
            await websocket.send(msgpack_numpy.packb(self.metadata))
            while not self._closing:
                observation = msgpack_numpy.unpackb(await websocket.recv())
                if not isinstance(observation, dict):
                    raise ValueError("OpenPI observation must be a mapping")
                if len(self._pending) >= self.queue_size:
                    self._counts["rejected"] += 1
                    raise RuntimeError("OpenPI request queue is full")
                self._requests += 1
                session.calls += 1
                loop = asyncio.get_running_loop()
                request = Request(
                    self._requests,
                    session,
                    observation,
                    loop.create_future(),
                    threading.Event(),
                    loop.time(),
                )
                self._pending.append(request)
                self._available.set()
                done, _ = await asyncio.wait(
                    (request.future, closed), return_when=asyncio.FIRST_COMPLETED
                )
                if closed in done:
                    return
                output = request.future.result()
                await websocket.send(msgpack_numpy.packb(output))
                request = None
        except ConnectionClosed:
            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._counts["connection_errors"] += 1
            try:
                await websocket.send(f"{type(exc).__name__}: {exc}")
                await websocket.close(code=1011, reason="OpenPI request failed")
            except ConnectionClosed:
                pass
        finally:
            self._active -= 1
            if request is not None:
                request.cancelled.set()
                if not request.future.done():
                    self._counts["cancelled"] += 1
                    request.future.cancel()
                elif not request.future.cancelled():
                    # Retrieve exceptions even when close and completion race.
                    request.future.exception()
                if request in self._pending:
                    self._pending.remove(request)
                    self._available.set()
            closed.cancel()
            await asyncio.gather(closed, return_exceptions=True)

    def _http(self, connection, request):
        if request.path == "/healthz":
            return connection.respond(503 if self._closing else 200, "OK\n")
        if request.path == "/stats":
            response = connection.respond(200, json.dumps(self.stats()) + "\n")
            response.headers["Content-Type"] = "application/json"
            return response
        return None

    async def run(self) -> None:
        from websockets.asyncio.server import serve

        if self._executor is not None or self._closing:
            raise RuntimeError("a Server instance can only run once")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openpi-batch")
        self._dispatcher = asyncio.create_task(self._dispatch())
        try:
            async with serve(
                self._handle,
                self.host,
                self.port,
                compression=None,
                max_size=32 * 1024 * 1024,
                max_queue=1,
                process_request=self._http,
            ) as server:
                self._server = server
                self.ready.set()
                await server.serve_forever()
        finally:
            self._closing = True
            for request in self._pending:
                request.cancelled.set()
                request.future.cancel()
            self._pending.clear()
            self._available.set()
            try:
                await self._dispatcher
            finally:
                self._executor.shutdown(wait=True, cancel_futures=True)

    def serve_forever(self) -> None:
        async def serve():
            loop = asyncio.get_running_loop()
            task = asyncio.current_task()
            previous = signal.getsignal(signal.SIGTERM)

            def stop():
                # Repeated termination cannot interrupt thread cleanup.
                loop.remove_signal_handler(signal.SIGTERM)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                task.cancel()

            loop.add_signal_handler(signal.SIGTERM, stop)
            try:
                await self.run()
            finally:
                loop.remove_signal_handler(signal.SIGTERM)
                signal.signal(signal.SIGTERM, previous)

        try:
            asyncio.run(serve())
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
