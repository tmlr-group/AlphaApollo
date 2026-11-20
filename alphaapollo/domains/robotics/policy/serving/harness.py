"""Shared VLA policy service on the pinned harness dispatcher.

The model owns tensors and session RNG. The harness ``PredictModelServer`` owns
request collection, batch dispatch and the native harness protocol. The OpenPI
websocket endpoint shares that dispatcher, so Apollo's existing clients need no
change. No second batching queue is used.
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, Literal
from weakref import WeakKeyDictionary

from alphaapollo.domains.robotics.runtime.backends.harness import resolve

from .predict import prediction_callable, validate_batch_options, validate_service_options

PredictModelServer = resolve("vla_eval.model_servers.predict", "PredictModelServer")
_PendingRequest = resolve("vla_eval.model_servers.predict", "_PendingRequest")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SessionBinding:
    model_session: Any
    scope: Literal["task", "context"]


@dataclass(frozen=True)
class _TaskStream:
    task_uid: str
    last_rollout: int
    binding: _SessionBinding


class _Ticket:
    """One unit of service capacity, held until its computation is settled."""

    __slots__ = ("_owner", "_released", "enqueued")

    def __init__(self, owner):
        self._owner = owner
        self._released = False
        self.enqueued = False

    def release(self):
        with self._owner._capacity:
            if not self._released:
                self._released = True
                self._owner._accepted -= 1


class _Admitted:
    """An observation that entered the service, carrying its capacity ticket."""

    __slots__ = ("observation", "ticket")

    def __init__(self, observation, ticket):
        self.observation = observation
        self.ticket = ticket


def _client_socket(context):
    """Recover the websocket connection that owns ``context``.

    Both pinned transports close over their connection inside the
    ``send_action`` hook they install on the context. The native harness
    handler keeps awaiting ``on_observation`` after that socket dies instead
    of cancelling it, so the service reads the connection back and watches it
    itself; contexts with no discoverable transport get no watch.
    """
    send = getattr(context, "_send_action_fn", None)
    for cell in getattr(send, "__closure__", None) or ():
        try:
            candidate = cell.cell_contents
        except ValueError:  # an empty cell is not a transport
            continue
        if callable(getattr(candidate, "wait_closed", None)) and callable(
            getattr(candidate, "send", None)
        ):
            return candidate
    return None


class HarnessPolicyServer(PredictModelServer):
    """Bind isolated context or explicitly ordered task sessions; latch failure."""

    def __init__(
        self,
        policy,
        *,
        max_batch=1,
        window_ms=10.0,
        max_pending=128,
        request_timeout_s=300.0,
        service_id=None,
    ):
        validate_batch_options(max_batch, window_ms, max_pending, request_timeout_s)
        self._predict = prediction_callable(policy, max_batch)
        super().__init__(chunk_size=None, max_batch_size=max_batch, max_wait_time=window_ms / 1000)
        self.policy = policy
        # Contexts own independent sessions unless the benchmark explicitly
        # binds ordered episodes on one connection to the same task RNG stream.
        self._sessions = WeakKeyDictionary()
        self._task_streams = WeakKeyDictionary()
        self._batches = Counter()
        self._model_seconds = 0.0
        self._failed = False
        # Accepted work = queued in the dispatcher + running on the model. A
        # disconnected client frees its slot only when its request settles: a
        # queued request is discarded without model work at its next dispatch,
        # while a running model call holds its ticket until it finishes.
        self._capacity = threading.Lock()
        self._accepted = 0
        self._max_pending = max_pending
        self._timeout = request_timeout_s
        self.service_id = service_id

    @property
    def failed(self):
        return self._failed

    async def on_episode_start(self, config, context):
        await super().on_episode_start(config, context)
        # At the pinned revision only this callback is stable for the life of
        # the socket. Contexts are per episode and recording can override IDs.
        connection = context._send_action_fn
        task = config.get("task", {})
        if not isinstance(task, dict) or "alphaapollo_policy_task" not in task:
            if connection is not None:
                self._task_streams.pop(connection, None)
            return
        # The pinned transport may deliver an observation after rejecting
        # EPISODE_START. Do not fall back to a fresh episode session in that case.
        self._sessions[context] = None
        task_uid, rollout = task["alphaapollo_policy_task"], task.get("rollout_index")
        if not isinstance(task_uid, str) or not task_uid or type(rollout) is not int or rollout < 0:
            raise ValueError("Task policy sessions require a task ID and nonnegative rollout index")
        previous = self._task_streams.get(connection)
        if rollout == 0:
            binding = _SessionBinding(self.policy.new_session(), "task")
        elif previous and previous.task_uid == task_uid and previous.last_rollout + 1 == rollout:
            binding = previous.binding
        else:
            raise ValueError("Cannot continue a missing or out-of-order task policy stream")
        self._task_streams[connection] = _TaskStream(task_uid, rollout, binding)
        self._sessions[context] = binding

    async def on_observation(self, observation, context):
        import anyio

        if self._failed:
            raise RuntimeError("Shared policy is quarantined after a failed inference")
        if context in self._sessions and self._sessions[context] is None:
            raise ValueError("Task policy session did not start")
        with self._capacity:
            if self._accepted >= self._max_pending:
                raise RuntimeError("Policy service has reached max_pending")
            self._accepted += 1
        ticket = _Ticket(self)
        admitted = _Admitted(observation, ticket)
        client = _client_socket(context)

        deadline = time.monotonic() + self._timeout

        async def watch_deadline():
            # This owner survives a disconnected waiter. Capacity is held until
            # the real model settles; an expired computation quarantines service.
            while not ticket._released:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._failed = True
                    return
                await anyio.sleep(min(0.01, remaining))

        waiter = anyio.CancelScope()  # cancelled here when the owning socket dies
        watcher = anyio.CancelScope()  # stops the socket watch once this request settles

        async def watch_client():
            # The pinned native handler never cancels ``on_observation`` when the
            # client disconnects, so the service must notice the dead socket and
            # cancel the waiter itself. The ``finally`` below then discards the
            # request; a model call already in flight keeps running untouched.
            try:
                with watcher:
                    await client.wait_closed()
                    waiter.cancel()
            except Exception:
                logger.debug("Client socket watch ended without reporting a disconnect")

        try:
            self._task_group().start_soon(watch_deadline)
            if client is not None:
                self._task_group().start_soon(watch_client)
            with waiter:
                with anyio.fail_after(self._timeout):
                    if self.max_batch_size == 1:
                        await self._observe_single(admitted, context)
                    else:
                        await super().on_observation(admitted, context)
        except TimeoutError:
            self._failed = True
            raise
        finally:
            watcher.cancel()
            # Queued abandoned requests must not execute or advance a session RNG.
            # A running model already holds its own observation snapshot.
            admitted.observation = None
            if not ticket.enqueued:
                # Never reached the dispatcher, so no model call will settle it.
                ticket.release()

    async def _observe_single(self, admitted, context):
        """Keep the model lock and ticket owned after a singleton waiter disconnects."""
        import anyio

        done = anyio.Event()
        result = error = None

        async def dispatch():
            nonlocal result, error
            try:
                async with self._predict_lock:
                    result = await anyio.to_thread.run_sync(
                        self.predict, admitted, context, limiter=self._thread_limiter
                    )
            except Exception as exc:
                error = exc
            finally:
                admitted.ticket.release()
                done.set()

        self._task_group().start_soon(dispatch)
        admitted.ticket.enqueued = True
        await done.wait()
        if error is not None:
            raise error
        await self._process_and_send(self._normalize_result(result, context), context)

    async def _dispatch_batched(self, obs, ctx):
        """Upstream enqueue made atomic: a request is either queued (and later run) or not."""
        import anyio

        self._ensure_dispatch_loop()
        request = _PendingRequest(obs=obs, ctx=ctx)
        with anyio.CancelScope(shield=True) as scope:
            scope.deadline = anyio.current_time() + self._timeout
            await self._send_stream.send(request)
            obs.ticket.enqueued = True
        if not obs.ticket.enqueued:
            raise RuntimeError("Policy dispatcher did not accept the request")
        return await request.wait()

    def _binding(self, context) -> _SessionBinding:
        if context not in self._sessions:
            self._sessions[context] = _SessionBinding(self.policy.new_session(), "context")
        binding = self._sessions[context]
        if binding is None:
            raise ValueError("Task policy session did not start")
        return binding

    def session(self, context):
        return self._binding(context).model_session

    def predict(self, observation, context):
        return self.predict_batch([observation], [context])[0]

    def predict_batch(self, observations, contexts):
        tickets = [o.ticket for o in observations if isinstance(o, _Admitted)]
        live = []
        for index, (observation, context) in enumerate(zip(observations, contexts, strict=True)):
            payload = observation.observation if isinstance(observation, _Admitted) else observation
            if payload is not None:
                live.append((index, payload, context))
        try:
            results = [{} for _ in observations]
            if live:
                indices, payloads, live_contexts = zip(*live, strict=True)
                for index, result in zip(
                    indices, self._predict_settled(payloads, live_contexts), strict=True
                ):
                    results[index] = result
            return results
        finally:
            # The model call is over (or never started): its capacity is free again.
            for ticket in tickets:
                ticket.release()

    def _predict_settled(self, observations, contexts):
        if self._failed:
            raise RuntimeError("Shared policy is quarantined after a failed inference")
        requests = [
            (self.session(context), observation)
            for observation, context in zip(observations, contexts, strict=True)
        ]
        if len({id(session) for session, _ in requests}) != len(requests):
            raise ValueError("A policy session can have only one inference in a batch")
        started = time.monotonic()
        try:
            results = list(self._predict(requests))
            if len(results) != len(requests):
                raise RuntimeError("Batch model returned the wrong number of responses")
        except Exception:
            self._failed = True
            raise
        finally:
            self._model_seconds += time.monotonic() - started
        self._batches[len(requests)] += 1
        if self.service_id is not None:
            results = [
                {
                    **result,
                    "service_id": self.service_id,
                    "alphaapollo_harness_service_id": self.service_id,
                    "alphaapollo_policy_session_id": self.session(context).id,
                    "alphaapollo_policy_scope": self._binding(context).scope,
                }
                for result, context in zip(results, contexts, strict=True)
            ]
        return results

    def snapshot(self):
        return {
            "implementation": "vla_eval.PredictModelServer",
            "batch_histogram": dict(self._batches),
            "requests": sum(size * count for size, count in self._batches.items()),
            "model_seconds": self._model_seconds,
            "failed": self._failed,
            "accepted": self._accepted,
        }


class SharedPolicyService:
    """One policy process shared by concurrent clients; its creator owns its lifetime.

    The OpenPI endpoint on ``port`` and the native harness endpoint on
    ``harness_port`` feed one dispatcher. ``GET /healthz`` on the OpenPI port
    reports 200 while the service accepts requests and 503 once a failure is
    latched; the process then exits so that every client loses the service.
    """

    def __init__(
        self,
        policy,
        *,
        metadata,
        host,
        port,
        harness_port,
        max_batch,
        window_ms=10.0,
        max_pending=128,
        request_timeout_s=300.0,
        stats_output=None,
        keepalive_s=20.0,
    ):
        validate_service_options(
            max_batch=max_batch,
            window_ms=window_ms,
            max_pending=max_pending,
            request_timeout_s=request_timeout_s,
            port=port,
            harness_port=harness_port,
        )
        prediction_callable(policy, max_batch)
        self.policy = policy
        self.host, self.port, self.harness_port = host, port, harness_port
        self.max_batch, self.window_ms, self.max_pending = max_batch, window_ms, max_pending
        self.timeout = request_timeout_s
        self.stats_output = Path(stats_output) if stats_output else None
        self.keepalive_s = keepalive_s
        self.service_id = uuid.uuid4().hex
        self.metadata = {
            **metadata,
            "service_id": self.service_id,
            "alphaapollo": {
                **metadata.get("alphaapollo", {}),
                "harness_service_id": self.service_id,
            },
            "max_batch": max_batch,
            "window_ms": window_ms,
            "max_pending": max_pending,
            "request_timeout_s": request_timeout_s,
            "harness_port": harness_port,
        }
        self.harness_service_id = self.service_id
        self.server = None

    def snapshot(self):
        return self.server.snapshot() if self.server is not None else {"failed": False}

    def _health(self, connection, request):
        if request.path != "/healthz" and not self.snapshot()["failed"]:
            return None
        # Readiness names this instance, so a client admitted against one service
        # never mistakes a restarted service for it.
        failed = self.snapshot()["failed"]
        body = json.dumps({"status": "failed" if failed else "ok", "service_id": self.service_id})
        status = HTTPStatus.SERVICE_UNAVAILABLE if failed else HTTPStatus.OK
        return connection.respond(status, body + "\n")

    def _write_stats(self, started):
        if self.stats_output is None:
            return
        temporary = self.stats_output.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    **self.snapshot(),
                    "service_id": self.service_id,
                    "serving_seconds": time.monotonic() - started,
                    "load_seconds": self.metadata.get("load_seconds"),
                    "warmup_inferences": self.metadata.get("warmup_inferences", 0),
                },
                indent=2,
            )
            + "\n"
        )
        temporary.replace(self.stats_output)

    async def _handle_openpi(self, socket):
        from openpi_client import msgpack_numpy
        from vla_eval.model_servers.base import SessionContext
        from websockets.exceptions import ConnectionClosed

        native = self.server
        context = SessionContext(uuid.uuid4().hex, "")
        session = native.session(context)
        packer = msgpack_numpy.Packer()
        await socket.send(packer.pack({**self.metadata, "session_id": session.id}))

        async def send_action(action):
            await socket.send(packer.pack(action))

        context._send_action_fn = send_action
        disconnected = asyncio.create_task(socket.wait_closed())
        try:
            async for message in socket:
                response = asyncio.create_task(
                    native.on_observation(msgpack_numpy.unpackb(message), context)
                )
                try:
                    done, _ = await asyncio.wait(
                        [response, disconnected],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if disconnected in done:
                        return
                    if response not in done:
                        raise TimeoutError("Policy request timed out")
                    response.result()
                finally:
                    response.cancel()
                    await asyncio.gather(response, return_exceptions=True)
        except ConnectionClosed:
            pass
        except Exception:
            logger.exception("OpenPI session failed in the shared policy service")
            await socket.close(code=1011, reason="Policy request failed")
        finally:
            disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)

    async def serve(self, stop=None):
        """Serve both endpoints until ``stop`` is set, a signal arrives or a failure latches."""
        import anyio
        from vla_eval.model_servers.serve import serve_async
        from websockets.asyncio.server import serve

        self.server = HarnessPolicyServer(
            self.policy,
            max_batch=self.max_batch,
            window_ms=self.window_ms,
            max_pending=self.max_pending,
            request_timeout_s=self.timeout,
            service_id=self.service_id,
        )
        owns_signals = stop is None
        stop = stop or asyncio.Event()
        loop = asyncio.get_running_loop()
        installed = []
        for signum in (signal.SIGINT, signal.SIGTERM) if owns_signals else ():
            try:
                loop.add_signal_handler(signum, stop.set)
                installed.append(signum)
            except (ValueError, NotImplementedError):
                pass
        started = time.monotonic()
        failed = False
        try:
            async with anyio.create_task_group() as tasks:
                await tasks.start(serve_async, self.server, self.host, self.harness_port)
                async with serve(
                    self._handle_openpi,
                    self.host,
                    self.port,
                    compression=None,
                    max_size=64 * 1024 * 1024,
                    max_queue=1,
                    close_timeout=1,
                    ping_interval=self.keepalive_s,
                    ping_timeout=self.keepalive_s,
                    process_request=self._health,
                ):
                    while not stop.is_set() and not failed:
                        self._write_stats(started)
                        failed = self.server.failed
                        if not failed:
                            try:
                                await asyncio.wait_for(stop.wait(), timeout=1)
                            except asyncio.TimeoutError:
                                pass
                tasks.cancel_scope.cancel()
            if failed:
                # Raised outside the task group so callers see one plain error.
                raise RuntimeError("Shared policy failed; restart its service")
        finally:
            for signum in installed:
                loop.remove_signal_handler(signum)
            self._write_stats(started)

    def serve_forever(self):
        asyncio.run(self.serve())
