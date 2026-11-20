"""Bounded micro-batching for synchronous models, independent of dataset and wire format.

One thread owns the model. Cancelled queued work is discarded; in-flight model
calls cannot be interrupted, so close bounds its wait and the service process
owner is responsible for terminating an unresponsive accelerator.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Generic, TypeVar

from .predict import validate_batch_options

Request = TypeVar("Request")
Response = TypeVar("Response")


@dataclass
class _Pending(Generic[Request, Response]):
    request: Request
    future: Future[Response]
    queued: float


class MicroBatcher(Generic[Request, Response]):
    def __init__(
        self,
        predict_batch: Callable[[Sequence[Request]], Sequence[Response]],
        *,
        max_batch: int,
        window_ms: float,
        max_pending: int,
    ) -> None:
        validate_batch_options(max_batch, window_ms, max_pending)
        self._predict = predict_batch
        self._max_batch, self._window = max_batch, window_ms / 1000
        self._capacity = max_pending
        self._condition = threading.Condition()
        self._pending: deque[_Pending] = deque()
        self._outstanding: set[Future] = set()
        self._closed = False
        self._failure: BaseException | None = None
        self._batches: Counter[int] = Counter()
        self._model_seconds = self._queue_seconds = 0.0
        self._thread = threading.Thread(target=self._run, name="vla-batcher", daemon=True)
        self._thread.start()

    def submit(self, request: Request) -> Future[Response]:
        with self._condition:
            if self._closed or self._failure is not None:
                raise RuntimeError("Batch service is unavailable") from self._failure
            self._outstanding = {f for f in self._outstanding if not f.done()}
            self._pending = deque(p for p in self._pending if not p.future.cancelled())
            if len(self._outstanding) >= self._capacity:
                raise RuntimeError("Batch service queue is full")
            future: Future[Response] = Future()
            self._pending.append(_Pending(request, future, time.monotonic()))
            self._outstanding.add(future)
            self._condition.notify_all()
            return future

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if self._closed:
                    return
                deadline = self._pending[0].queued + self._window
                while len(self._pending) < self._max_batch and not self._closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._condition.wait(remaining)
                if self._closed:
                    return
                batch = []
                while self._pending and len(batch) < self._max_batch:
                    item = self._pending.popleft()
                    if item.future.set_running_or_notify_cancel():
                        batch.append(item)
            if not batch:
                continue
            started = time.monotonic()
            try:
                results = list(self._predict([item.request for item in batch]))
                if len(results) != len(batch):
                    raise RuntimeError("Batch model returned the wrong number of responses")
                with self._condition:
                    self._batches[len(batch)] += 1
                    self._model_seconds += time.monotonic() - started
                    self._queue_seconds += sum(started - item.queued for item in batch)
                    for item, result in zip(batch, results, strict=True):
                        if not item.future.done():
                            item.future.set_result(result)
            except BaseException as error:
                logging.exception("Batch model failed")
                with self._condition:
                    self._failure = error
                    self._closed = True
                    self._reject_outstanding(error)
                return

    def _reject_outstanding(self, error: BaseException) -> None:
        for future in self._outstanding:
            if not future.done():
                # A queued future can be cancelled concurrently by a disconnected
                # caller; claim it before publishing its terminal error.
                if future.running() or future.set_running_or_notify_cancel():
                    future.set_exception(error)
        self._pending.clear()

    def snapshot(self) -> dict:
        with self._condition:
            return {
                "batch_histogram": dict(self._batches),
                "requests": sum(size * count for size, count in self._batches.items()),
                "model_seconds": self._model_seconds,
                "queue_seconds": self._queue_seconds,
                "failed": self._failure is not None,
            }

    def close(self, timeout_s: float = 5.0) -> None:
        with self._condition:
            self._closed = True
            self._reject_outstanding(RuntimeError("Batch service closed"))
            self._condition.notify_all()
        self._thread.join(timeout_s)
        if self._thread.is_alive():
            raise TimeoutError("Batch model did not stop; terminate its service process")
