"""Constructed models exercise routing, bounded admission and failure fan-out."""

import threading
from concurrent.futures import CancelledError

import pytest

from alphaapollo.domains.robotics.policy.serving.batching import (
    MicroBatcher,
    validate_batch_options,
)


@pytest.mark.parametrize(
    "values",
    [
        (0, 0, 1),
        (True, 0, 1),
        (2, 0, 1),
        (1, -1, 1),
        (1, float("nan"), 1),
        (1, float("inf"), 1),
        (1, True, 1),
        (1, 0, False),
    ],
)
def test_invalid_limits_fail_before_thread_start(values):
    with pytest.raises(ValueError):
        validate_batch_options(*values)


def test_filled_batches_route_every_result_and_partial_batch_flushes():
    sizes = []

    def predict(batch):
        sizes.append(len(batch))
        return [number * 2 for number in batch]

    batcher = MicroBatcher(predict, max_batch=4, window_ms=50, max_pending=16)
    try:
        futures = [batcher.submit(i) for i in range(11)]
        assert [f.result(timeout=2) for f in futures] == list(range(0, 22, 2))
        assert sizes == [4, 4, 3]
        assert batcher.snapshot()["requests"] == 11
    finally:
        batcher.close()


@pytest.mark.parametrize("wrong_count", [False, True])
def test_model_failure_reaches_every_waiter_and_poisoned_service(wrong_count):
    def predict(batch):
        if wrong_count:
            return []
        raise ValueError("broken model")

    batcher = MicroBatcher(predict, max_batch=4, window_ms=20, max_pending=16)
    try:
        futures = [batcher.submit(i) for i in range(4)]
        for future in futures:
            with pytest.raises((ValueError, RuntimeError)):
                future.result(timeout=2)
        with pytest.raises(RuntimeError, match="unavailable"):
            batcher.submit(8)
    finally:
        batcher.close()


def test_disconnect_discards_queued_request_and_close_bounds_stuck_model():
    running, release = threading.Event(), threading.Event()
    seen = []

    def predict(batch):
        seen.extend(batch)
        running.set()
        assert release.wait(3)
        return batch

    batcher = MicroBatcher(predict, max_batch=1, window_ms=0, max_pending=2)
    first = batcher.submit("running")
    assert running.wait(2)
    cancelled = batcher.submit("disconnected")
    with pytest.raises(RuntimeError, match="queue is full"):
        batcher.submit("overflow")
    assert cancelled.cancel()
    pending = batcher.submit("replacement")
    try:
        with pytest.raises(TimeoutError, match="did not stop"):
            batcher.close(timeout_s=0.01)
        for future in (first, pending):
            with pytest.raises(RuntimeError, match="closed"):
                future.result(timeout=1)
        with pytest.raises(CancelledError):
            cancelled.result()
    finally:
        release.set()
        batcher.close()
    assert seen == ["running"]
