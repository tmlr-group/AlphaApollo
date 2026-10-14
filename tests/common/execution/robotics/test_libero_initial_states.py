"""Shared compatibility tests for LIBERO initial-state loading."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from alphaapollo.common.execution.robotics._libero_initial_states import (
    _initial_state_safe_globals,
    libero_initial_state_load_context,
)


def _serialized_name(entry: object) -> str:
    if isinstance(entry, tuple):
        return entry[1]
    return f"{entry.__module__}.{entry.__name__}"


def test_safe_globals_cover_the_historical_numpy_pickle_types() -> None:
    import numpy as np

    allowed = _initial_state_safe_globals()

    reconstruct_entries = allowed[:-3]
    assert not isinstance(reconstruct_entries[0], tuple)
    assert "numpy.core.multiarray._reconstruct" in {
        _serialized_name(entry) for entry in reconstruct_entries
    }
    assert all(
        entry is reconstruct_entries[0]
        or isinstance(entry, tuple)
        and entry[0] is reconstruct_entries[0]
        for entry in reconstruct_entries
    )
    assert allowed[-3:] == [np.ndarray, np.dtype, type(np.dtype(np.float64))]


def test_load_context_is_a_noop_without_safe_globals() -> None:
    entered = False

    with libero_initial_state_load_context(None):
        entered = True

    assert entered


def test_load_context_serializes_the_process_wide_allowlist() -> None:
    worker_count = 4
    start = threading.Barrier(worker_count)
    counter_lock = threading.Lock()
    active = 0
    peak = 0

    class _SafeGlobals:
        def __init__(self, allowed: list[object]) -> None:
            assert allowed

        def __enter__(self) -> None:
            nonlocal active, peak
            with counter_lock:
                active += 1
                peak = max(peak, active)

        def __exit__(self, *_args: object) -> None:
            nonlocal active
            with counter_lock:
                active -= 1

    torch_module = SimpleNamespace(serialization=SimpleNamespace(safe_globals=_SafeGlobals))
    errors: list[BaseException] = []

    def load() -> None:
        try:
            start.wait(timeout=5.0)
            with libero_initial_state_load_context(torch_module):
                time.sleep(0.02)
        except BaseException as exc:  # noqa: BLE001 - reported on the main thread
            errors.append(exc)

    threads = [threading.Thread(target=load) for _ in range(worker_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    assert not any(thread.is_alive() for thread in threads)
    assert not errors, errors
    assert peak == 1
    assert active == 0
