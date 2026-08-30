"""Scoped compatibility for LIBERO's NumPy initial-state files."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# PyTorch's safe-globals registry is process-wide and its context manager is
# not reference-counted. Every repository path that loads a LIBERO initial
# state must therefore use this one lock.
_INITIAL_STATE_LOAD_LOCK = threading.Lock()


def _initial_state_safe_globals() -> list[Any]:
    """Return the exact NumPy globals stored by the pinned LIBERO files."""

    import numpy as np

    try:
        numpy_multiarray = importlib.import_module("numpy._core.multiarray")
    except ImportError:  # NumPy 1.x
        numpy_multiarray = importlib.import_module("numpy.core.multiarray")
    reconstruct = numpy_multiarray._reconstruct
    reconstruct_entries: list[Any] = [reconstruct]
    if getattr(reconstruct, "__module__", None) != "numpy.core.multiarray":
        # NumPy 2 moved the implementation, but the pinned files record the
        # historical name. Keep both names so files written before and after
        # the move resolve to the same reviewed callable.
        reconstruct_entries.append((reconstruct, "numpy.core.multiarray._reconstruct"))
    return [
        *reconstruct_entries,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.float64)),
    ]


@contextmanager
def libero_initial_state_load_context(torch_module: Any | None) -> Iterator[None]:
    """Allow only the NumPy values needed by a LIBERO initial-state load.

    Lightweight stubs and PyTorch versions without ``safe_globals`` keep their
    existing behavior. When the API is available, the allowance is scoped and
    serialized across both preparation and runtime consumers.
    """

    serialization = getattr(torch_module, "serialization", None)
    safe_globals = getattr(serialization, "safe_globals", None)
    if not callable(safe_globals):
        yield
        return

    with _INITIAL_STATE_LOAD_LOCK, safe_globals(_initial_state_safe_globals()):
        yield
