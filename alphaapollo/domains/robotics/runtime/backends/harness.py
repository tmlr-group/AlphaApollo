"""Pinned harness loading and single-owner simulator session lifecycle.

Benchmark task, action and observation semantics belong in each benchmark file.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from pathlib import Path
from typing import Any

from alphacore.environments.robotics.protocol import RobotEvidenceError
from alphacore.environments.robotics.schemas import (
    EpisodeResetContext,
    RobotEpisodeStatus,
    RobotObservation,
    RobotResetResult,
    RobotTask,
)

from alphaapollo.domains.robotics.runtime.sources import VERSIONS, git_output
from alphaapollo.domains.robotics.runtime.sources import source as _source

REVISION = VERSIONS["vla-evaluation-harness"]
logger = logging.getLogger(__name__)


def resolve(module: str, name: str) -> Any:
    """Load the audited adapter only from a clean, pinned source checkout."""
    spec = importlib.util.find_spec("vla_eval")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "install the pinned third_party/vla-evaluation-harness checkout in the execution "
            "environment, or use its configured robotics container"
        )
    package = Path(spec.origin).resolve().parent
    try:
        root = Path(git_output(package, "rev-parse", "--show-toplevel"))
        revision = git_output(root, "rev-parse", "HEAD")
        dirty = git_output(root, "status", "--porcelain", "--untracked-files=normal")
    except (OSError, RuntimeError) as exc:
        raise RobotEvidenceError("cannot verify the harness source checkout") from exc
    expected = _source("vla-evaluation-harness")
    if root.resolve() != expected or package != root / "src" / "vla_eval":
        # A pinned, clean checkout elsewhere is still refused; say where it must be.
        raise RobotEvidenceError(
            f"vla_eval imports from {package}, but the harness source checkout must be "
            f"{expected} (with vla_eval under its src/): initialize AlphaApollo's "
            "third_party/vla-evaluation-harness submodule, or set ALPHACORE_ROBOTICS_SOURCES "
            "to the directory that holds your vla-evaluation-harness checkout"
        )
    if revision != REVISION or dirty:
        raise RobotEvidenceError(
            f"harness requires a clean source checkout at {REVISION}; "
            f"measured {revision or 'unknown revision'} at {root}, "
            f"{'clean' if not dirty else 'locally modified'}"
        )
    return getattr(importlib.import_module(module), name)


class Session:
    """Serialize one benchmark on its simulator owner thread.

    Deadlock-freedom invariant: work units are submitted only while the
    caller holds ``_lock`` and blocks on their result, and executor-thread
    code never acquires ``_lock`` itself.

    Subclasses implement ``_reset`` and may extend ``_dispose`` to release
    benchmark-specific resources on the simulator thread. ``_before_close`` is
    for resources that must be flushed on the thread initiating close. Session
    owns ``_owner``, executor shutdown, and idempotence, including close callbacks.
    """

    def __init__(self, *, factory: Callable[..., Any]) -> None:
        self._factory = factory
        self._owner: int | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="harness", initializer=self._bind_owner
        )
        self._lock = threading.RLock()
        self._closed = False
        self._benchmark: Any = None
        self._observation: RobotObservation | None = None
        self._state = RobotEpisodeStatus(
            terminated=False,
            truncated=False,
            success=None,
            termination_reason=None,
            episode_steps_used=0,
        )
        self._unknown = False

    def reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        with self._lock:
            self._open()
            return self._executor.submit(copy_context().run, self._reset, task, context).result()

    def observe(self) -> RobotObservation:
        with self._lock:
            self._active()
            assert self._observation is not None
            return self._observation

    def status(self) -> RobotEpisodeStatus:
        with self._lock:
            self._active()
            return self._state

    @property
    def terminated(self) -> bool:
        with self._lock:
            return self._state.terminated

    @property
    def truncated(self) -> bool:
        with self._lock:
            return self._state.truncated

    @property
    def success(self) -> bool | None:
        with self._lock:
            return self._state.success

    @property
    def termination_reason(self) -> str | None:
        with self._lock:
            return self._state.termination_reason

    @property
    def steps_used(self) -> int:
        with self._lock:
            return self._state.episode_steps_used

    def close(self) -> None:
        owner_thread = threading.get_ident() == self._owner
        # The caller can hold _lock while waiting for this worker. The owner
        # must neither acquire that lock nor wait for its own executor.
        with nullcontext() if owner_thread else self._lock:
            if self._closed:
                return
            self._closed = True
            self._observation = None
            try:
                try:
                    self._before_close()
                finally:
                    if owner_thread:
                        self._dispose()
                    else:
                        self._executor.submit(self._dispose).result()
            finally:
                self._executor.shutdown(wait=not owner_thread)

    def _bind_owner(self) -> None:
        self._owner = threading.get_ident()

    def _before_close(self) -> None:
        """Flush caller-owned resources once, after marking this session closed."""

    def _open(self) -> None:
        if self._closed:
            raise RuntimeError("harness backend is closed")

    def _active(self, operation: str | None = None) -> None:
        label = f" before {operation}" if operation else ""
        self._open()
        if self._unknown:
            raise RobotEvidenceError(f"harness episode state is unknown; reset is required{label}")
        if self._observation is None:
            raise RuntimeError(f"reset must be called{label}")

    def _dispose(self) -> None:
        benchmark, self._benchmark = self._benchmark, None
        if benchmark is not None:
            benchmark.cleanup()

    def _abort(self) -> None:
        try:
            self._dispose()
        except Exception:
            logger.warning("harness cleanup failed", exc_info=True)


__all__ = ["REVISION", "Session", "resolve"]
