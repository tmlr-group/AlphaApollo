"""Pinned harness loading and single-owner simulator session lifecycle.

Benchmark task, action and observation semantics belong in each benchmark file.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotEpisodeStatus,
    RobotObservation,
    RobotResetResult,
    RobotTask,
)
from alphaapollo.common.execution.robotics.sources import source as _source
from alphaapollo.common.execution.workspace import ArtifactStore

REVISION = "5cf77e86884d3efa2a398c55343338dd6701c748"
if TYPE_CHECKING:
    from alphaapollo.common.execution.robotics.backends.libero import (
        LiberoBackend as HarnessBackend,
    )
    from alphaapollo.common.execution.robotics.backends.libero import load, validate


logger = logging.getLogger(__name__)


def resolve(module: str, name: str) -> Any:
    """Load the audited adapter only from a clean, pinned source checkout."""
    spec = importlib.util.find_spec("vla_eval")
    if spec is None or spec.origin is None:
        raise RuntimeError("use containers run to load the pinned harness container")
    package = Path(spec.origin).resolve().parent
    try:
        root = Path(
            subprocess.check_output(
                ["git", "-C", str(package), "rev-parse", "--show-toplevel"], text=True
            ).strip()
        )
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RobotEvidenceError("cannot verify the harness source checkout") from exc
    if (
        root.resolve() != _source("vla-evaluation-harness")
        or package != root / "src" / "vla_eval"
        or revision != REVISION
        or dirty
    ):
        raise RobotEvidenceError(f"harness requires a clean source checkout at {REVISION}")
    return getattr(importlib.import_module(module), name)


def create(module: str, name: str, **options: Any) -> Any:
    return resolve(module, name)(**options)


class Session:
    """Serialize one benchmark on its simulator owner thread."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        factory: Callable[..., Any],
    ) -> None:
        self._store = artifact_store
        self._factory = factory
        self._verified = factory is None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="harness")
        self._lock = threading.RLock()
        self._closed = False
        self._benchmark: Any = None
        self._observation: RobotObservation | None = None
        self._environment: dict[str, Any] = {}
        self._state = RobotEpisodeStatus(False, False, None, None, 0)
        self._unknown = False

    def reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        with self._lock:
            self._open()
            return self._executor.submit(self._reset, task, context).result()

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
        return self.status().terminated

    @property
    def truncated(self) -> bool:
        return self.status().truncated

    @property
    def success(self) -> bool | None:
        return self.status().success

    @property
    def termination_reason(self) -> str | None:
        return self.status().termination_reason

    @property
    def steps_used(self) -> int:
        return self.status().episode_steps_used

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._observation = None
            try:
                self._executor.submit(self._dispose).result()
            finally:
                self._executor.shutdown(wait=True)

    def _open(self) -> None:
        if self._closed:
            raise RuntimeError("harness backend is closed")

    def _active(self) -> None:
        self._open()
        if self._unknown:
            raise RobotEvidenceError("harness episode state is unknown; reset is required")
        if self._observation is None:
            raise RuntimeError("reset must be called first")

    def _dispose(self) -> None:
        benchmark, self._benchmark = self._benchmark, None
        if benchmark is not None:
            benchmark.cleanup()

    def _abort(self) -> None:
        try:
            self._dispose()
        except Exception:
            logger.warning("harness cleanup failed", exc_info=True)


def __getattr__(name: str) -> Any:
    # Resolve the former LIBERO-only exports after the shared session loads;
    # eager imports here would cycle through libero.episode back to this module.
    aliases = {"HarnessBackend": "LiberoBackend", "load": "load", "validate": "validate"}
    if name not in aliases:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from alphaapollo.common.execution.robotics.backends import libero

    return getattr(libero, aliases[name])


__all__ = ["REVISION", "Session", "create", "resolve", "HarnessBackend", "load", "validate"]
