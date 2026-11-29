# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deferred tool-socket, Environment-socket, and workspace cleanup lifecycle."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from alphaapollo.reasoning.agents._external_agent_runtime.contracts import ExternalAgentSession

logger = logging.getLogger(__name__)


def _report_deferred_environment_close(outcome: Future[Any]) -> None:
    """Make a late cleanup failure visible after the caller has already left."""

    try:
        outcome.result()
    except BaseException:  # noqa: BLE001 - report cleanup even after a primary failure
        logger.exception("deferred Environment cleanup failed after bridge close timeout")


@dataclass(eq=False, slots=True)
class _PendingEnvironmentCleanup:
    """One Environment socket or deferred close that still needs its workspace."""

    socket: Any
    close_future: Future[Any] | None = None
    environment: Any = None


def _close_all(sessions: Sequence[ExternalAgentSession]) -> list[BaseException]:
    errors: list[BaseException] = []
    for session in sessions:
        try:
            session.close()
        except BaseException as exc:  # noqa: BLE001 - report every close failure
            errors.append(exc)
    return errors


class _DeferredCleanupTracker:
    """Coordinate retries and workspace release across tool and Environment sockets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending_tool_sockets: set[Any] = set()
        self._pending_environment_cleanups: set[_PendingEnvironmentCleanup] = set()
        self._pending_workspace_cleanups: list[tuple[set[Any], Callable[[], None]]] = []
        self._active_workspace_cleanups: set[threading.Event] = set()

    def close_tool_socket(self, owner: Any) -> None:
        try:
            owner.close()
        except BaseException:
            with self._lock:
                self._pending_tool_sockets.add(owner)
            logger.warning(
                "tool bridge cleanup failed; Runtime retains it for retry", exc_info=True
            )
            raise
        else:
            with self._lock:
                self._pending_tool_sockets.discard(owner)

    def _active_cleanup_blockers_locked(self) -> set[Any]:
        return self._pending_tool_sockets | self._pending_environment_cleanups

    def _pop_ready_workspace_cleanups_locked(
        self,
    ) -> tuple[list[Callable[[], None]], threading.Event | None]:
        active = self._active_cleanup_blockers_locked()
        ready: list[Callable[[], None]] = []
        waiting: list[tuple[set[Any], Callable[[], None]]] = []
        for owners, cleanup in self._pending_workspace_cleanups:
            remaining = owners & active
            if remaining:
                waiting.append((remaining, cleanup))
            else:
                ready.append(cleanup)
        self._pending_workspace_cleanups = waiting
        if not ready:
            return ready, None
        done = threading.Event()
        self._active_workspace_cleanups.add(done)
        return ready, done

    def _run_ready_workspace_cleanups(
        self,
        ready: Sequence[Callable[[], None]],
        done: threading.Event | None,
    ) -> list[BaseException]:
        if not ready:
            return []
        # A reusable-workspace callback takes _workspace_lock; run it outside
        # _lock to avoid reversing ownership lock order.
        errors: list[BaseException] = []
        try:
            for cleanup in ready:
                try:
                    cleanup()
                except BaseException as exc:  # noqa: BLE001 - retain failed cleanup callbacks
                    errors.append(exc)
                    with self._lock:
                        self._pending_workspace_cleanups.append((set(), cleanup))
        finally:
            if done is not None:
                with self._lock:
                    self._active_workspace_cleanups.discard(done)
                done.set()
        return errors

    def defer_environment_cleanup(
        self,
        environment_socket: Any,
        close_future: Future[Any] | None = None,
        *,
        environment: Any = None,
    ) -> _PendingEnvironmentCleanup:
        pending = _PendingEnvironmentCleanup(
            socket=environment_socket,
            close_future=close_future,
            environment=environment,
        )
        with self._lock:
            self._pending_environment_cleanups.add(pending)
        if close_future is not None:

            def _complete(outcome: Future[Any]) -> None:
                try:
                    _report_deferred_environment_close(outcome)
                finally:
                    self._finish_deferred_environment_cleanup(pending)

            close_future.add_done_callback(_complete)
        return pending

    def _finish_deferred_environment_cleanup(self, pending: _PendingEnvironmentCleanup) -> None:
        with self._lock:
            self._pending_environment_cleanups.discard(pending)
            ready, done = self._pop_ready_workspace_cleanups_locked()
        for exc in self._run_ready_workspace_cleanups(ready, done):
            logger.error(
                "deferred workspace cleanup failed after Environment close",
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    def _retry_environment_cleanup(self, pending: _PendingEnvironmentCleanup) -> None:
        if pending.socket is not None:
            pending.socket.close()
        if pending.close_future is not None:
            if not pending.close_future.done():
                raise RuntimeError("deferred Environment cleanup is still in flight")
            with self._lock:
                self._pending_environment_cleanups.discard(pending)
            return
        try:
            if pending.environment is not None:
                pending.environment.close()
        finally:
            with self._lock:
                self._pending_environment_cleanups.discard(pending)

    def cleanup_workspace_after_tools(
        self, owners: Sequence[Any], cleanup: Callable[[], None]
    ) -> None:
        with self._lock:
            pending = set(owners) & self._active_cleanup_blockers_locked()
            if pending:
                self._pending_workspace_cleanups.append((pending, cleanup))
                return
        cleanup()

    def retry_tool_cleanup(self) -> list[BaseException]:
        # A failed close must retain its owner even when another exception is
        # primary. Retry before endpoint reuse, and on every Runtime.close().
        with self._lock:
            pending_tools = tuple(self._pending_tool_sockets)
            pending_environments = tuple(self._pending_environment_cleanups)
        errors: list[BaseException] = []
        for owner in pending_tools:
            try:
                self.close_tool_socket(owner)
            except BaseException as exc:  # noqa: BLE001 - collect remaining cleanup failures
                errors.append(exc)
        for pending in pending_environments:
            try:
                self._retry_environment_cleanup(pending)
            except BaseException as exc:  # noqa: BLE001 - collect remaining cleanup failures
                errors.append(exc)
        with self._lock:
            in_flight = tuple(self._active_workspace_cleanups)
        for event in in_flight:
            event.wait()
        with self._lock:
            ready, done = self._pop_ready_workspace_cleanups_locked()
        errors.extend(self._run_ready_workspace_cleanups(ready, done))
        return errors
