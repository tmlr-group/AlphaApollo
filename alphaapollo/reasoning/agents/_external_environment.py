# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Owner-thread confinement for environments called by external agent bridges."""

from __future__ import annotations

import itertools
import queue
import threading
from collections.abc import Callable
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.environment_lifecycle import (
    EnvironmentInitialization,
    initialize_environment,
)

#: How long to wait for the Environment thread to retire after close.
_ENVIRONMENT_THREAD_JOIN_S = 30.0
#: Numbers the Environment threads so a stack dump can tell them apart. The
#: fault this confinement fixes was invisible for as long as it was because
#: nothing in the record named which thread had touched which Environment; a
#: batch of shared names would leave the next one just as hard to read.
_ENVIRONMENT_THREAD_SEQUENCE = itertools.count()

#: How often a caller waiting on the Environment thread re-checks that it is
#: still there. A caller must never outlive the thread it is waiting on.
_ENVIRONMENT_LIVENESS_POLL_S = 0.05


class _ConfinedEnvironment:
    """Run every Environment call on the one thread that created it.

    A simulator Environment is not thread-safe. MuJoCo binds its OpenGL context
    to the thread that created it, and stepping the same model from two threads
    is undefined. The external-agent path has two threads by construction: the
    Runtime creates and finally closes the Environment on the executing thread,
    while every bridged tool call is served on the socket's own thread.

    Left alone, that combination does not raise. It renders. The frames it
    returns are garbage -- in a measured LIBERO run, 97% of stored camera
    frames were noise, and only the reset frames, taken before the socket
    thread existed, were correct. Nothing in the run record showed it, so the
    planner and the policy were scored on images they could not have used.

    This proxy removes the second thread rather than trying to make the
    Environment tolerate it: the factory runs here, so the context is created
    on the owning thread, and every later call is handed back to that same
    thread. Callers keep using the Environment exactly as before.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._requests: queue.Queue[Any] = queue.Queue()
        self._started = threading.Event()
        self._start_error: BaseException | None = None
        self._environment: Any = None
        self._factory = factory
        self._retiring = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._close_started = False
        self._close_done = threading.Event()
        self._thread = threading.Thread(
            target=self._own,
            name=f"alphaapollo-environment-{next(_ENVIRONMENT_THREAD_SEQUENCE)}",
            daemon=True,
        )
        self._thread.start()
        self._started.wait()
        if self._start_error is not None:
            raise self._start_error

    def _own(self) -> None:
        try:
            self._environment = self._factory()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
            self._start_error = exc
            return
        finally:
            self._started.set()
        while True:
            request = self._requests.get()
            if request is None:
                self._retiring.set()
                return
            call, box, done = request
            try:
                box["result"] = call(self._environment)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
                box["error"] = exc
            finally:
                done.set()

    @property
    def raw(self) -> Any:
        """The owned Environment, for identity checks only -- never to call."""

        return self._environment

    def initialize(
        self,
        task: AgentTask,
        *,
        seed: int | None,
    ) -> EnvironmentInitialization:
        """Initialize the raw Environment on the thread that owns it.

        The shared initializer inspects ``Environment.init`` to preserve the
        legacy ``init(system, prompt)`` contract. It must therefore inspect the
        raw bound method, not this proxy's generic forwarding callable.
        """

        return self.submit(lambda environment: initialize_environment(environment, task, seed=seed))

    def submit(self, call: Callable[[Any], Any]) -> Any:
        """Run ``call`` against the Environment on its owning thread."""

        # A call already running on the owning thread holds it. Queueing from
        # there would wait for a worker that cannot come back round to serve
        # the request, so re-entrant calls run inline -- they are already
        # confined, which is the only property this proxy has to preserve.
        if threading.current_thread() is self._thread:
            return call(self._environment)
        box: dict[str, Any] = {}
        done = threading.Event()
        # Admission and retirement share one lock. A request is therefore
        # either queued before the sentinel or refused; it cannot slip behind
        # the sentinel after a separate liveness check.
        with self._lifecycle_lock:
            if self._retiring.is_set() or not self._thread.is_alive():
                raise RuntimeError("the Environment thread is no longer running")
            self._requests.put((call, box, done))
        # Waiting without a liveness check is waiting forever: a request queued
        # behind the retirement sentinel is never served, and the caller has no
        # other signal that its result is not coming.
        while not done.wait(_ENVIRONMENT_LIVENESS_POLL_S):
            if not self._thread.is_alive() and not done.is_set():
                raise RuntimeError("the Environment thread retired before serving the call")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def shutdown(self) -> None:
        """Stop the owning thread once the Environment itself is closed."""

        with self._lifecycle_lock:
            if not self._retiring.is_set():
                self._retiring.set()
                if self._thread.is_alive():
                    self._requests.put(None)
        # A thread cannot join itself; shutdown() reached from a call running on
        # the owning thread only has to post the sentinel.
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=_ENVIRONMENT_THREAD_JOIN_S)

    def close(self) -> None:
        """Close the raw Environment and retire its owning thread."""

        def close_owned(environment: Any) -> None:
            close = getattr(environment, "close", None)
            if callable(close):
                close()

        with self._close_lock:
            owns_close = not self._close_started
            self._close_started = True
        if not owns_close:
            # A raw close may itself reach back through the proxy. It is already
            # on the owner thread and must not wait for the outer close that it
            # is currently serving. Other callers wait for cleanup to finish.
            if threading.current_thread() is not self._thread:
                self._close_done.wait()
            return
        try:
            self.submit(close_owned)
        finally:
            try:
                self.shutdown()
            finally:
                self._close_done.set()

    def __getattr__(self, name: str) -> Any:
        # Only reached for names this proxy does not define itself. Private
        # names are refused so a lookup during __init__, before the queue and
        # thread exist, raises AttributeError instead of recursing forever.
        if name.startswith("_"):
            raise AttributeError(name)
        attribute = self.submit(lambda environment: getattr(environment, name))
        if not callable(attribute):
            return attribute

        def _call(*args: Any, **kwargs: Any) -> Any:
            return self.submit(lambda environment: getattr(environment, name)(*args, **kwargs))

        return _call
