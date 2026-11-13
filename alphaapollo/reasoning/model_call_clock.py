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

"""Exclude model-call time from a wall-clock budget.

A budget owner (the robotics controller) activates one :class:`ModelCallClock`
for the duration of an Episode. Whoever observes a model request calls
:meth:`ModelCallClock.begin` when it is dispatched and :meth:`ModelCallClock.end`
when its response is complete; the clock pauses the owner's deadline while any
call is in flight, so queueing, prefill and decoding at a shared model server do
not consume the Episode budget. Two reporting paths exist:

* in-process runtimes wrap each generation in :func:`model_call`;
* agent subprocesses write ``ALPHAAPOLLO_MODEL_CALL:begin`` / ``...:end`` lines
  to stderr, which the external-agent CLI runner applies with
  :class:`ModelCallStderrScanner`. Any CLI agent can opt in this way.

The active clock is process-wide rather than context-local because the
deadline it pauses is a process-wide real-time timer and the observing agent
may run on a different thread than the owner.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

__all__ = [
    "MODEL_CALL_STDERR_PREFIX",
    "ModelCallClock",
    "ModelCallStderrScanner",
    "activate_model_call_clock",
    "active_model_call_clock",
    "model_call",
]

#: An agent subprocess writes ``<prefix>begin`` / ``<prefix>end`` lines to stderr.
MODEL_CALL_STDERR_PREFIX = "ALPHAAPOLLO_MODEL_CALL:"


class ModelCallClock:
    """Track paused intervals and notify the budget owner on each transition.

    Calls nest: overlapping calls pause the owner once, and it resumes only when
    the last one ends, so excluded time is the union of in-flight intervals. An
    ``end`` without an open call is ignored. Callbacks run under the clock's
    lock so a pause and its resume cannot interleave.
    """

    def __init__(
        self,
        *,
        on_pause: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._on_pause = on_pause
        self._on_resume = on_resume
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._paused_at: float | None = None
        self._open = 0
        self._excluded_s = 0.0
        self._calls = 0

    def begin(self) -> None:
        with self._lock:
            self._calls += 1
            self._open += 1
            if self._open > 1:
                return
            self._paused_at = self._monotonic()
            if self._on_pause is not None:
                self._on_pause()

    def end(self) -> None:
        with self._lock:
            if self._open == 0:
                return
            self._open -= 1
            if self._open:
                return
            self._resume()

    def end_all(self) -> None:
        """Close every open call; used when the reporters can no longer do so."""

        with self._lock:
            if self._open:
                self._open = 0
                self._resume()

    def _resume(self) -> None:
        assert self._paused_at is not None
        self._excluded_s += max(0.0, self._monotonic() - self._paused_at)
        self._paused_at = None
        if self._on_resume is not None:
            self._on_resume()

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused_at is not None

    @property
    def calls(self) -> int:
        with self._lock:
            return self._calls

    def excluded_s(self) -> float:
        """Completed paused time plus the in-flight interval, if any."""

        with self._lock:
            ongoing = 0.0
            if self._paused_at is not None:
                ongoing = max(0.0, self._monotonic() - self._paused_at)
            return self._excluded_s + ongoing


_ACTIVE: ModelCallClock | None = None
_ACTIVE_LOCK = threading.Lock()


@contextmanager
def activate_model_call_clock(clock: ModelCallClock) -> Iterator[ModelCallClock]:
    """Make ``clock`` the process-wide sink for model-call reports."""

    global _ACTIVE
    if not isinstance(clock, ModelCallClock):
        raise TypeError("clock must be a ModelCallClock")
    with _ACTIVE_LOCK:
        if _ACTIVE is not None:
            raise RuntimeError("a model-call clock is already active in this process")
        _ACTIVE = clock
    try:
        yield clock
    finally:
        # A crashed agent can leave a call open; never leave the owner paused.
        clock.end_all()
        with _ACTIVE_LOCK:
            _ACTIVE = None


def active_model_call_clock() -> ModelCallClock | None:
    with _ACTIVE_LOCK:
        return _ACTIVE


@contextmanager
def model_call() -> Iterator[None]:
    """Bracket one in-process model call on the active clock, if any."""

    clock = active_model_call_clock()
    if clock is None:
        yield
        return
    clock.begin()
    try:
        yield
    finally:
        clock.end()


class ModelCallStderrScanner:
    """Apply marker lines from a growing stderr buffer to a clock.

    The scanner remembers how far it has read, so callers may hand it the same
    buffer after every read. Only complete lines are interpreted.
    """

    def __init__(self, clock: ModelCallClock) -> None:
        self._clock = clock
        self._offset = 0
        self._open = 0
        self._prefix = MODEL_CALL_STDERR_PREFIX.encode()

    def scan(self, buffer: bytes | bytearray) -> None:
        end = buffer.rfind(b"\n")
        if end < self._offset:
            return
        for line in bytes(buffer[self._offset : end]).split(b"\n"):
            if not line.startswith(self._prefix):
                continue
            event = line[len(self._prefix) :].strip()
            if event == b"begin":
                self._open += 1
                self._clock.begin()
            elif event == b"end" and self._open:
                self._open -= 1
                self._clock.end()
        self._offset = end + 1

    def close(self) -> None:
        """End the calls this stream opened; its process cannot finish them."""

        while self._open:
            self._open -= 1
            self._clock.end()
