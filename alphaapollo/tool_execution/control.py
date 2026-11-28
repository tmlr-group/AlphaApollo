"""Cooperative dispatch control, separate from observational progress callbacks."""

import contextlib
import math
import os
import threading
import time
from collections.abc import Iterator
from contextvars import ContextVar

from alphaapollo.tool_execution.sandbox.base import CancellationToken

# A DAG role holds this owner/resource for its entire Native invocation.
held_role_resource = ContextVar("apollo_held_role_resource", default=None)


class StopRequested(RuntimeError):
    """No further dispatch is allowed; remote computation may still be active."""


class RunControl(CancellationToken):
    def __init__(self, *, timeout_s=None):
        super().__init__()
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        self.deadline = None if timeout_s is None else time.monotonic() + timeout_s
        self.cleanup_errors = []
        self.cleanup_unknown = []

    def check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("Workflow deadline expired; further dispatch disabled.")
        if self.cancelled:
            raise StopRequested("Stop requested; further generation and tool dispatch disabled.")

    def remaining_seconds(self):
        """Bound the next owned operation by the same absolute run deadline."""
        self.check()
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    def continuation_messages(self):
        """Trusted application continuation; None preserves ordinary execution."""
        return None

    def history_messages(self):
        """Committed conversation prefix; the runtime appends its new user input."""
        return None

    def history_answer_only(self):
        """Explicitly restrict a history answer to one generation and no tools."""
        return False

    def prepare_messages(self, messages, tools, sampling, **options):
        """Optional bounded context assembly before request identity is computed."""
        self.check()
        return messages

    def commit_turn(self, turn, messages):
        """Optional durable boundary. Failure must prevent another dispatch."""

    def validate_action(self, action):
        """Application restrictions can narrow, never expand, tool policy."""
        self.check()


# Process-wide interrupt for runs on worker threads. A signal reaches only the
# main thread; agents running on pool threads would otherwise keep their model
# calls going while the pool waits for them.
#
# ``interrupt_process_runs`` may run inside a signal handler while the main
# thread holds one of these locks, so it takes none: it sets a plain flag and
# writes one byte to a self-pipe. A daemon thread, started outside handlers by
# the first registered listener, performs the fan-out with ordinary locks.
_process_interrupt = threading.Event()
_interrupt_requested = False
_stop_listeners: set[threading.Event] = set()
_stop_listeners_lock = threading.Lock()
_fanout_lock = threading.Lock()
_fanout_wakeup: int | None = None


def _fan_out_interrupt() -> None:
    # Check the request and snapshot listeners under the lock that
    # clear_process_interrupt also takes: a fan-out that lost a race with a
    # clear must not cancel a run registered after it.
    with _stop_listeners_lock:
        if not _interrupt_requested:
            return
        _process_interrupt.set()
        for listener in tuple(_stop_listeners):
            listener.set()


def _fan_out_loop(read_fd: int) -> None:
    while True:
        try:
            if not os.read(read_fd, 64):
                return
        except InterruptedError:
            continue
        except OSError:
            return
        if _interrupt_requested:
            _fan_out_interrupt()


def _ensure_fan_out_thread() -> None:
    """Start the fan-out thread once; never called from a signal handler."""

    global _fanout_wakeup
    if _fanout_wakeup is not None:
        return
    with _fanout_lock:
        if _fanout_wakeup is not None:
            return
        read_fd, write_fd = os.pipe()
        os.set_blocking(write_fd, False)
        thread = threading.Thread(
            target=_fan_out_loop,
            args=(read_fd,),
            name="alphaapollo-interrupt-fan-out",
            daemon=True,
        )
        thread.start()
        _fanout_wakeup = write_fd


def interrupt_process_runs() -> None:
    """Cancel every registered run and refuse new ones until cleared.

    Async-signal-safe: takes no lock, so a signal handler may call it while the
    interrupted thread holds any lock. Registered runs are cancelled by the
    fan-out thread shortly afterwards.
    """

    global _interrupt_requested
    _interrupt_requested = True
    wakeup = _fanout_wakeup
    if wakeup is not None:
        try:
            os.write(wakeup, b"!")
        except OSError:
            # A full pipe already holds a pending wakeup.
            pass


def clear_process_interrupt() -> None:
    """Accept runs again. Takes the listener lock; never call from a signal handler."""

    global _interrupt_requested
    with _stop_listeners_lock:
        _interrupt_requested = False
        _process_interrupt.clear()


def process_interrupted() -> bool:
    return _interrupt_requested or _process_interrupt.is_set()


@contextlib.contextmanager
def process_stop_listener(event: threading.Event) -> Iterator[None]:
    """Set ``event`` when the process is interrupted while it is registered."""

    _ensure_fan_out_thread()
    with _stop_listeners_lock:
        _stop_listeners.add(event)
    try:
        if process_interrupted():
            event.set()
        yield
    finally:
        with _stop_listeners_lock:
            _stop_listeners.discard(event)


@contextlib.contextmanager
def interrupted_runs() -> Iterator[None]:
    """Interrupt registered runs while the caller waits for its workers to unwind."""

    try:
        # Inside the try: a second Ctrl-C here must still reach the clear,
        # or the process would refuse every later run.
        interrupt_process_runs()
        # Outside a signal handler the fan-out can run synchronously.
        _fan_out_interrupt()
        yield
    finally:
        clear_process_interrupt()


def shutdown_pool_on_interrupt(pool) -> None:
    """Drop queued work, stop running agents, and wait for the workers to unwind."""

    pool.shutdown(wait=False, cancel_futures=True)
    with interrupted_runs():
        pool.shutdown(wait=True)
