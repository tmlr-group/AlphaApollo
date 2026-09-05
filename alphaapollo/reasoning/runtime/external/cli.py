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

"""The part of driving an agent CLI that is identical for every agent.

All three shipped sessions spawn one process per task, write the prompt to
stdin, read a JSONL stream from stdout, and have to turn a timeout or a
non-zero exit into an honest outcome.  Only two things actually differ: the
argument vector, and how the stream is parsed.  Everything else lives here so a
fourth agent adds those two things and nothing else.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import queue
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome

__all__ = [
    "CliProcessLaunchCancelled",
    "CliRun",
    "CliRunner",
    "CliSettings",
    "ManagedCliProcess",
    "finalize_outcome",
    "host_cli_runner",
    "open_cli_process",
    "run_cli",
]

#: Enough stderr to diagnose a failure without pasting a whole log into a record.
_STDERR_LIMIT = 2000

#: How long a normally exited leader may leave descendants holding its pipes.
_DRAIN_TIMEOUT_S = 10.0

#: macOS exposes waitid constants but does not implement the call itself.
_HAS_WAITID = hasattr(os, "waitid")

#: How often the host runner re-checks cancellation and the wall deadline.
_POLL_INTERVAL_S = 0.1

#: Let bytes flushed immediately before a final group kill reach the reader.
_POST_KILL_DRAIN_TIMEOUT_S = 0.1

#: Bound the final wait that reaps the direct child after its process group dies.
_PROCESS_REAP_TIMEOUT_S = 1.0

_INCOMPLETE_CLEANUP_MESSAGE = "process tree outlived its bounded pipe drain or direct-child reap"

_READY_DRAIN_PASSES = 16

_DEFAULT_MAX_PROCESS_OUTPUT_BYTES = 64 * 1024 * 1024

#: JSONL protocols must not turn a newline bomb into millions of Python objects.
_MAX_QUEUED_PROCESS_RECORDS = 4096

#: A single protocol record is independently bounded even when the whole-process
#: allowance is larger. Large binary values belong on a task socket, not JSONL.
_MAX_PROCESS_RECORD_BYTES = 8 * 1024 * 1024

_PROCESS_STREAM_CLOSED = object()


class CliProcessLaunchCancelled(RuntimeError):
    """An interactive process was cancelled before a child could be created."""


class ManagedCliProcess:
    """Own one bidirectional CLI process and its complete process group.

    Long-lived protocols such as JSON-RPC cannot use :func:`run_cli`, whose
    contract writes all of stdin before reading the result. This session keeps
    the same process-group, deadline, cancellation, bounded-output, and cleanup
    rules while exposing the smallest interactive surface: write one line and
    read one line. Protocol parsing remains with the agent adapter.

    The process and its stream threads are private on purpose. Callers cannot
    signal or reap the child themselves, so ``cli.py`` remains the sole owner of
    external process termination.
    """

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        *,
        timeout_s: float,
        cancel: threading.Event | None,
        max_output_bytes: int,
        cleanup_callbacks: Sequence[Callable[[], None]] = (),
    ) -> None:
        self._process = process
        self._cancel = cancel
        self._deadline = time.monotonic() + timeout_s
        self._max_output_bytes = max_output_bytes
        self._lines: queue.Queue[bytes | object] = queue.Queue(maxsize=_MAX_QUEUED_PROCESS_RECORDS)
        self._stderr = bytearray()
        self._output_bytes = 0
        self._state_lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._reap_lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._reaped = threading.Event()
        self._closed = False
        self._stdout_closed = False
        self._stderr_closed = False
        self._leader_exited = False
        self._group_signallable = True
        self._returncode: int | None = None
        self._termination_reason: str | None = None
        self._cleanup_incomplete = False
        self._cleanup_callbacks = tuple(cleanup_callbacks)
        self._cleanup_callbacks_lock = threading.Lock()
        self._cleanup_callbacks_closed = False
        self._stdout_thread = threading.Thread(
            target=self._read_stdout,
            name="alphaapollo-external-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            name="alphaapollo-external-stderr",
            daemon=True,
        )
        self._watchdog_thread = threading.Thread(
            target=self._watch,
            name="alphaapollo-external-watchdog",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()
        self._watchdog_thread.start()

    @property
    def returncode(self) -> int | None:
        """The direct child's exit status, if it has exited."""

        with self._state_lock:
            return self._returncode

    @property
    def termination_reason(self) -> str | None:
        """The first process-level reason that forced termination."""

        with self._state_lock:
            return self._termination_reason

    @property
    def stderr(self) -> str:
        """Return the retained tail of stderr without exposing an unbounded log."""

        with self._state_lock:
            return bytes(self._stderr[-_STDERR_LIMIT:]).decode("utf-8", errors="replace")

    @property
    def cleanup_incomplete(self) -> bool:
        with self._state_lock:
            return self._cleanup_incomplete

    def write_line(self, line: str) -> None:
        """Write one UTF-8 line to the child, rejecting writes after shutdown."""

        if not isinstance(line, str):
            raise TypeError("interactive CLI lines must be strings")
        payload = line.encode("utf-8") + b"\n"
        with self._stdin_lock:
            if self._closed or self._stop_requested.is_set() or self.returncode is not None:
                raise RuntimeError("interactive CLI process is not accepting input")
            stream = self._process.stdin
            if stream is None or stream.closed:
                raise RuntimeError("interactive CLI stdin is unavailable")
            try:
                stream.write(payload)
                stream.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError("interactive CLI stdin closed while writing") from exc

    def read_line(self, *, timeout_s: float | None = None) -> str | None:
        """Read one complete stdout line, or ``None`` after clean EOF.

        ``timeout_s`` bounds this wait but does not replace the process-wide
        deadline. A caller timeout is an operation failure and leaves the owned
        process running; the protocol adapter decides whether to continue or
        close the session.
        """

        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or timeout_s <= 0
        ):
            raise ValueError("interactive CLI read timeout_s must be a positive number")
        wait_deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        while True:
            if self.termination_reason == "output_limited":
                raise RuntimeError(
                    f"interactive CLI output exceeded max_output_bytes={self._max_output_bytes}"
                )
            remaining_process = self._deadline - time.monotonic()
            if remaining_process <= 0:
                self._request_stop("timeout")
            if wait_deadline is None:
                wait_s = _POLL_INTERVAL_S
            else:
                remaining_wait = wait_deadline - time.monotonic()
                if remaining_wait <= 0:
                    raise TimeoutError("interactive CLI stdout read timed out")
                wait_s = min(_POLL_INTERVAL_S, remaining_wait)
            try:
                item = self._lines.get(timeout=wait_s)
            except queue.Empty:
                reason = self.termination_reason
                if reason == "output_limited":
                    raise RuntimeError(
                        f"interactive CLI output exceeded max_output_bytes={self._max_output_bytes}"
                    ) from None
                if self._stdout_closed:
                    return None
                continue
            if item is _PROCESS_STREAM_CLOSED:
                if self.termination_reason == "output_limited":
                    raise RuntimeError(
                        f"interactive CLI output exceeded max_output_bytes={self._max_output_bytes}"
                    )
                return None
            assert isinstance(item, bytes)
            return item.decode("utf-8", errors="replace")

    def wait(self, *, timeout_s: float | None = None) -> int:
        """Wait for owned process-group cleanup and return the direct child status."""

        if not self._reaped.wait(timeout=timeout_s):
            raise TimeoutError("interactive CLI process did not exit in time")
        with self._state_lock:
            returncode = self._returncode
        if returncode is None:  # pragma: no cover - guarded by the reaped Event
            raise RuntimeError("interactive CLI process was reaped without an exit status")
        return returncode

    def close(self) -> None:
        """Idempotently reclaim the process group and every local stream."""

        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            leader_exited, group_signallable = self._observe_leader()
            if not leader_exited:
                self._request_stop("closed")
            else:
                # Keep the unreaped leader as the process-group capability until
                # all same-group descendants are revoked. Pipe EOF is not proof
                # that a descendant did not redirect its stdio.
                if group_signallable:
                    self._revoke_process_group()
                self._close_stdin()
            self._reap_process(timeout_s=_PROCESS_REAP_TIMEOUT_S)
            for stream in (self._process.stdout, self._process.stderr):
                _close_stream(stream)
            for thread in (self._stdout_thread, self._stderr_thread):
                thread.join(timeout=_PROCESS_REAP_TIMEOUT_S)
                if thread.is_alive():
                    with self._state_lock:
                        self._cleanup_incomplete = True
            self._stop_requested.set()
            if threading.current_thread() is not self._watchdog_thread:
                self._watchdog_thread.join(timeout=_PROCESS_REAP_TIMEOUT_S)
                if self._watchdog_thread.is_alive():
                    with self._state_lock:
                        self._cleanup_incomplete = True
            self._close_callbacks_once()

    def __enter__(self) -> ManagedCliProcess:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False

    def _read_stdout(self) -> None:
        stream = self._process.stdout
        if stream is None:
            self._mark_stdout_closed()
            return
        pending = bytearray()
        try:
            while not self._stop_requested.is_set():
                chunk = os.read(stream.fileno(), 65536)
                if not chunk:
                    break
                if not self._record_output(chunk):
                    break
                pending.extend(chunk)
                consumed = 0
                while True:
                    newline = pending.find(b"\n", consumed)
                    if newline < 0:
                        break
                    line = bytes(pending[consumed:newline])
                    consumed = newline + 1
                    if not self._queue_line(line):
                        return
                if consumed:
                    del pending[:consumed]
                if len(pending) > min(
                    self._max_output_bytes,
                    _MAX_PROCESS_RECORD_BYTES,
                ):
                    self._request_stop("output_limited")
                    return
            if pending and self.termination_reason not in {"cancelled", "timeout", "closed"}:
                # A cleanly exited process that truncated JSON must be observable
                # to the protocol parser rather than silently discarded.
                self._queue_line(bytes(pending))
        except (OSError, ValueError):
            # close() may interrupt a blocking reader; the process verdict is
            # retained separately and is more useful than a stream exception.
            pass
        finally:
            self._mark_stdout_closed()

    def _read_stderr(self) -> None:
        stream = self._process.stderr
        if stream is None:
            with self._state_lock:
                self._stderr_closed = True
            return
        try:
            while not self._stop_requested.is_set():
                chunk = os.read(stream.fileno(), 65536)
                if not chunk:
                    break
                if not self._record_output(chunk, stderr=True):
                    break
        except (OSError, ValueError):
            pass
        finally:
            with self._state_lock:
                self._stderr_closed = True

    def _record_output(self, chunk: bytes, *, stderr: bool = False) -> bool:
        with self._state_lock:
            self._output_bytes += len(chunk)
            if stderr:
                self._stderr.extend(chunk)
                if len(self._stderr) > _STDERR_LIMIT:
                    del self._stderr[:-_STDERR_LIMIT]
            exceeded = self._output_bytes > self._max_output_bytes
        if exceeded:
            self._request_stop("output_limited")
            return False
        return True

    def _mark_stdout_closed(self) -> None:
        with self._state_lock:
            if self._stdout_closed:
                return
            self._stdout_closed = True
        with contextlib.suppress(queue.Full):
            self._lines.put_nowait(_PROCESS_STREAM_CLOSED)

    def _queue_line(self, line: bytes) -> bool:
        if len(line) > min(self._max_output_bytes, _MAX_PROCESS_RECORD_BYTES):
            self._request_stop("output_limited")
            return False
        try:
            self._lines.put_nowait(line)
        except queue.Full:
            self._request_stop("output_limited")
            return False
        return True

    def _watch(self) -> None:
        post_kill_deadline: float | None = None
        group_killed = False
        while not self._stop_requested.wait(_POLL_INTERVAL_S):
            if self._cancel is not None and self._cancel.is_set():
                self._request_stop("cancelled")
                break
            if time.monotonic() >= self._deadline:
                self._request_stop("timeout")
                break
            leader_exited, group_signallable = self._observe_leader()
            if not leader_exited:
                continue
            # WNOWAIT keeps the leader PID reserved. Revoke the complete group
            # before reaping even if a descendant redirected all inherited
            # streams and would otherwise be invisible here.
            if group_signallable and not group_killed:
                self._revoke_process_group()
                group_killed = True
                post_kill_deadline = time.monotonic() + _POST_KILL_DRAIN_TIMEOUT_S
            if self._streams_closed():
                break
            now = time.monotonic()
            if not group_signallable:
                with self._state_lock:
                    self._cleanup_incomplete = True
                break
            assert post_kill_deadline is not None
            if now >= post_kill_deadline:
                with self._state_lock:
                    self._cleanup_incomplete = True
                break
        self._reap_process(timeout_s=_PROCESS_REAP_TIMEOUT_S)

    def _request_stop(self, reason: str) -> None:
        with self._state_lock:
            if self._termination_reason is None:
                self._termination_reason = reason
        # Revoke the group before publishing the stop event. The watchdog owns
        # reaping and wakes on that event; publishing first would let it reap
        # the leader (and release the PGID capability) in this scheduling gap.
        # This also stays ahead of _stdin_lock, which a blocked writer may hold.
        self._revoke_process_group()
        self._stop_requested.set()
        self._close_stdin()

    def _observe_leader(self) -> tuple[bool, bool]:
        with self._state_lock:
            if self._leader_exited:
                return True, self._group_signallable
        # poll() on platforms without WNOWAIT can reap. Serialize every such
        # observation with group revocation and wait() so no thread can act on
        # a numeric PGID after another thread has released the leader PID.
        with self._reap_lock:
            with self._state_lock:
                if self._leader_exited:
                    return True, self._group_signallable
            exited, group_signallable = _observe_process_exit(self._process)
            if exited:
                with self._state_lock:
                    self._leader_exited = True
                    self._group_signallable = group_signallable
            return exited, group_signallable

    def _streams_closed(self) -> bool:
        with self._state_lock:
            return self._stdout_closed and self._stderr_closed

    def _close_stdin(self) -> None:
        with self._stdin_lock:
            _close_stream(self._process.stdin)

    def _revoke_process_group(self) -> bool:
        """Signal the invocation while its unreaped leader still reserves the PGID."""

        with self._reap_lock:
            if self._reaped.is_set() or self._process.returncode is not None:
                return False
            return _kill_process_group(self._process)

    def _reap_process(self, *, timeout_s: float) -> None:
        if self._reaped.is_set():
            return
        with self._reap_lock:
            if self._reaped.is_set():
                return
            try:
                returncode = self._process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                with self._state_lock:
                    self._cleanup_incomplete = True
                return
            with self._state_lock:
                self._leader_exited = True
                self._group_signallable = False
                self._returncode = returncode
            self._close_callbacks_once()
            self._reaped.set()

    def _close_callbacks_once(self) -> None:
        with self._cleanup_callbacks_lock:
            if self._cleanup_callbacks_closed:
                return
            self._cleanup_callbacks_closed = True
            callbacks = self._cleanup_callbacks
            self._cleanup_callbacks = ()
        for callback in callbacks:
            try:
                callback()
            except BaseException:  # noqa: BLE001 - cleanup failures remain observable
                with self._state_lock:
                    self._cleanup_incomplete = True


def open_cli_process(
    argv: Sequence[str],
    *,
    workspace: Path,
    timeout_s: float,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None = None,
    max_output_bytes: int = _DEFAULT_MAX_PROCESS_OUTPUT_BYTES,
    pass_fds: Sequence[int] = (),
    cleanup_callbacks: Sequence[Callable[[], None]] = (),
) -> ManagedCliProcess:
    """Start one line-oriented bidirectional CLI under shared lifecycle ownership."""

    command = _validate_process_invocation(
        argv,
        workspace=workspace,
        timeout_s=timeout_s,
        env=env,
        cancel=cancel,
        max_output_bytes=max_output_bytes,
        pass_fds=pass_fds,
    )
    if isinstance(cleanup_callbacks, (str, bytes)) or not isinstance(cleanup_callbacks, Sequence):
        raise TypeError("CLI cleanup_callbacks must be a sequence")
    callbacks = tuple(cleanup_callbacks)
    if any(not callable(callback) for callback in callbacks):
        raise TypeError("CLI cleanup_callbacks entries must be callable")
    if cancel is not None and cancel.is_set():
        raise CliProcessLaunchCancelled("interactive CLI process was cancelled before launch")
    try:
        process = subprocess.Popen(  # noqa: S603 - validated argv, no shell
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(workspace),
            env=None if env is None else dict(env),
            start_new_session=True,
            pass_fds=tuple(pass_fds),
        )
    except OSError as exc:
        raise RuntimeError("interactive CLI process could not start") from exc
    return ManagedCliProcess(
        process,
        timeout_s=float(timeout_s),
        cancel=cancel,
        max_output_bytes=max_output_bytes,
        cleanup_callbacks=callbacks,
    )


def _validate_process_invocation(
    argv: Sequence[str],
    *,
    workspace: Path,
    timeout_s: float,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None,
    max_output_bytes: int,
    pass_fds: Sequence[int],
) -> tuple[str, ...]:
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or not argv:
        raise TypeError("interactive CLI argv must be a non-empty sequence")
    command = tuple(argv)
    if any(not isinstance(argument, str) for argument in command):
        raise TypeError("interactive CLI argv must contain strings")
    if not command[0]:
        raise ValueError("interactive CLI executable must be a non-empty string")
    if not isinstance(workspace, Path):
        raise TypeError("interactive CLI workspace must be a Path")
    if not workspace.is_dir():
        raise ValueError("interactive CLI workspace must be an existing directory")
    resolved = workspace.resolve()
    if resolved == Path(resolved.anchor):
        raise ValueError("filesystem root cannot be used as an interactive CLI workspace")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(float(timeout_s))
        or timeout_s <= 0
    ):
        raise ValueError("interactive CLI timeout_s must be a positive number")
    if env is not None:
        if not isinstance(env, Mapping):
            raise TypeError("interactive CLI env must be a mapping")
        if any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in env.items()
        ):
            raise TypeError("interactive CLI env must map strings to strings")
    if cancel is not None and not isinstance(cancel, threading.Event):
        raise TypeError("interactive CLI cancel must be a threading.Event")
    if (
        isinstance(max_output_bytes, bool)
        or not isinstance(max_output_bytes, int)
        or max_output_bytes <= 0
    ):
        raise ValueError("interactive CLI max_output_bytes must be a positive integer")
    _validate_pass_fds(pass_fds)
    return command


def _validate_pass_fds(pass_fds: Sequence[int]) -> tuple[int, ...]:
    if isinstance(pass_fds, (str, bytes)) or not isinstance(pass_fds, Sequence):
        raise TypeError("CLI pass_fds must be a sequence of file descriptors")
    normalized = tuple(pass_fds)
    if any(isinstance(fd, bool) or not isinstance(fd, int) or fd < 0 for fd in normalized):
        raise ValueError("CLI pass_fds must contain non-negative integers")
    if len(set(normalized)) != len(normalized):
        raise ValueError("CLI pass_fds must be unique")
    return normalized


def _close_stream(stream: Any) -> None:
    if stream is None:
        return
    with contextlib.suppress(Exception):
        stream.close()


@dataclass(frozen=True, slots=True)
class CliRun:
    """What one CLI invocation produced, including an interrupted partial stream."""

    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    #: Cleanup interrupted a stream mid-record and that fragment was discarded.
    dropped_partial_record: bool = False
    #: The caller deliberately stopped the process before its timeout.
    cancelled: bool = False
    #: Pipe drain or direct-child reap exceeded its cleanup bound.
    cleanup_incomplete: bool = False
    #: Combined stdout/stderr crossed the configured hard capture limit.
    output_limited: bool = False


class CliRunner(Protocol):
    """Minimum contract for a host or isolated CLI launcher.

    Implementations may additionally accept the optional ``cancel`` keyword;
    :func:`run_cli` discovers and forwards that capability without excluding
    existing five-argument runners from this public seam.
    """

    def __call__(
        self,
        argv: Sequence[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: Mapping[str, str] | None,
    ) -> CliRun: ...


@dataclass(frozen=True, slots=True)
class CliSettings:
    """Validated settings shared by every CLI-backed session."""

    cli: str = "cli"
    timeout_s: float = 600.0
    # Never repr'd: a bridged pi session copies the whole process environment in
    # here, and a stray debug print would put the operator's keys in a log.
    env: Mapping[str, str] | None = field(default=None, repr=False)
    extra_args: Sequence[str] = ()
    #: Injected instead of spawning: same signature as :func:`host_cli_runner`, so a test
    #: describes the outcome it wants rather than faking a CompletedProcess.
    runner: CliRunner | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.cli, str) or not self.cli.strip():
            raise ValueError("cli must be a non-empty string")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a positive number")
        if self.env is not None and not isinstance(self.env, Mapping):
            raise TypeError("env must be a mapping")
        if isinstance(self.extra_args, (str, bytes)) or not isinstance(self.extra_args, Sequence):
            raise TypeError("extra_args must be a sequence of arguments")
        if self.runner is not None and not callable(self.runner):
            raise TypeError("runner must be callable when provided")
        object.__setattr__(self, "timeout_s", float(self.timeout_s))
        object.__setattr__(self, "env", dict(self.env) if self.env is not None else None)
        object.__setattr__(self, "extra_args", tuple(str(argument) for argument in self.extra_args))


def run_cli(
    argv: Sequence[str],
    *,
    prompt: str,
    workspace: Path,
    settings: CliSettings,
    cancel: threading.Event | None = None,
) -> CliRun:
    """Run one agent CLI with the prompt on stdin and never raise on timeout.

    A timeout is an outcome, not an exception: the partial stream is the only
    record of what the agent did before it was cut off, so it is preserved.
    ``cancel`` is forwarded only to runners that declare the optional keyword;
    older injected runners keep their original call contract.
    """

    runner = settings.runner if settings.runner is not None else host_cli_runner
    run = _invoke_runner(
        runner,
        list(argv),
        prompt=prompt,
        workspace=workspace,
        timeout_s=settings.timeout_s,
        env=settings.env,
        cancel=cancel,
    )
    if not (run.timed_out or run.cancelled):
        return run
    # SIGKILL lands wherever the CLI's stdout buffer happened to be, so the last
    # line of a killed stream is routinely half a JSON record. Every parser here
    # rejects a malformed line, and the Runtime is fail-fast, so keeping that
    # fragment turns one slow task into a whole batch aborting on a defect the
    # kill created. Only the complete records are an account of what the agent
    # did; the fragment is reported, not parsed. A malformed line in a stream
    # that ran to completion is still an error.
    stdout, dropped = _complete_records(run.stdout)
    return CliRun(
        stdout,
        run.stderr,
        run.returncode,
        timed_out=run.timed_out,
        dropped_partial_record=dropped,
        cancelled=run.cancelled,
        cleanup_incomplete=run.cleanup_incomplete,
        output_limited=run.output_limited,
    )


def _invoke_runner(
    runner: Callable[..., CliRun],
    argv: list[str],
    *,
    prompt: str,
    workspace: Path,
    timeout_s: float,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None,
) -> CliRun:
    """Invoke a runner without breaking the original five-argument test seam."""

    if cancel is None or not _accepts_cancel(runner):
        return runner(argv, prompt=prompt, workspace=workspace, timeout_s=timeout_s, env=env)
    return runner(
        argv,
        prompt=prompt,
        workspace=workspace,
        timeout_s=timeout_s,
        env=env,
        cancel=cancel,
    )


def _accepts_cancel(runner: Callable[..., CliRun]) -> bool:
    """Whether ``runner`` accepts ``cancel`` directly or through ``**kwargs``."""

    try:
        parameters = inspect.signature(runner).parameters
    except (TypeError, ValueError):
        # Some builtins expose no signature. Treat them as legacy runners: omitting
        # one optional capability is safer than breaking their established call.
        return False
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return True
    cancel = parameters.get("cancel")
    return cancel is not None and cancel.kind is not inspect.Parameter.POSITIONAL_ONLY


def _complete_records(stdout: str) -> tuple[str, bool]:
    """Split a killed stream into its whole lines and whether a fragment followed."""

    end = stdout.rfind("\n")
    if end == -1:
        return "", bool(stdout.strip())
    return stdout[: end + 1], bool(stdout[end + 1 :].strip())


def host_cli_runner(
    argv: Sequence[str],
    *,
    prompt: str,
    workspace: Path,
    timeout_s: float,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None = None,
    max_output_bytes: int | None = None,
    pass_fds: Sequence[int] = (),
) -> CliRun:
    """Run an agent CLI directly on the host with bounded timeout and cancellation."""

    if max_output_bytes is not None and (
        isinstance(max_output_bytes, bool)
        or not isinstance(max_output_bytes, int)
        or max_output_bytes <= 0
    ):
        raise ValueError("max_output_bytes must be a positive integer when provided")
    inherited_fds = _validate_pass_fds(pass_fds)
    if cancel is not None and cancel.is_set():
        return CliRun("", "", returncode=-1, timed_out=False, cancelled=True)
    encoded_prompt = prompt.encode("utf-8") if cancel is not None or max_output_bytes else None
    # start_new_session puts the agent and everything it spawns into one process
    # group, so a timeout takes the whole tree down. Killing only the agent would
    # orphan the shell commands and MCP servers it was in the middle of running,
    # which is how a batch evaluation ends up flaky rather than slow.
    process = subprocess.Popen(
        list(argv),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(workspace),
        env=None if env is None else dict(env),
        start_new_session=True,
        pass_fds=inherited_fds,
    )
    if cancel is None and max_output_bytes is None:
        try:
            stdout, stderr = process.communicate(prompt, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            stdout, stderr, cleanup_incomplete = _kill_and_drain(process)
            return CliRun(
                stdout,
                stderr,
                returncode=-1,
                timed_out=True,
                cleanup_incomplete=cleanup_incomplete,
            )
        return CliRun(stdout, stderr, process.returncode, timed_out=False)

    # A detached descendant can keep inherited pipes open after the direct
    # process is dead. Pumping the descriptors on this thread keeps cancellation
    # observable and lets us close every local descriptor on the bounded exit.
    assert encoded_prompt is not None
    stop = cancel if cancel is not None else threading.Event()
    (
        stdout,
        stderr,
        returncode,
        cancelled,
        timed_out,
        stream_interrupted,
        cleanup_incomplete,
        output_limited,
    ) = _pump(
        process,
        encoded_prompt,
        timeout_s,
        stop,
        max_output_bytes=max_output_bytes,
    )
    dropped_partial_record = False
    if stream_interrupted and not (cancelled or timed_out or output_limited):
        stdout, dropped_partial_record = _complete_records(stdout)
    return CliRun(
        stdout,
        stderr,
        returncode=returncode,
        timed_out=timed_out,
        dropped_partial_record=dropped_partial_record,
        cancelled=cancelled,
        cleanup_incomplete=cleanup_incomplete,
        output_limited=output_limited,
    )


def _pump(
    process: subprocess.Popen[str],
    prompt: bytes,
    timeout_s: float,
    cancel: threading.Event,
    *,
    max_output_bytes: int | None = None,
) -> tuple[str, str, int, bool, bool, bool, bool, bool]:
    """Feed stdin and own the direct process and pipe lifecycles to completion."""

    deadline = time.monotonic() + timeout_s
    buffers: dict[int, bytearray] = {}
    stream_fds: dict[str, int] = {}
    selector = selectors.DefaultSelector()
    pending = prompt
    cancelled = False
    timed_out = False
    output_limited = False
    direct_exited = False
    group_signallable = True
    group_killed = False
    drain_deadline: float | None = None
    post_kill_deadline: float | None = None
    drain_incomplete = False
    stream_interrupted = False
    streams = [
        stream for stream in (process.stdin, process.stdout, process.stderr) if stream is not None
    ]
    try:
        for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
            if stream is not None:
                os.set_blocking(stream.fileno(), False)
                buffers[stream.fileno()] = bytearray()
                stream_fds[name] = stream.fileno()
                selector.register(stream, selectors.EVENT_READ)
        if process.stdin is not None:
            os.set_blocking(process.stdin.fileno(), False)
            selector.register(process.stdin, selectors.EVENT_WRITE)

        while True:
            now = time.monotonic()
            if not (cancelled or timed_out or output_limited):
                if cancel.is_set():
                    cancelled = True
                elif now >= deadline:
                    timed_out = True

            if (cancelled or timed_out or output_limited) and not group_killed:
                # Signal before any no-waitid poll can reap the leader and make
                # its process-group ID recyclable.
                if group_signallable:
                    _kill_process_group(process)
                group_killed = True
                drain_deadline = None
                post_kill_deadline = time.monotonic() + _POST_KILL_DRAIN_TIMEOUT_S
                _unregister_and_close(selector, process.stdin)

            if not direct_exited:
                direct_exited, group_signallable = _observe_process_exit(process)
            if direct_exited and not (cancelled or timed_out or output_limited):
                _unregister_and_close(selector, process.stdin)
                # A registered fd may only be waiting for buffered bytes/EOF,
                # or a descendant may still own its write end. Capture the
                # bounded ready snapshot, then revoke the whole group while the
                # unreaped leader still makes its PGID a safe capability.
                output_limited = _drain_ready_readers(
                    selector,
                    buffers,
                    max_output_bytes=max_output_bytes,
                )
                has_readers = _has_registered_readers(selector)
                if group_signallable and not group_killed:
                    _kill_process_group(process)
                    group_killed = True
                    stream_interrupted = has_readers
                    drain_deadline = None
                    if has_readers:
                        post_kill_deadline = now + _POST_KILL_DRAIN_TIMEOUT_S
                elif has_readers and drain_deadline is None and post_kill_deadline is None:
                    # Platforms without WNOWAIT cannot safely signal after
                    # observing exit. Bound their visible pipe-holder drain and
                    # report incomplete cleanup rather than using a recycled id.
                    drain_deadline = now + _DRAIN_TIMEOUT_S

            now = time.monotonic()
            has_readers = _has_registered_readers(selector)
            if (cancelled or timed_out or output_limited) and direct_exited and not has_readers:
                break
            if post_kill_deadline is not None:
                if now >= post_kill_deadline:
                    drain_incomplete = not direct_exited or has_readers
                    if drain_incomplete and not (cancelled or timed_out or output_limited):
                        stream_interrupted = True
                    break
            elif direct_exited and not has_readers:
                break
            if drain_deadline is not None and now >= drain_deadline:
                if has_readers and not group_killed and group_signallable:
                    # WNOWAIT still reserves the leader PID, so same-group
                    # descendants may safely be reclaimed after this drain.
                    _kill_process_group(process)
                    group_killed = True
                    stream_interrupted = True
                    drain_deadline = None
                    post_kill_deadline = time.monotonic() + _POST_KILL_DRAIN_TIMEOUT_S
                    continue
                drain_incomplete = not direct_exited or has_readers
                if drain_incomplete and not (cancelled or timed_out or output_limited):
                    stream_interrupted = True
                break

            wait_deadline = (
                post_kill_deadline
                if post_kill_deadline is not None
                else drain_deadline
                if drain_deadline is not None
                else deadline
            )
            wait_s = min(_POLL_INTERVAL_S, max(0.0, wait_deadline - now))
            if not selector.get_map():
                if drain_deadline is None:
                    cancel.wait(wait_s)
                else:
                    time.sleep(wait_s)
                continue

            for key, _ in selector.select(timeout=wait_s):
                stream = key.fileobj
                if key.events & selectors.EVENT_WRITE:
                    pending = _write_some(selector, stream, pending)
                    continue
                newly_limited = _read_some(
                    selector,
                    stream,
                    buffers,
                    max_output_bytes=max_output_bytes,
                )
                if newly_limited:
                    output_limited = True
                    break
    except BaseException:
        if group_signallable and not group_killed:
            with contextlib.suppress(Exception):
                _kill_process_group(process)
        with contextlib.suppress(Exception):
            process.wait(timeout=_DRAIN_TIMEOUT_S)
        raise
    finally:
        selector.close()
        for stream in streams:
            with contextlib.suppress(Exception):
                stream.close()

    if not direct_exited:
        direct_exited, _ = _observe_process_exit(process)
    if direct_exited:
        returncode: int | None = process.wait()
    else:
        try:
            returncode = process.wait(timeout=_PROCESS_REAP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            returncode = None
            drain_incomplete = True

    stdout = buffers.get(stream_fds.get("stdout", -1), bytearray()).decode(
        "utf-8", errors="replace"
    )
    stderr = buffers.get(stream_fds.get("stderr", -1), bytearray()).decode(
        "utf-8", errors="replace"
    )
    if output_limited:
        stdout = ""
        stderr = f"external agent output exceeded max_output_bytes={max_output_bytes}"
    if drain_incomplete:
        stderr = (
            f"{stderr.rstrip()}\n{_INCOMPLETE_CLEANUP_MESSAGE}"
            if stderr.strip()
            else _INCOMPLETE_CLEANUP_MESSAGE
        )
    reported_returncode = (
        -1 if cancelled or timed_out or output_limited or returncode is None else returncode
    )
    return (
        stdout,
        stderr,
        reported_returncode,
        cancelled,
        timed_out,
        stream_interrupted,
        drain_incomplete,
        output_limited,
    )


def _observe_process_exit(process: subprocess.Popen[str]) -> tuple[bool, bool]:
    """Observe direct-child exit and whether its spawned group may be signalled."""

    if process.returncode is not None:
        # Something outside this helper already reaped the leader, so its PID
        # may now identify an unrelated process group.
        return True, False
    if not _HAS_WAITID:
        # poll() releases an exited leader PID. Once that happens, never signal
        # its numeric PGID: it may already identify an unrelated process group.
        exited = process.poll() is not None
        return exited, not exited
    while True:
        try:
            result = os.waitid(
                os.P_PID,
                process.pid,
                os.WEXITED | os.WNOHANG | os.WNOWAIT,
            )
        except InterruptedError:
            continue
        except ChildProcessError:
            return True, False
        return result is not None, True


def _has_registered_readers(selector: selectors.BaseSelector) -> bool:
    return any(key.events & selectors.EVENT_READ for key in selector.get_map().values())


def _drain_ready_readers(
    selector: selectors.BaseSelector,
    buffers: dict[int, bytearray],
    *,
    max_output_bytes: int | None,
) -> bool:
    """Consume bounded ready output as an optimization, never as a holder test."""

    for _ in range(_READY_DRAIN_PASSES):
        ready = [
            (key, events)
            for key, events in selector.select(timeout=0)
            if events & selectors.EVENT_READ
        ]
        if not ready:
            return False
        registered_before = frozenset(selector.get_map())
        bytes_before = sum(len(buffer) for buffer in buffers.values())
        for key, _ in ready:
            if _read_some(
                selector,
                key.fileobj,
                buffers,
                max_output_bytes=max_output_bytes,
            ):
                return True
        if (
            frozenset(selector.get_map()) == registered_before
            and sum(len(buffer) for buffer in buffers.values()) == bytes_before
        ):
            # A stale readiness edge produced EAGAIN. The main selector loop
            # will wait for the next real edge without spinning here.
            return False
    return False


def _unregister_and_close(selector: selectors.BaseSelector, stream: Any) -> None:
    if stream is None:
        return
    with contextlib.suppress(Exception):
        selector.unregister(stream)
    with contextlib.suppress(Exception):
        stream.close()


def _write_some(selector: selectors.BaseSelector, stream: Any, pending: bytes) -> bytes:
    try:
        if pending:
            written = os.write(stream.fileno(), pending)
            pending = pending[written:]
        if not pending:
            _unregister_and_close(selector, stream)
    except (BlockingIOError, InterruptedError):
        # Readiness may be stale by the time the write executes. Keep the bytes
        # and let the selector report the next writable edge instead of
        # truncating a large prompt.
        return pending
    except OSError:
        _unregister_and_close(selector, stream)
        return b""
    return pending


def _read_some(
    selector: selectors.BaseSelector,
    stream: Any,
    buffers: dict[int, bytearray],
    *,
    max_output_bytes: int | None,
) -> bool:
    captured = sum(map(len, buffers.values()))
    remaining = None if max_output_bytes is None else max_output_bytes - captured
    # Read one byte beyond the remaining allowance so an exact-limit stream is
    # distinguishable from a stream that attempted to exceed it, without ever
    # retaining more than the configured number of bytes.
    read_size = 65536 if remaining is None else max(1, min(65536, remaining + 1))
    try:
        chunk = os.read(stream.fileno(), read_size)
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        selector.unregister(stream)
        return False
    if not chunk:
        selector.unregister(stream)
        return False
    if remaining is not None and len(chunk) > remaining:
        if remaining > 0:
            buffers[stream.fileno()].extend(chunk[:remaining])
        return True
    buffers[stream.fileno()].extend(chunk)
    return False


def _kill_and_drain(process: subprocess.Popen[str]) -> tuple[str, str, bool]:
    _kill_process_group(process)
    try:
        # Bounded, because anything still holding the pipe after a group kill
        # would otherwise hang the batch rather than merely slow it.
        stdout, stderr = process.communicate(timeout=_DRAIN_TIMEOUT_S)
        return stdout, stderr, False
    except subprocess.TimeoutExpired:
        return "", "partial stream unreadable: the process tree outlived its kill", True


def _kill_process_group(process: subprocess.Popen[str]) -> bool:
    if process.returncode is not None:
        # A caller already reaped the leader, so this numeric PGID is no longer
        # a safe capability even if killpg would happen to find a group there.
        return False
    try:
        # start_new_session=True makes the direct child's PID its process-group
        # ID. The unreaped leader keeps that identity reserved for this run.
        os.killpg(process.pid, signal.SIGKILL)
        return True
    except (ProcessLookupError, PermissionError):
        # The agent is already gone, or the group is not ours to signal; killing
        # the direct process is the most that can still be done. Once poll() has
        # reaped it, do not send another signal through a recyclable PID.
        if process.returncode is not None:
            return False
        try:
            process.kill()
        except ProcessLookupError:
            return False
        return True


def finalize_outcome(
    outcome: ExternalRunOutcome,
    run: CliRun,
    *,
    timeout_s: float,
    extra: Mapping[str, Any] | None = None,
) -> ExternalRunOutcome:
    """Apply the process-level verdict on top of what the stream claimed.

    A timeout or a non-zero exit is authoritative even when the stream looked
    complete, because a CLI can print a well-formed final record and still fail.
    """

    metadata = dict(outcome.provider_metadata)
    metadata.update(extra or {})
    if run.dropped_partial_record:
        metadata.update(partial_stream=True, dropped_partial_record=True)
    if run.cleanup_incomplete:
        metadata["cleanup_incomplete"] = True
        if run.stderr.strip():
            metadata["stderr"] = run.stderr[-_STDERR_LIMIT:]
    termination_reason = outcome.termination_reason
    if run.output_limited:
        termination_reason = "external_error"
        metadata.update(output_limited=True, stderr=run.stderr[-_STDERR_LIMIT:])
    elif run.cancelled:
        termination_reason = "cancelled"
        metadata.update(cancelled_by_runtime=True, partial_stream=True)
        if run.stderr.strip():
            metadata["stderr"] = run.stderr[-_STDERR_LIMIT:]
    elif run.timed_out:
        termination_reason = "timeout"
        metadata.update(timeout_s=timeout_s, partial_stream=True)
        if run.stderr.strip():
            # Carries the drain diagnostic when the tree outlived its own kill,
            # which nothing else in the outcome would show.
            metadata["stderr"] = run.stderr[-_STDERR_LIMIT:]
    elif run.returncode != 0:
        termination_reason = "external_error"
        metadata.update(returncode=run.returncode, stderr=run.stderr[-_STDERR_LIMIT:])
    return ExternalRunOutcome(
        final_text=outcome.final_text,
        events=outcome.events,
        termination_reason=termination_reason,
        usage=outcome.usage,
        provider_metadata=metadata,
    )
