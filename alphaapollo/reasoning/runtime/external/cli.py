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
import os
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome

__all__ = [
    "CancellableSession",
    "CliRun",
    "CliSettings",
    "finalize_outcome",
    "run_cli",
]

#: Enough stderr to diagnose a failure without pasting a whole log into a record.
_STDERR_LIMIT = 2000

#: How long a normally exited leader may leave its descendants holding pipes.
_DRAIN_TIMEOUT_S = 10.0

#: Whether this platform can observe a child's exit without reaping it. macOS
#: exposes P_PID and WNOWAIT but not waitid itself, so the call must be probed.
_HAS_WAITID = hasattr(os, "waitid")

#: How often the wait loop re-checks the cancellation signal and the deadline.
_POLL_INTERVAL_S = 0.1

#: Let bytes flushed immediately before a final group kill reach the reader.
_POST_KILL_DRAIN_TIMEOUT_S = 0.1


@dataclass(frozen=True, slots=True)
class CliSettings:
    """Validated settings shared by every CLI-backed session."""

    cli: str = "cli"
    timeout_s: float = 600.0
    # Never repr'd: a bridged pi session copies the whole process environment in
    # here, and a stray debug print would put the operator's keys in a log.
    env: Mapping[str, str] | None = field(default=None, repr=False)
    extra_args: Sequence[str] = ()
    #: Injected instead of spawning: same signature as :func:`_spawn`, so a test
    #: describes the outcome it wants rather than faking a CompletedProcess.
    runner: Callable[..., CliRun] | None = None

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
        object.__setattr__(self, "timeout_s", float(self.timeout_s))
        object.__setattr__(self, "env", dict(self.env) if self.env is not None else None)
        object.__setattr__(self, "extra_args", tuple(str(argument) for argument in self.extra_args))


@dataclass(frozen=True, slots=True)
class CliRun:
    """What one CLI invocation produced, including a timed-out partial stream."""

    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    #: A timed-out stream ended mid-record and that fragment was discarded.
    dropped_partial_record: bool = False
    #: The Runtime stopped this agent on purpose; see :class:`CancellableSession`.
    cancelled: bool = False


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

    ``cancel`` is the Runtime's stop signal.  An agent whose Environment has
    already terminated cannot affect the episode any more, but it can still bill
    the operator for every turn it keeps taking, so the Runtime arms this event
    and the process tree goes down the same way a timeout takes it down.  A
    cancelled run is reported as cancelled rather than as a timeout: the
    distinction is the difference between "the agent was too slow" and "there
    was nothing left for it to do".
    """

    spawn = settings.runner if settings.runner is not None else _spawn
    run = _invoke_spawn(
        spawn,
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
    )


def _invoke_spawn(
    spawn: Callable[..., CliRun],
    argv: list[str],
    *,
    prompt: str,
    workspace: Path,
    timeout_s: float,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None,
) -> CliRun:
    """Call a spawn function that may predate the ``cancel`` parameter.

    ``CliSettings.runner`` is a public injection point, so an existing double
    takes the original five arguments.  Checking for an armed signal is not
    enough: an Environment-backed session is always handed a stop Event, armed
    or not, so every such double would be called with an unexpected keyword and
    fail before the agent ever started.  Ask the callable what it accepts.
    """

    if cancel is None or not _accepts_cancel(spawn):
        return spawn(argv, prompt=prompt, workspace=workspace, timeout_s=timeout_s, env=env)
    return spawn(
        argv,
        prompt=prompt,
        workspace=workspace,
        timeout_s=timeout_s,
        env=env,
        cancel=cancel,
    )


def _accepts_cancel(spawn: Callable[..., CliRun]) -> bool:
    """Whether ``spawn`` takes a ``cancel`` keyword, or absorbs one via ``**kwargs``."""

    try:
        parameters = inspect.signature(spawn).parameters
    except (TypeError, ValueError):
        # A builtin or C-implemented callable exposes no signature. Assume the
        # older contract: a wrong guess here only loses early cancellation,
        # while the opposite guess breaks the run outright.
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    parameter = parameters.get("cancel")
    return parameter is not None and parameter.kind is not inspect.Parameter.POSITIONAL_ONLY


def _complete_records(stdout: str) -> tuple[str, bool]:
    """Split a killed stream into its whole lines and whether a fragment followed."""

    end = stdout.rfind("\n")
    if end == -1:
        return "", bool(stdout.strip())
    return stdout[: end + 1], bool(stdout[end + 1 :].strip())


def _spawn(
    argv: Sequence[str],
    *,
    prompt: str,
    workspace: Path,
    timeout_s: float,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None = None,
) -> CliRun:
    # The cancellable path writes bytes directly to non-blocking stdin. Encode
    # before spawning so a malformed prompt cannot leave a child waiting for an
    # input writer that failed during setup.
    encoded_prompt = prompt.encode() if cancel is not None else None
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
        # The blocking path decodes through this wrapper while the cancellable
        # path reads the raw descriptors, so the encoding is pinned here rather
        # than left to the locale. Without it the same agent bytes decode one
        # way on a UTF-8 host and another under LC_ALL=C, differing only by
        # whether a stop signal happened to be armed.
        encoding="utf-8",
        errors="replace",
        cwd=str(workspace),
        env=None if env is None else dict(env),
        start_new_session=True,
    )
    if cancel is None:
        try:
            stdout, stderr = process.communicate(prompt, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            stdout, stderr = _kill_and_drain(process)
            return CliRun(stdout, stderr, returncode=-1, timed_out=True)
        return CliRun(stdout, stderr, process.returncode, timed_out=False)

    # communicate() blocks until EOF on both pipes, and a descendant that
    # escaped the process group keeps them open after the agent is dead. Waiting
    # on it from a helper thread therefore strands that thread and its file
    # descriptors on every cancelled run -- closing the pipes from outside does
    # not reliably wake a blocked read. Pumping the pipes here instead keeps the
    # stop signal observable and leaves nothing behind to reclaim.
    assert encoded_prompt is not None
    stdout, stderr, returncode, cancelled, timed_out = _pump(
        process, encoded_prompt, timeout_s, cancel
    )
    return CliRun(
        stdout,
        stderr,
        returncode=returncode,
        timed_out=timed_out,
        cancelled=cancelled,
    )


def _pump(
    process: subprocess.Popen[str],
    prompt: bytes,
    timeout_s: float,
    cancel: threading.Event,
) -> tuple[str, str, int, bool, bool]:
    """Feed stdin and own the direct process and pipe lifecycles to completion.

    A direct process can close all three standard streams and keep running, or
    exit while a detached descendant keeps its output pipes open. Neither pipe
    state answers whether the direct process is alive. The direct process stays
    subject to cancellation and its wall deadline; once it exits (or is killed),
    its remaining pipe data gets a separate bounded drain.
    """

    deadline = time.monotonic() + timeout_s
    buffers: dict[int, bytearray] = {}
    stream_fds: dict[str, int] = {}
    selector = selectors.DefaultSelector()
    pending = prompt
    cancelled = False
    timed_out = False
    direct_exited = False
    group_signallable = True
    group_killed = False
    drain_deadline: float | None = None
    post_kill_deadline: float | None = None
    drain_incomplete = False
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
            # A pre-armed cancellation wins even when the direct child exits
            # before this loop first observes it. Keep sampling while draining,
            # too: same-group work is still part of the run and must not gain a
            # fresh grace period beyond either external stop condition.
            if not (cancelled or timed_out):
                if cancel.is_set():
                    cancelled = True
                elif now >= deadline:
                    timed_out = True

            if not direct_exited:
                direct_exited, group_signallable = _observe_process_exit(process)
            if direct_exited and not (cancelled or timed_out):
                if drain_deadline is None and post_kill_deadline is None:
                    drain_deadline = now + _DRAIN_TIMEOUT_S
                _unregister_and_close(selector, process.stdin)

            if (cancelled or timed_out) and not group_killed:
                if group_signallable:
                    _kill_process_group(process)
                group_killed = True
                drain_deadline = None
                post_kill_deadline = time.monotonic() + _POST_KILL_DRAIN_TIMEOUT_S
                _unregister_and_close(selector, process.stdin)

            # Killing does not discard bytes already buffered in a pipe. Keep
            # the selector alive for a short final drain so those bytes remain
            # part of the stopped run's record.
            now = time.monotonic()

            has_readers = _has_registered_readers(selector)
            if (cancelled or timed_out) and not has_readers:
                break
            if post_kill_deadline is not None:
                if now >= post_kill_deadline:
                    drain_incomplete = not direct_exited or has_readers
                    break
            elif direct_exited and not has_readers:
                break
            if drain_deadline is not None and now >= drain_deadline:
                if has_readers and not group_killed and group_signallable:
                    # A normal CLI exit can leave same-group background work
                    # holding its pipes open. The bounded drain is that work's
                    # opportunity to finish; after it expires, reclaim the
                    # process group just as a timeout would. Keep the leader a
                    # zombie until this point: its unrecycled PID is the safe
                    # identity of that group even on systems where getpgid()
                    # cannot inspect a zombie session leader.
                    _kill_process_group(process)
                    group_killed = True
                    drain_deadline = None
                    post_kill_deadline = time.monotonic() + _POST_KILL_DRAIN_TIMEOUT_S
                    continue
                drain_incomplete = not direct_exited or has_readers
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
                _read_some(selector, stream, buffers)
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
            returncode = process.wait(timeout=_POLL_INTERVAL_S)
        except subprocess.TimeoutExpired:
            returncode = None

    stdout = buffers.get(stream_fds.get("stdout", -1), bytearray()).decode(
        "utf-8", errors="replace"
    )
    stderr = buffers.get(stream_fds.get("stderr", -1), bytearray()).decode(
        "utf-8", errors="replace"
    )
    if drain_incomplete and not stderr:
        stderr = "partial stream unreadable: the process tree outlived its bounded drain"
    reported_returncode = -1 if cancelled or timed_out or returncode is None else returncode
    return stdout, stderr, reported_returncode, cancelled, timed_out


def _observe_process_exit(process: subprocess.Popen[str]) -> tuple[bool, bool]:
    """Observe direct-child exit, preferably without freeing its PID for reuse.

    ``Popen.poll()`` reaps an exited child. That is normally desirable, but not
    while descendants may still be using the child's numeric PID as their
    process-group ID: a later group kill could then target an unrelated process
    that reused the number. ``waitid(..., WNOWAIT)`` reports the exit while
    leaving the child waitable, which reserves the identity until all possible
    group signalling is finished.

    The second result is whether the caller may still signal the process group
    by the spawned PID. It is the caller's authorization to kill, not a claim
    that the kernel has reserved the identity: the two coincide wherever
    ``waitid`` exists, and the fallback below explains where they do not.
    """

    if process.returncode is not None:
        # Something outside this helper already reaped the leader, so its PID
        # may name an unrelated group by now and this run never observed the
        # exit itself. Refusing to signal is the only safe answer.
        return True, False
    if not _HAS_WAITID:
        # CPython does not build waitid on Apple platforms, and this helper is
        # reached on every cancellable run, so raising here would fail the whole
        # run rather than degrade. Checking the constants is not enough: macOS
        # defines os.P_PID and os.WNOWAIT while omitting the call itself.
        #
        # Authorize the kill in both states. While the process runs it holds its
        # own PID, so the group id cannot be recycled at all. Once poll() reaps
        # it the identity is released, but start_new_session=True made the group
        # id equal to the leader PID captured at spawn, so the kill still names
        # the group this run created; the residual risk is only the window
        # between exit and that kill. Withholding authorization instead would
        # not be conservative -- it would skip every group kill on this platform
        # and leave the agent tree running, which is the outcome cancellation
        # exists to prevent.
        return process.poll() is not None, True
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
    """Whether an output pipe is still registered, independent of process state."""

    return any(key.events & selectors.EVENT_READ for key in selector.get_map().values())


def _unregister_and_close(selector: selectors.BaseSelector, stream: Any) -> None:
    """Stop watching one process stream and release its local descriptor."""

    if stream is None:
        return
    with contextlib.suppress(Exception):
        selector.unregister(stream)
    with contextlib.suppress(Exception):
        stream.close()


def _write_some(selector: selectors.BaseSelector, stream: Any, pending: bytes) -> bytes:
    """Push what fits into stdin; close it once the prompt is delivered."""

    try:
        if pending:
            written = os.write(stream.fileno(), pending)
            pending = pending[written:]
        if not pending:
            _unregister_and_close(selector, stream)
    except OSError:  # BrokenPipeError is an OSError
        # The agent closed stdin, or died. Neither is our failure to report.
        _unregister_and_close(selector, stream)
        return b""
    return pending


def _read_some(
    selector: selectors.BaseSelector, stream: Any, buffers: dict[int, bytearray]
) -> bool:
    """Append one readable chunk; unregister the stream at EOF."""

    try:
        chunk = os.read(stream.fileno(), 65536)
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        selector.unregister(stream)
        return False
    if not chunk:
        selector.unregister(stream)
        return False
    buffers[stream.fileno()].extend(chunk)
    return True


def _kill_and_drain(process: subprocess.Popen[str]) -> tuple[str, str]:
    """Take the process group down and recover whatever it had already written."""

    _kill_process_group(process)
    try:
        # Bounded, because anything still holding the pipe after a group kill
        # would otherwise hang the batch rather than merely slow it.
        return process.communicate(timeout=_DRAIN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "", "partial stream unreadable: the process tree outlived its kill"


def _kill_process_group(process: subprocess.Popen[str]) -> None:
    """Kill the session created by :func:`_spawn`, even after its leader exits."""

    try:
        # start_new_session=True makes the direct child's PID its process-group
        # ID. Use that stable identity instead of asking the leader for it: a
        # prior poll() may already have reaped the leader while same-group
        # descendants are still alive.
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # The agent is already gone, or the group is not ours to signal; killing
        # the process we do own is the most that can still be done.
        process.kill()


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
    termination_reason = outcome.termination_reason
    if run.cancelled:
        # Deliberate: the Environment had already terminated, so nothing the
        # agent did after this point could change the episode. Recorded as its
        # own reason so a reader never mistakes a stop for a slow agent.
        termination_reason = "cancelled"
        metadata.update(cancelled_by_runtime=True, partial_stream=True)
        if run.dropped_partial_record:
            metadata["dropped_partial_record"] = True
        if run.stderr.strip():
            metadata["stderr"] = run.stderr[-_STDERR_LIMIT:]
    elif run.timed_out:
        termination_reason = "timeout"
        metadata.update(timeout_s=timeout_s, partial_stream=True)
        if run.dropped_partial_record:
            metadata["dropped_partial_record"] = True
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


class CancellableSession:
    """Accept the Runtime's stop signal and hand it to :func:`run_cli`.

    An external agent owns its own model loop, so AlphaApollo cannot cap the
    turns it takes. What AlphaApollo does own is the Environment, and once that
    has terminated the agent is spending money on an episode that is already
    decided. The Runtime arms the event; every CLI-backed session forwards it.

    Sessions that never receive one behave exactly as before.
    """

    _cancel: threading.Event | None = None

    def set_cancellation(self, event: threading.Event) -> None:
        if not isinstance(event, threading.Event):
            raise TypeError("cancellation must be a threading.Event")
        self._cancel = event

    @property
    def cancellation(self) -> threading.Event | None:
        return self._cancel
