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

#: How long to wait for the pipes after killing the group, before giving up.
_DRAIN_TIMEOUT_S = 10.0

#: How often the wait loop re-checks the cancellation signal and the deadline.
_POLL_INTERVAL_S = 0.1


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
    stdout, stderr, cancelled, timed_out = _pump(process, prompt, timeout_s, cancel)
    if not (cancelled or timed_out):
        process.wait()
        return CliRun(stdout, stderr, process.returncode, timed_out=False)
    _kill_process_group(process)
    try:
        process.wait(timeout=_DRAIN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        stderr = stderr or "partial stream unreadable: the process tree outlived its kill"
    return CliRun(
        stdout,
        stderr,
        returncode=-1,
        timed_out=timed_out,
        cancelled=cancelled,
    )


def _pump(
    process: subprocess.Popen[str],
    prompt: str,
    timeout_s: float,
    cancel: threading.Event,
) -> tuple[str, str, bool, bool]:
    """Feed stdin and drain both pipes until EOF, the deadline, or the stop.

    Returns whatever was read either way: a stopped agent's partial stream is
    the only record of what it did before it was stopped.
    """

    deadline = time.monotonic() + timeout_s
    buffers: dict[int, bytearray] = {}
    selector = selectors.DefaultSelector()
    pending = prompt.encode()
    cancelled = False
    timed_out = False
    try:
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                os.set_blocking(stream.fileno(), False)
                buffers[stream.fileno()] = bytearray()
                selector.register(stream, selectors.EVENT_READ)
        if process.stdin is not None:
            os.set_blocking(process.stdin.fileno(), False)
            selector.register(process.stdin, selectors.EVENT_WRITE)
        while selector.get_map():
            if cancel.is_set():
                cancelled = True
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            for key, _ in selector.select(timeout=_POLL_INTERVAL_S):
                stream = key.fileobj
                if key.events & selectors.EVENT_WRITE:
                    pending = _write_some(selector, stream, pending)
                    continue
                if not _read_some(selector, stream, buffers):
                    continue
    finally:
        selector.close()

    def _decode(stream: Any) -> str:
        if stream is None:
            return ""
        return buffers.get(stream.fileno(), bytearray()).decode("utf-8", errors="replace")

    return _decode(process.stdout), _decode(process.stderr), cancelled, timed_out


def _write_some(selector: selectors.BaseSelector, stream: Any, pending: bytes) -> bytes:
    """Push what fits into stdin; close it once the prompt is delivered."""

    try:
        if pending:
            written = os.write(stream.fileno(), pending)
            pending = pending[written:]
        if not pending:
            selector.unregister(stream)
            stream.close()
    except (BrokenPipeError, OSError):
        # The agent closed stdin, or died. Neither is our failure to report.
        with contextlib.suppress(Exception):
            selector.unregister(stream)
        with contextlib.suppress(Exception):
            stream.close()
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
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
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

    __slots__ = ()

    _cancel: threading.Event | None = None

    def set_cancellation(self, event: threading.Event) -> None:
        if not isinstance(event, threading.Event):
            raise TypeError("cancellation must be a threading.Event")
        self._cancel = event

    @property
    def cancellation(self) -> threading.Event | None:
        return self._cancel
