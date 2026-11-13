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

Print-mode sessions spawn one process per task, write the prompt to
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
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.external_agent_runtime import ExternalRunOutcome
from alphaapollo.reasoning.model_call_clock import (
    ModelCallClock,
    ModelCallStderrScanner,
    active_model_call_clock,
)

__all__ = [
    "CliRun",
    "CliSettings",
    "finalize_outcome",
    "host_cli_runner",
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


@dataclass(frozen=True, slots=True)
class CliSettings:
    """Validated settings shared by every CLI-backed session."""

    cli: str = "cli"
    #: None explicitly leaves the wall deadline to the caller's lifecycle.
    timeout_s: float | None = 600.0
    # Never repr'd: a bridged pi session copies the whole process environment in
    # here, and a stray debug print would put the operator's keys in a log.
    env: Mapping[str, str] | None = field(default=None, repr=False)
    extra_args: Sequence[str] = ()
    #: Injected instead of spawning: same signature as :func:`host_cli_runner`, so a test
    #: describes the outcome it wants rather than faking a CompletedProcess.
    runner: Callable[..., CliRun] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.cli, str) or not self.cli.strip():
            raise ValueError("cli must be a non-empty string")
        if self.timeout_s is not None and (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number or None")
        if self.env is not None and not isinstance(self.env, Mapping):
            raise TypeError("env must be a mapping")
        if isinstance(self.extra_args, (str, bytes)) or not isinstance(self.extra_args, Sequence):
            raise TypeError("extra_args must be a sequence of arguments")
        if self.runner is not None and not callable(self.runner):
            raise TypeError("runner must be callable when provided")
        if self.timeout_s is not None:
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
    )


def _invoke_runner(
    runner: Callable[..., CliRun],
    argv: list[str],
    *,
    prompt: str,
    workspace: Path,
    timeout_s: float | None,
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
    timeout_s: float | None,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None = None,
) -> CliRun:
    """Run a host CLI with an optional wall deadline and bounded cancellation."""

    if cancel is not None and cancel.is_set():
        return CliRun("", "", returncode=-1, timed_out=False, cancelled=True)
    # Model-call reports arrive on stderr while the process runs, so an active
    # clock needs the incremental pump rather than one blocking communicate().
    model_calls = active_model_call_clock()
    encoded_prompt = (
        prompt.encode("utf-8")
        if cancel is not None or timeout_s is None or model_calls is not None
        else None
    )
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
    )
    if cancel is None and timeout_s is not None and model_calls is None:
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
    stdout, stderr, returncode, cancelled, timed_out, stream_interrupted, cleanup_incomplete = (
        _pump(
            process,
            encoded_prompt,
            timeout_s,
            cancel if cancel is not None else threading.Event(),
            model_calls=model_calls,
        )
    )
    dropped_partial_record = False
    if stream_interrupted and not (cancelled or timed_out):
        stdout, dropped_partial_record = _complete_records(stdout)
    return CliRun(
        stdout,
        stderr,
        returncode=returncode,
        timed_out=timed_out,
        dropped_partial_record=dropped_partial_record,
        cancelled=cancelled,
        cleanup_incomplete=cleanup_incomplete,
    )


def _pump(
    process: subprocess.Popen[str],
    prompt: bytes,
    timeout_s: float | None,
    cancel: threading.Event,
    *,
    model_calls: ModelCallClock | None = None,
) -> tuple[str, str, int, bool, bool, bool, bool]:
    """Feed stdin and own the direct process and pipe lifecycles to completion.

    With ``model_calls``, stderr marker lines pause that clock, and this
    process's own deadline moves out by the time its model calls took. It
    never expires while a call is in flight.
    """

    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    scanner = None if model_calls is None else ModelCallStderrScanner(model_calls)
    excluded_at_start = 0.0 if model_calls is None else model_calls.excluded_s()

    def current_deadline() -> float | None:
        if deadline is None or model_calls is None:
            return deadline
        if model_calls.paused:
            return None
        return deadline + model_calls.excluded_s() - excluded_at_start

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
            if scanner is not None and "stderr" in stream_fds:
                scanner.scan(buffers[stream_fds["stderr"]])
            now = time.monotonic()
            effective_deadline = current_deadline()
            if not (cancelled or timed_out):
                if cancel.is_set():
                    cancelled = True
                elif effective_deadline is not None and now >= effective_deadline:
                    timed_out = True

            if (cancelled or timed_out) and not group_killed:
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
            if direct_exited and not (cancelled or timed_out):
                _unregister_and_close(selector, process.stdin)
                # A registered fd may only be waiting for buffered bytes/EOF,
                # or a descendant may still own its write end. Drain a bounded
                # ready snapshot before starting the normal cleanup window.
                _drain_ready_readers(selector, buffers)
                has_readers = _has_registered_readers(selector)
                if has_readers and drain_deadline is None and post_kill_deadline is None:
                    drain_deadline = now + _DRAIN_TIMEOUT_S

            now = time.monotonic()
            has_readers = _has_registered_readers(selector)
            if (cancelled or timed_out) and direct_exited and not has_readers:
                break
            if post_kill_deadline is not None:
                if now >= post_kill_deadline:
                    drain_incomplete = not direct_exited or has_readers
                    if drain_incomplete and not (cancelled or timed_out):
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
                if drain_incomplete and not (cancelled or timed_out):
                    stream_interrupted = True
                break

            wait_deadline = (
                post_kill_deadline
                if post_kill_deadline is not None
                else drain_deadline
                if drain_deadline is not None
                else effective_deadline
            )
            wait_s = (
                _POLL_INTERVAL_S
                if wait_deadline is None
                else min(_POLL_INTERVAL_S, max(0.0, wait_deadline - now))
            )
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
        if model_calls is not None:
            if scanner is not None and "stderr" in stream_fds:
                scanner.scan(buffers[stream_fds["stderr"]])
            # The process cannot finish a call it no longer runs; resume the owner.
            model_calls.end()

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
    if drain_incomplete:
        stderr = (
            f"{stderr.rstrip()}\n{_INCOMPLETE_CLEANUP_MESSAGE}"
            if stderr.strip()
            else _INCOMPLETE_CLEANUP_MESSAGE
        )
    reported_returncode = -1 if cancelled or timed_out or returncode is None else returncode
    return (
        stdout,
        stderr,
        reported_returncode,
        cancelled,
        timed_out,
        stream_interrupted,
        drain_incomplete,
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


def _drain_ready_readers(selector: selectors.BaseSelector, buffers: dict[int, bytearray]) -> None:
    """Consume bounded ready output as an optimization, never as a holder test."""

    for _ in range(_READY_DRAIN_PASSES):
        ready = [
            (key, events)
            for key, events in selector.select(timeout=0)
            if events & selectors.EVENT_READ
        ]
        if not ready:
            return
        registered_before = frozenset(selector.get_map())
        bytes_before = sum(len(buffer) for buffer in buffers.values())
        for key, _ in ready:
            _read_some(selector, key.fileobj, buffers)
        if (
            frozenset(selector.get_map()) == registered_before
            and sum(len(buffer) for buffer in buffers.values()) == bytes_before
        ):
            # A stale readiness edge produced EAGAIN. The main selector loop
            # will wait for the next real edge without spinning here.
            return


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
    selector: selectors.BaseSelector, stream: Any, buffers: dict[int, bytearray]
) -> None:
    try:
        chunk = os.read(stream.fileno(), 65536)
    except (BlockingIOError, InterruptedError):
        return
    except OSError:
        selector.unregister(stream)
        return
    if not chunk:
        selector.unregister(stream)
        return
    buffers[stream.fileno()].extend(chunk)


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
    timeout_s: float | None,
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
    if run.cancelled:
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
