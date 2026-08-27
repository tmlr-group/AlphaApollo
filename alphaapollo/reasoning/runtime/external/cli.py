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

import os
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

    ``CliSettings.runner`` is a public injection point, so an existing test
    double takes the original five arguments.  Passing ``cancel`` only when it
    is actually armed keeps every such double working unchanged.
    """

    if cancel is None:
        return spawn(argv, prompt=prompt, workspace=workspace, timeout_s=timeout_s, env=env)
    return spawn(
        argv,
        prompt=prompt,
        workspace=workspace,
        timeout_s=timeout_s,
        env=env,
        cancel=cancel,
    )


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

    # communicate() is the only safe way to feed stdin and read both pipes
    # without deadlocking, and it blocks. Waiting on it from a helper thread is
    # what lets the cancellation signal be observed while it runs.
    finished = threading.Event()
    transfer: dict[str, Any] = {}

    def _communicate() -> None:
        try:
            transfer["streams"] = process.communicate(prompt)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
            transfer["error"] = exc
        finally:
            finished.set()

    worker = threading.Thread(target=_communicate, name="alphaapollo-cli-io", daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout_s
    cancelled = False
    while not finished.wait(_POLL_INTERVAL_S):
        if cancel.is_set():
            cancelled = True
            break
        if time.monotonic() >= deadline:
            break
    if finished.is_set():
        error = transfer.get("error")
        if error is not None:
            raise error
        stdout, stderr = transfer["streams"]
        return CliRun(stdout, stderr, process.returncode, timed_out=False)
    stdout, stderr = _kill_and_drain(process, worker=worker, finished=finished, transfer=transfer)
    return CliRun(
        stdout,
        stderr,
        returncode=-1,
        timed_out=not cancelled,
        cancelled=cancelled,
    )


def _kill_and_drain(
    process: subprocess.Popen[str],
    *,
    worker: threading.Thread | None = None,
    finished: threading.Event | None = None,
    transfer: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Take the process group down and recover whatever it had already written."""

    _kill_process_group(process)
    if worker is None:
        try:
            # Bounded, because anything still holding the pipe after a group
            # kill would otherwise hang the batch rather than merely slow it.
            return process.communicate(timeout=_DRAIN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return "", "partial stream unreadable: the process tree outlived its kill"
    # The helper thread already owns both pipes; a second communicate() here
    # would race it. Let the kill end its read and collect what it captured.
    assert finished is not None and transfer is not None
    if not finished.wait(_DRAIN_TIMEOUT_S):
        return "", "partial stream unreadable: the process tree outlived its kill"
    streams = transfer.get("streams")
    if streams is None:
        return "", "partial stream unreadable: the agent process ended without readable pipes"
    return streams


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
