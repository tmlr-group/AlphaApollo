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

import inspect
import os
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
    "CliRun",
    "CliRunner",
    "CliSettings",
    "finalize_outcome",
    "host_cli_runner",
    "run_cli",
]

#: Enough stderr to diagnose a failure without pasting a whole log into a record.
_STDERR_LIMIT = 2000

#: How long to wait for the pipes after killing the group, before giving up.
_DRAIN_TIMEOUT_S = 10.0

#: How often a cancellable host invocation re-checks its stop signal.
_CANCEL_POLL_INTERVAL_S = 0.1


@dataclass(frozen=True, slots=True)
class CliRun:
    """What one CLI invocation produced, including an interrupted partial stream."""

    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    #: A timed-out or cancelled stream ended mid-record and that fragment was discarded.
    dropped_partial_record: bool = False
    #: The caller deliberately stopped the process before its timeout.
    cancelled: bool = False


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
) -> CliRun:
    """Run an agent CLI directly on the host with bounded timeout and cancellation."""

    if cancel is not None and cancel.is_set():
        return CliRun("", "", returncode=-1, timed_out=False, cancelled=True)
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

    deadline = time.monotonic() + timeout_s
    input_text: str | None = prompt
    while True:
        if cancel.is_set():
            stdout, stderr = _kill_and_drain(process)
            return CliRun(stdout, stderr, returncode=-1, timed_out=False, cancelled=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            stdout, stderr = _kill_and_drain(process)
            return CliRun(stdout, stderr, returncode=-1, timed_out=True)
        try:
            stdout, stderr = process.communicate(
                input_text,
                timeout=min(_CANCEL_POLL_INTERVAL_S, remaining),
            )
        except subprocess.TimeoutExpired:
            # communicate() retains its pipe state after a timeout; subsequent
            # calls resume collection but must not submit stdin a second time.
            input_text = None
            continue
        return CliRun(stdout, stderr, process.returncode, timed_out=False)


def _kill_and_drain(process: subprocess.Popen[str]) -> tuple[str, str]:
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
