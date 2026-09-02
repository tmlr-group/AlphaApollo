#!/usr/bin/env python3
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

"""Bounded process supervisor for one reviewed Codex app-server session."""

from __future__ import annotations

import argparse
import contextlib
import os
import select
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

_READY_BYTE = b"R"
_DEFAULT_READY_TIMEOUT_MS = 10_000
_DEFAULT_CLEANUP_TIMEOUT_MS = 2_000
_RELAY_FAILURE = 70


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alphaapollo-codex-supervisor")
    parser.add_argument("--relay", required=True)
    parser.add_argument("--relay-mode", choices=("responses",), required=True)
    parser.add_argument("--relay-descriptor", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--listen", required=True)
    parser.add_argument("--max-request-bytes", required=True, type=_positive_int)
    parser.add_argument("--timeout-ms", required=True, type=_positive_int)
    parser.add_argument("--ready-timeout-ms", type=_positive_int, default=_DEFAULT_READY_TIMEOUT_MS)
    parser.add_argument(
        "--cleanup-timeout-ms", type=_positive_int, default=_DEFAULT_CLEANUP_TIMEOUT_MS
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def _observed_returncode(process: subprocess.Popen[bytes]) -> int | None:
    """Observe a direct child without reaping its process-group leader."""

    if process.returncode is not None:
        return process.returncode
    try:
        result = os.waitid(
            os.P_PID,
            process.pid,
            os.WEXITED | os.WNOHANG | os.WNOWAIT,
        )
    except (AttributeError, NotImplementedError) as exc:
        raise RuntimeError("release supervisor requires Linux waitid WNOWAIT") from exc
    if result is None:
        return None
    if result.si_code == os.CLD_EXITED:
        return result.si_status
    if result.si_code in {os.CLD_KILLED, os.CLD_DUMPED}:
        return -result.si_status
    raise RuntimeError(f"unexpected waitid result for supervised process {process.pid}")


def _kill_group(process: subprocess.Popen[bytes] | None, signum: int) -> None:
    # Never poll here: poll() reaps an exited leader and releases its PGID while
    # same-group descendants may still be alive. Every child starts a new
    # session, so the unreaped direct-child PID remains the group capability.
    if process is None or process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signum)


def _group_has_live_descendants(process: subprocess.Popen[bytes]) -> bool:
    """Read the private PID namespace and ignore only exited zombie members."""

    try:
        with os.scandir("/proc") as iterator:
            entries = tuple(iterator)
    except OSError as exc:
        raise RuntimeError("release supervisor could not inspect its PID namespace") from exc
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == process.pid:
            continue
        try:
            record = Path(entry.path, "stat").read_bytes()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError("release supervisor could not inspect a process group") from exc
        closing = record.rfind(b")")
        fields = record[closing + 1 :].split() if closing >= 0 else []
        if len(fields) < 3:
            raise RuntimeError("release supervisor received malformed process metadata")
        try:
            process_group = int(fields[2])
        except ValueError as exc:
            raise RuntimeError("release supervisor received malformed process metadata") from exc
        if process_group == process.pid and fields[0] != b"Z":
            return True
    return False


def _group_stopped(process: subprocess.Popen[bytes]) -> bool:
    return _observed_returncode(process) is not None and not _group_has_live_descendants(process)


def _wait_for_group_stop(process: subprocess.Popen[bytes], deadline: float) -> bool:
    while time.monotonic() < deadline:
        if _group_stopped(process):
            return True
        time.sleep(0.02)
    return _group_stopped(process)


def _stop_and_reap(
    process: subprocess.Popen[bytes] | None,
    *,
    timeout_s: float,
    first_signal: int = signal.SIGTERM,
) -> None:
    if process is None:
        return
    if process.returncode is not None:
        return
    _kill_group(process, first_signal)
    deadline = time.monotonic() + timeout_s
    # A transient /proc observation error must not prevent the hard group kill.
    with contextlib.suppress(RuntimeError):
        _wait_for_group_stop(process, deadline)
    # Seal the still-reserved process group even after an apparently clean
    # stop. This closes the final scan/exit race before wait() releases the PGID.
    _kill_group(process, signal.SIGKILL)
    kill_deadline = time.monotonic() + timeout_s
    if not _wait_for_group_stop(process, kill_deadline):
        raise RuntimeError(f"supervised process group {process.pid} survived SIGKILL")
    try:
        process.wait(timeout=max(min(timeout_s, 1.0), 0.1))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"supervised process {process.pid} did not reap after SIGKILL") from exc


def _stop_children(
    codex: subprocess.Popen[bytes] | None,
    relay: subprocess.Popen[bytes] | None,
    *,
    timeout_s: float,
) -> None:
    """Attempt both cleanups and report the first failure only after both."""

    first_error: Exception | None = None
    for process in (codex, relay):
        try:
            _stop_and_reap(process, timeout_s=timeout_s)
        except Exception as exc:  # noqa: PERF203 - both children must be attempted
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _await_ready(
    read_fd: int,
    relay: subprocess.Popen[bytes],
    *,
    timeout_s: float,
    stop_requested: Callable[[], bool],
) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        if stop_requested():
            raise InterruptedError("Responses relay readiness was cancelled")
        relay_status = _observed_returncode(relay)
        if relay_status is not None:
            raise RuntimeError(f"Responses relay exited before readiness ({relay_status})")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Responses relay readiness timed out")
        readable, _, _ = select.select([read_fd], [], [], min(remaining, 0.1))
        if not readable:
            continue
        value = os.read(read_fd, 2)
        if value != _READY_BYTE:
            raise RuntimeError("Responses relay emitted an invalid readiness record")
        return


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise SystemExit("supervised Codex command is required after --")
    ready_read, ready_write = os.pipe2(os.O_CLOEXEC)
    relay: subprocess.Popen[bytes] | None = None
    codex: subprocess.Popen[bytes] | None = None
    stop_signal: int | None = None

    def request_stop(signum: int, _frame: object) -> None:
        nonlocal stop_signal
        if stop_signal is None:
            stop_signal = signum
        _kill_group(codex, signum)
        _kill_group(relay, signum)

    previous_handlers: dict[int, object] = {}
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        previous_handlers[signum] = signal.signal(signum, request_stop)
    cleanup_timeout_s = args.cleanup_timeout_ms / 1000.0
    try:
        if stop_signal is not None:
            return 128 + stop_signal
        relay_argv = [
            args.relay,
            "responses",
            "--descriptor",
            args.relay_descriptor,
            "--episode-id",
            args.episode_id,
            "--listen",
            args.listen,
            "--max-request-bytes",
            str(args.max_request_bytes),
            "--timeout-ms",
            str(args.timeout_ms),
            "--ready-fd",
            str(ready_write),
        ]
        relay = subprocess.Popen(
            relay_argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=None,
            close_fds=True,
            pass_fds=(ready_write,),
            start_new_session=True,
        )
        if stop_signal is not None:
            return 128 + stop_signal
        os.close(ready_write)
        ready_write = -1
        _await_ready(
            ready_read,
            relay,
            timeout_s=args.ready_timeout_ms / 1000.0,
            stop_requested=lambda: stop_signal is not None,
        )
        os.close(ready_read)
        ready_read = -1
        if stop_signal is not None:
            return 128 + stop_signal
        codex = subprocess.Popen(
            command,
            stdin=None,
            stdout=None,
            stderr=None,
            close_fds=True,
            start_new_session=True,
        )
        while True:
            codex_status = _observed_returncode(codex)
            relay_status = _observed_returncode(relay)
            if stop_signal is not None:
                return 128 + stop_signal
            if codex_status is not None:
                return codex_status
            if relay_status is not None:
                return _RELAY_FAILURE
            time.sleep(0.02)
    except BaseException:
        if stop_signal is not None:
            return 128 + stop_signal
        raise
    finally:
        if ready_read >= 0:
            with contextlib.suppress(OSError):
                os.close(ready_read)
        if ready_write >= 0:
            with contextlib.suppress(OSError):
                os.close(ready_write)
        try:
            _stop_children(codex, relay, timeout_s=cleanup_timeout_s)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
