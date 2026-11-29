# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Contract tests for the shared external-agent CLI runner seam."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.agents.external import cli as cli_module
from alphaapollo.reasoning.agents.external.cli import (
    CliRun,
    CliSettings,
    finalize_outcome,
    host_cli_runner,
    run_cli,
)
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalRunOutcome


def test_run_cli_keeps_the_legacy_runner_signature_when_cancel_is_supplied(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def legacy_runner(
        argv: list[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: dict[str, str] | None,
    ) -> CliRun:
        calls.append(
            {
                "argv": argv,
                "prompt": prompt,
                "workspace": workspace,
                "timeout_s": timeout_s,
                "env": env,
            }
        )
        return CliRun("done\n", "", 0, timed_out=False)

    result = run_cli(
        ["agent", "--json"],
        prompt="solve",
        workspace=tmp_path,
        settings=CliSettings(timeout_s=3, env={"KEY": "value"}, runner=legacy_runner),
        cancel=threading.Event(),
    )

    assert result.stdout == "done\n"
    assert calls == [
        {
            "argv": ["agent", "--json"],
            "prompt": "solve",
            "workspace": tmp_path,
            "timeout_s": 3.0,
            "env": {"KEY": "value"},
        }
    ]


def test_run_cli_forwards_cancel_to_a_capable_runner_and_trims_its_partial_record(
    tmp_path: Path,
) -> None:
    stop = threading.Event()
    stop.set()
    received: list[threading.Event | None] = []

    def cancellable_runner(
        argv: list[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: dict[str, str] | None,
        cancel: threading.Event | None = None,
    ) -> CliRun:
        del argv, prompt, workspace, timeout_s, env
        received.append(cancel)
        return CliRun('{"complete":true}\n{"partial"', "", -1, timed_out=False, cancelled=True)

    result = run_cli(
        ["agent"],
        prompt="solve",
        workspace=tmp_path,
        settings=CliSettings(runner=cancellable_runner),
        cancel=stop,
    )

    assert received == [stop]
    assert result.stdout == '{"complete":true}\n'
    assert result.cancelled is True
    assert result.timed_out is False
    assert result.dropped_partial_record is True


def test_host_runner_returns_cancelled_without_spawning_when_signal_is_pre_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_spawn(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a pre-cancelled invocation must not spawn")

    monkeypatch.setattr(cli_module.subprocess, "Popen", unexpected_spawn)
    stop = threading.Event()
    stop.set()

    result = host_cli_runner(
        ["agent"],
        prompt="solve",
        workspace=tmp_path,
        timeout_s=1,
        env=None,
        cancel=stop,
    )

    assert result == CliRun("", "", -1, timed_out=False, cancelled=True)


@pytest.mark.parametrize("wall_timeout", [30, None])
def test_host_runner_kills_an_in_flight_process_when_cancel_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wall_timeout: float | None
) -> None:
    monkeypatch.setattr(cli_module, "_HAS_WAITID", False)
    stop = threading.Event()
    ready_file = tmp_path / "agent-ready"
    spawned: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        process = real_popen(*args, **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(cli_module.subprocess, "Popen", recording_popen)
    stopper = threading.Thread(target=_cancel_when_file_exists, args=(ready_file, stop))
    stopper.start()

    try:
        result = host_cli_runner(
            [
                sys.executable,
                "-u",
                "-c",
                (
                    "import pathlib,sys,time; "
                    "print('complete', flush=True); "
                    "pathlib.Path(sys.argv[1]).write_text('ready'); "
                    "time.sleep(60)"
                ),
                str(ready_file),
            ],
            prompt="solve",
            workspace=tmp_path,
            timeout_s=wall_timeout,
            env=None,
            cancel=stop,
        )
    finally:
        stopper.join(timeout=10.0)

    assert ready_file.exists()
    assert result.cancelled is True
    assert result.timed_out is False
    assert result.stdout == "complete\n"
    assert len(spawned) == 1
    assert spawned[0].poll() is not None
    assert all(
        stream is None or stream.closed
        for stream in (spawned[0].stdin, spawned[0].stdout, spawned[0].stderr)
    )


@pytest.mark.parametrize("cancel", [None, threading.Event()])
def test_explicitly_uncapped_cli_completes_with_eof(tmp_path: Path, cancel) -> None:
    result = run_cli(
        [sys.executable, "-u", "-c", "import sys; print(sys.stdin.read())"],
        prompt="complete input",
        workspace=tmp_path,
        settings=CliSettings(timeout_s=None),
        cancel=cancel,
    )
    assert result.stdout == "complete input\n"
    assert result.returncode == 0
    assert not (result.timed_out or result.cancelled or result.cleanup_incomplete)


@pytest.mark.parametrize("timeout", [True, 0, -1, "1", float("nan"), float("inf")])
def test_cli_rejects_invalid_wall_deadlines(timeout) -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        CliSettings(timeout_s=timeout)


def test_host_runner_wall_timeout_still_applies_with_an_unset_cancel(
    tmp_path: Path,
) -> None:
    result = host_cli_runner(
        [
            sys.executable,
            "-u",
            "-c",
            "import time; print('started', flush=True); time.sleep(60)",
        ],
        prompt="",
        workspace=tmp_path,
        timeout_s=1.0,
        env=None,
        cancel=threading.Event(),
    )

    assert result.timed_out is True
    assert result.cancelled is False
    assert result.stdout == "started\n"


_MODEL_CALL_SCRIPT = """
import sys, time
def mark(event):
    sys.stderr.write("ALPHAAPOLLO_MODEL_CALL:" + event + "\\n"); sys.stderr.flush()
mark("begin"); time.sleep({call_s}); mark("end")
time.sleep({after_s})
{tail}
print("done", flush=True)
"""


@pytest.mark.parametrize("cancel", [None, threading.Event()])
def test_host_runner_reports_a_slow_call_that_finishes_under_the_process_cap(
    tmp_path: Path, cancel
) -> None:
    from alphaapollo.reasoning.model_call_clock import ModelCallClock, activate_model_call_clock

    clock = ModelCallClock()
    with activate_model_call_clock(clock):
        result = host_cli_runner(
            [
                sys.executable,
                "-c",
                _MODEL_CALL_SCRIPT.format(call_s=1.0, after_s=0.2, tail=""),
            ],
            prompt="",
            workspace=tmp_path,
            timeout_s=10.0,
            env=None,
            cancel=cancel,
        )

    assert result.timed_out is False and result.returncode == 0
    assert result.stdout == "done\n"
    # The markers paused the owner's clock live while the process ran.
    assert clock.calls == 1 and 0.9 <= clock.excluded_s() < 5 and not clock.paused


def test_host_runner_process_cap_reclaims_a_stuck_model_call(tmp_path: Path) -> None:
    from alphaapollo.reasoning.model_call_clock import ModelCallClock, activate_model_call_clock

    clock = ModelCallClock()
    started = time.monotonic()
    with activate_model_call_clock(clock):
        result = host_cli_runner(
            [sys.executable, "-c", _MODEL_CALL_SCRIPT.format(call_s=60, after_s=0, tail="")],
            prompt="",
            workspace=tmp_path,
            timeout_s=0.5,
            env=None,
        )

    # The process deadline is absolute: an open call does not extend it.
    assert result.timed_out is True and "done" not in result.stdout
    assert time.monotonic() - started < 10
    assert clock.calls == 1 and not clock.paused


def test_host_runner_closes_a_call_left_open_by_its_process(tmp_path: Path) -> None:
    from alphaapollo.reasoning.model_call_clock import ModelCallClock, activate_model_call_clock

    resumed: list[bool] = []
    clock = ModelCallClock(on_resume=lambda: resumed.append(True))
    with activate_model_call_clock(clock):
        result = host_cli_runner(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('ALPHAAPOLLO_MODEL_CALL:begin\\n'); sys.exit(3)",
            ],
            prompt="",
            workspace=tmp_path,
            timeout_s=5.0,
            env=None,
        )
        assert result.returncode == 3
        assert resumed == [True] and not clock.paused
    assert "ALPHAAPOLLO_MODEL_CALL:begin" in result.stderr


def test_no_waitid_exit_observation_revokes_group_signal_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ReapedProcess:
        returncode: int | None = None

        def poll(self) -> int:
            self.returncode = 0
            return 0

    monkeypatch.setattr(cli_module, "_HAS_WAITID", False)

    assert cli_module._observe_process_exit(ReapedProcess()) == (True, False)  # type: ignore[arg-type]


def test_group_kill_refuses_an_already_reaped_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    class ReapedProcess:
        pid = 12345
        returncode = 0

    def unexpected_killpg(_pid: int, _signal: int) -> None:
        raise AssertionError("a reaped PID must never be used as a process-group capability")

    monkeypatch.setattr(cli_module.os, "killpg", unexpected_killpg)

    assert cli_module._kill_process_group(ReapedProcess()) is False  # type: ignore[arg-type]


@pytest.mark.skipif(not cli_module._HAS_WAITID, reason="requires waitid with WNOWAIT")
@pytest.mark.parametrize(
    "wall_timeout,cancel", [(30, threading.Event()), (None, threading.Event()), (None, None)]
)
def test_host_runner_reclaims_same_group_pipe_holders_after_leader_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wall_timeout: float | None,
    cancel: threading.Event | None,
) -> None:
    monkeypatch.setattr(cli_module, "_DRAIN_TIMEOUT_S", 0.2)
    child_pid_file = tmp_path / "same-group-child.pid"
    code = (
        "import pathlib,subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "print('done',flush=True)"
    )

    try:
        started = time.monotonic()
        result = host_cli_runner(
            [sys.executable, "-u", "-c", code, str(child_pid_file)],
            prompt="",
            workspace=tmp_path,
            timeout_s=wall_timeout,
            env=None,
            cancel=cancel,
        )
        elapsed = time.monotonic() - started

        assert result.returncode == 0
        assert result.timed_out is False
        assert result.cancelled is False
        assert result.stdout == "done\n"
        assert elapsed < 2.0
        assert _process_exited(int(child_pid_file.read_text()), timeout_s=5.0)
    finally:
        if child_pid_file.exists():
            _kill_if_alive(int(child_pid_file.read_text()))


def test_host_runner_without_waitid_never_signals_a_reaped_detached_leader_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_HAS_WAITID", False)
    monkeypatch.setattr(cli_module, "_DRAIN_TIMEOUT_S", 0.2)
    child_pid_file = tmp_path / "detached-after-leader.pid"
    code = (
        "import pathlib,subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
        "start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "print('done',flush=True)"
    )

    try:
        started = time.monotonic()
        result = host_cli_runner(
            [sys.executable, "-u", "-c", code, str(child_pid_file)],
            prompt="",
            workspace=tmp_path,
            timeout_s=30,
            env=None,
            cancel=threading.Event(),
        )
        elapsed = time.monotonic() - started
        child_pid = int(child_pid_file.read_text())

        assert elapsed < 2.0
        assert result.returncode == 0
        assert result.stdout == "done\n"
        assert result.stderr == cli_module._INCOMPLETE_CLEANUP_MESSAGE
        assert result.cleanup_incomplete is True
        outcome = finalize_outcome(
            ExternalRunOutcome(final_text="done", termination_reason="final"),
            result,
            timeout_s=30,
        )
        assert outcome.provider_metadata == {
            "cleanup_incomplete": True,
            "stderr": cli_module._INCOMPLETE_CLEANUP_MESSAGE,
        }
        assert _process_exited(child_pid, timeout_s=0.2) is False
    finally:
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1.0)
        if child_pid is not None:
            _kill_if_alive(child_pid)


def test_host_runner_without_waitid_consumes_eof_before_inferring_a_pipe_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_HAS_WAITID", False)
    monkeypatch.setattr(cli_module, "_READY_DRAIN_PASSES", 1)
    child_pid_file = tmp_path / "redirected-child.pid"
    real_popen = subprocess.Popen

    def delayed_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        process = real_popen(*args, **kwargs)
        # Make the leader and its pipe writers finish before _pump registers the
        # fds, so this deterministically exercises a pending EOF edge.
        time.sleep(0.25)
        return process

    monkeypatch.setattr(cli_module.subprocess, "Popen", delayed_popen)
    code = (
        "import pathlib,subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "print('done',flush=True)"
    )

    try:
        result = host_cli_runner(
            [sys.executable, "-u", "-c", code, str(child_pid_file)],
            prompt="",
            workspace=tmp_path,
            timeout_s=30,
            env=None,
            cancel=threading.Event(),
        )
        child_pid = int(child_pid_file.read_text())

        assert result.returncode == 0
        assert result.stdout == "done\n"
        assert result.stderr == ""
        assert _process_exited(child_pid, timeout_s=0.2) is False
    finally:
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1.0)
        if child_pid is not None:
            _kill_if_alive(child_pid)


def test_host_runner_without_waitid_never_signals_a_reaped_same_group_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_HAS_WAITID", False)
    monkeypatch.setattr(cli_module, "_DRAIN_TIMEOUT_S", 0.2)

    def unexpected_kill(_process: subprocess.Popen[str]) -> bool:
        raise AssertionError("a reaped leader must not authorize a recycled-PGID signal")

    monkeypatch.setattr(cli_module, "_kill_process_group", unexpected_kill)
    child_pid_file = tmp_path / "reaped-group-child.pid"
    code = (
        "import pathlib,subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))"
    )

    try:
        result = host_cli_runner(
            [sys.executable, "-u", "-c", code, str(child_pid_file)],
            prompt="",
            workspace=tmp_path,
            timeout_s=30,
            env=None,
            cancel=threading.Event(),
        )
        child_pid = int(child_pid_file.read_text())

        assert result.returncode == 0
        assert result.cleanup_incomplete is True
        assert result.stderr == cli_module._INCOMPLETE_CLEANUP_MESSAGE
        assert _process_exited(child_pid, timeout_s=0.2) is False
    finally:
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1.0)
        if child_pid is not None:
            _kill_if_alive(child_pid)


def test_host_runner_bounds_the_ready_drain_for_a_continuous_pipe_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_HAS_WAITID", False)
    monkeypatch.setattr(cli_module, "_DRAIN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(cli_module, "_READY_DRAIN_PASSES", 2)

    def unexpected_kill(_process: subprocess.Popen[str]) -> bool:
        raise AssertionError("a reaped leader must not authorize a recycled-PGID signal")

    monkeypatch.setattr(cli_module, "_kill_process_group", unexpected_kill)
    child_pid_file = tmp_path / "continuous-writer.pid"
    child_ready_file = tmp_path / "continuous-writer.ready"
    child_code = (
        "import os,pathlib,sys; "
        "os.write(1,b'x'); "
        "pathlib.Path(sys.argv[1]).write_text('ready'); "
        "payload=b'x'*65536; "
        "exec('while True:\\n os.write(1,payload)')"
    )
    code = (
        "import pathlib,subprocess,sys,time\n"
        "print('{\"complete\":true}', flush=True)\n"
        f"child=subprocess.Popen([sys.executable,'-u','-c',{child_code!r},sys.argv[2]])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
        "ready=pathlib.Path(sys.argv[2])\n"
        "while not ready.exists(): time.sleep(0.01)\n"
    )

    try:
        started = time.monotonic()
        result = host_cli_runner(
            [
                sys.executable,
                "-u",
                "-c",
                code,
                str(child_pid_file),
                str(child_ready_file),
            ],
            prompt="",
            workspace=tmp_path,
            timeout_s=30,
            env=None,
            cancel=threading.Event(),
        )
        elapsed = time.monotonic() - started
        assert int(child_pid_file.read_text()) > 0

        assert elapsed < 2.0
        assert result.returncode == 0
        assert result.stdout == '{"complete":true}\n'
        assert result.dropped_partial_record is True
        assert result.cleanup_incomplete is True
        assert result.stderr == cli_module._INCOMPLETE_CLEANUP_MESSAGE
    finally:
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1.0)
        if child_pid is not None:
            _kill_if_alive(child_pid)


@pytest.mark.skipif(not cli_module._HAS_WAITID, reason="requires waitid with WNOWAIT")
def test_host_runner_discards_a_fragment_from_a_descendant_killed_during_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "_DRAIN_TIMEOUT_S", 0.2)
    child_pid_file = tmp_path / "partial-writer.pid"
    child_ready_file = tmp_path / "partial-writer.ready"
    child_code = (
        "import pathlib,sys,time; "
        "sys.stdout.write('{\"partial\"'); sys.stdout.flush(); "
        "pathlib.Path(sys.argv[1]).write_text('ready'); time.sleep(60)"
    )
    code = (
        "import pathlib,subprocess,sys,time\n"
        "print('{\"complete\":true}', flush=True)\n"
        f"child=subprocess.Popen([sys.executable,'-u','-c',{child_code!r},sys.argv[2]])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
        "ready=pathlib.Path(sys.argv[2])\n"
        "while not ready.exists(): time.sleep(0.01)\n"
    )

    try:
        result = host_cli_runner(
            [
                sys.executable,
                "-u",
                "-c",
                code,
                str(child_pid_file),
                str(child_ready_file),
            ],
            prompt="",
            workspace=tmp_path,
            timeout_s=30,
            env=None,
            cancel=threading.Event(),
        )

        assert result.returncode == 0
        assert result.timed_out is False
        assert result.cancelled is False
        assert result.stdout == '{"complete":true}\n'
        assert result.dropped_partial_record is True
        outcome = finalize_outcome(
            ExternalRunOutcome(final_text="done", termination_reason="final"),
            result,
            timeout_s=30,
        )
        assert outcome.provider_metadata == {
            "partial_stream": True,
            "dropped_partial_record": True,
        }
        assert _process_exited(int(child_pid_file.read_text()), timeout_s=5.0)
    finally:
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1.0)
        if child_pid is not None:
            _kill_if_alive(child_pid)


@pytest.mark.parametrize("wall_timeout", [30, None])
def test_host_runner_closes_pipes_held_by_a_detached_descendant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wall_timeout: float | None
) -> None:
    monkeypatch.setattr(cli_module, "_POST_KILL_DRAIN_TIMEOUT_S", 0.2)
    child_pid_file = tmp_path / "detached-child.pid"
    spawned: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        process = real_popen(*args, **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(cli_module.subprocess, "Popen", recording_popen)
    code = (
        "import pathlib,subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
        "start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "print('started',flush=True); time.sleep(60)"
    )
    stop = threading.Event()
    child_pids: list[int] = []

    def cancel_when_ready() -> None:
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=5.0)
        if child_pid is not None:
            child_pids.append(child_pid)
        stop.set()

    stopper = threading.Thread(target=cancel_when_ready)
    stopper.start()
    try:
        started = time.monotonic()
        result = host_cli_runner(
            [sys.executable, "-u", "-c", code, str(child_pid_file)],
            prompt="",
            workspace=tmp_path,
            timeout_s=wall_timeout,
            env=None,
            cancel=stop,
        )
        elapsed = time.monotonic() - started
    finally:
        stopper.join(timeout=10.0)
        child_pid = (
            child_pids[0] if child_pids else _wait_for_pid_file(child_pid_file, timeout_s=1.0)
        )
        if child_pid is not None:
            _kill_if_alive(child_pid)

    assert child_pids
    assert result.cancelled is True
    assert result.stdout == "started\n"
    assert elapsed < 5.0
    assert len(spawned) == 1
    assert spawned[0].poll() is not None
    assert all(
        stream is None or stream.closed
        for stream in (spawned[0].stdin, spawned[0].stdout, spawned[0].stderr)
    )


def test_cancelled_run_is_not_reported_as_an_external_error() -> None:
    outcome = finalize_outcome(
        ExternalRunOutcome(final_text="partial"),
        CliRun("", "", -1, timed_out=False, cancelled=True),
        timeout_s=10,
    )

    assert outcome.termination_reason == "cancelled"
    assert outcome.provider_metadata == {
        "cancelled_by_runtime": True,
        "partial_stream": True,
    }


def _process_exited(pid: int, *, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def _wait_for_pid_file(path: Path, *, timeout_s: float) -> int | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            return int(path.read_text())
        except (FileNotFoundError, ValueError):
            time.sleep(0.01)
    return None


def _cancel_when_file_exists(path: Path, stop: threading.Event) -> None:
    deadline = time.monotonic() + 5.0
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()


def _kill_if_alive(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _group_alive(pgid: int, *, settle_s: float = 5.0) -> bool:
    # Killed descendants are reaped by init asynchronously; allow that to settle.
    deadline = time.monotonic() + settle_s
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        if time.monotonic() >= deadline:
            return True
        time.sleep(0.05)


def test_process_interrupt_stops_runs_on_worker_threads_and_drops_queued_ones(
    tmp_path: Path,
) -> None:
    """A signal reaches only the main thread; worker-thread agents must stop too."""

    from concurrent.futures import ThreadPoolExecutor

    from alphaapollo.tool_execution.control import process_interrupted, shutdown_pool_on_interrupt

    started: list[int] = []
    original_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen:
        process = original_popen(*args, **kwargs)
        started.append(process.pid)
        return process

    def agent(_: int) -> CliRun:
        # No caller cancel and a wall deadline: the path a timed Pi run takes.
        return host_cli_runner(
            ["sh", "-c", "sleep 30 & sleep 30; wait"],
            prompt="",
            workspace=tmp_path,
            timeout_s=60,
            env=None,
        )

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        cli_module.subprocess.Popen = recording_popen  # type: ignore[misc]
        futures = [pool.submit(agent, index) for index in range(3)]
        deadline = time.monotonic() + 10
        while len(started) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(started) == 2
        began = time.monotonic()
        shutdown_pool_on_interrupt(pool)
        assert time.monotonic() - began < 10
    finally:
        cli_module.subprocess.Popen = original_popen  # type: ignore[misc]
        pool.shutdown(wait=True, cancel_futures=True)

    assert not process_interrupted()
    assert [future.result().cancelled for future in futures[:2]] == [True, True]
    assert futures[2].cancelled()
    assert len(started) == 2
    assert not any(_group_alive(pid) for pid in started)


def test_interrupted_process_refuses_to_launch_a_new_agent(tmp_path: Path) -> None:
    from alphaapollo.tool_execution.control import interrupted_runs

    with interrupted_runs():
        result = host_cli_runner(
            ["sh", "-c", "exit 0"], prompt="", workspace=tmp_path, timeout_s=5, env=None
        )
    assert result.cancelled is True
    after = host_cli_runner(
        ["sh", "-c", "exit 0"], prompt="", workspace=tmp_path, timeout_s=5, env=None
    )
    assert after.cancelled is False and after.returncode == 0


_INTERRUPT_SCRIPT = r"""
import shlex
import sys
from pathlib import Path

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.cli import host_cli_runner
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalRunOutcome,
)

tag, root = sys.argv[1], Path(sys.argv[2])


class SleepingSession:
    def run(self, task, *, workspace, cancel=None):
        print("started", flush=True)
        pid_file = shlex.quote(str(root / f"{task.task_id}-agent.pid"))
        shell = f"echo $$ > {pid_file}; sleep {tag} & sleep {tag}; wait"
        host_cli_runner(["sh", "-c", shell], prompt="",
                        workspace=workspace, timeout_s=None, env=None, cancel=cancel)
        return ExternalRunOutcome(final_text="")

    def close(self):
        pass


runtime = ExternalAgentRuntime(SleepingSession, agent="fake", model="m",
                               workspace_root=root, concurrency=2)
tasks = [AgentTask(task_id=f"t{i}", system="", prompt="p") for i in range(3)]
try:
    runtime.run_batch(tasks)
finally:
    runtime.close()
"""


def test_ctrl_c_during_a_concurrent_external_batch_stops_every_agent(tmp_path: Path) -> None:
    import re
    from uuid import uuid4

    # A unique sleep duration marks this test's agents, so concurrent runs on
    # one machine never see each other's processes.
    tag = f"93.{uuid4().int}"
    pattern = f"^sleep {re.escape(tag)}$"
    process = subprocess.Popen(
        [sys.executable, "-c", _INTERRUPT_SCRIPT, tag, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        lines = [process.stdout.readline(), process.stdout.readline()]
        assert lines == ["started\n", "started\n"]
        time.sleep(0.5)
        process.send_signal(signal.SIGINT)
        _, stderr = process.communicate(timeout=20)
        survivors = subprocess.run(
            ["pgrep", "-f", pattern], capture_output=True, text=True
        ).stdout.split()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        for path in tmp_path.glob("*-agent.pid"):
            pid = int(path.read_text())
            try:
                command = subprocess.run(
                    ["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True
                ).stdout
                if os.getpgid(pid) == pid and f"sleep {tag}" in command:
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    assert "KeyboardInterrupt" in stderr
    # Observe survivors before fallback cleanup so cleanup cannot hide a product failure.
    assert survivors == []


_SIGNAL_SAFE_SCRIPT = r"""
import os
import signal
import sys
import threading
import time

from alphaapollo.tool_execution import control
from alphaapollo.workflows.run import interrupt_external_agents

mode = sys.argv[1]


def terminate(signum, frame):
    # The shape of the Core command's handler: ignore repeats, interrupt, unwind.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    interrupt_external_agents()
    if mode == "locked":
        raise SystemExit(143)


signal.signal(signal.SIGTERM, terminate)
stop = threading.Event()

if mode == "locked":
    # SIGTERM lands while this (the main) thread holds the registry lock.
    with control._stop_listeners_lock:
        print("ready", flush=True)
        time.sleep(30)
else:
    def worker():
        with control.process_stop_listener(stop):
            print("ready", flush=True)
            if stop.wait(10):
                print("worker cancelled", flush=True)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
"""


@pytest.mark.parametrize("mode", ["locked", "worker"])
def test_signal_handler_interrupt_never_blocks_and_reaches_worker_listeners(mode: str) -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", _SIGNAL_SAFE_SCRIPT, mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline() == "ready\n"
        child.send_signal(signal.SIGTERM)
        stdout, stderr = child.communicate(timeout=15)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    if mode == "locked":
        assert child.returncode == 143, stderr
    else:
        assert child.returncode == 0, stderr
        assert stdout == "worker cancelled\n"


def test_a_stale_fan_out_never_cancels_a_run_registered_after_the_clear() -> None:
    from alphaapollo.tool_execution import control

    try:
        control.interrupt_process_runs()
        control.clear_process_interrupt()
        fresh = threading.Event()
        with control.process_stop_listener(fresh):
            # The fan-out thread woke for the earlier request but runs only now.
            control._fan_out_interrupt()
            assert not fresh.is_set()
            assert not control.process_interrupted()
    finally:
        control.clear_process_interrupt()


def test_interrupted_runs_clears_even_if_a_second_interrupt_hits_its_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaapollo.tool_execution import control

    original = control.interrupt_process_runs

    def interrupted_twice() -> None:
        original()
        raise KeyboardInterrupt

    monkeypatch.setattr(control, "interrupt_process_runs", interrupted_twice)
    with pytest.raises(KeyboardInterrupt):
        with control.interrupted_runs():
            pytest.fail("the body must not run")
    assert not control.process_interrupted()


def test_a_second_interrupt_during_the_fan_out_still_cancels_running_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaapollo.tool_execution import control

    original = control._fan_out_interrupt
    calls = 0

    def cut_short() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt  # lands before any listener was set
        original()

    worker = threading.Event()
    monkeypatch.setattr(control, "_fan_out_interrupt", cut_short)
    with control.process_stop_listener(worker):
        with pytest.raises(KeyboardInterrupt):
            with control.interrupted_runs():
                pytest.fail("the body must not run")
        assert worker.is_set()
    assert not control.process_interrupted()


def test_map_interruptibly_shuts_down_on_sigint_then_sigterm_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A SIGTERM (SystemExit) arriving after deferred SIGINT must still unwind the pool."""

    from alphaapollo.tool_execution import control

    started: list[int] = []
    first_started = threading.Event()
    shutdown_calls = 0
    original_wait = control.wait
    original_shutdown = control.shutdown_pool_on_interrupt

    def work(item: int) -> int:
        started.append(item)
        first_started.set()
        stop = threading.Event()
        with control.process_stop_listener(stop):
            stop.wait(10)
        return item

    def inject_sigint_then_sigterm(fs, timeout=None):
        first_started.wait(5)
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)
        raise SystemExit(143)

    def track_shutdown(pool) -> None:
        nonlocal shutdown_calls
        shutdown_calls += 1
        original_shutdown(pool)

    monkeypatch.setattr(control, "wait", inject_sigint_then_sigterm)
    monkeypatch.setattr(control, "shutdown_pool_on_interrupt", track_shutdown)
    try:
        with pytest.raises(SystemExit) as exc_info:
            control.map_interruptibly(1, work, [0, 1, 2, 3, 4])
        assert exc_info.value.code == 143
        assert shutdown_calls == 1
        assert started == [0]
        assert not control.process_interrupted()
    finally:
        monkeypatch.setattr(control, "wait", original_wait)
        control.clear_process_interrupt()


def test_map_interruptibly_raises_sigint_arriving_after_wait_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred SIGINT arriving after all futures complete must not be swallowed."""

    from alphaapollo.tool_execution import control

    original_executor = control.ThreadPoolExecutor

    class LateSigintExecutor(original_executor):
        def __exit__(self, exc_type, exc_val, exc_tb):
            result = super().__exit__(exc_type, exc_val, exc_tb)
            handler = signal.getsignal(signal.SIGINT)
            if callable(handler):
                handler(signal.SIGINT, None)
            return result

    monkeypatch.setattr(control, "ThreadPoolExecutor", LateSigintExecutor)
    try:
        with pytest.raises(KeyboardInterrupt):
            control.map_interruptibly(2, lambda x: x, [1, 2])
        assert not control.process_interrupted()
    finally:
        control.clear_process_interrupt()


def test_map_interruptibly_cancels_queued_items_on_worker_failure() -> None:
    """Fail-fast: queued unstarted items are cancelled once an earlier item fails."""

    from alphaapollo.tool_execution import control

    started: list[int] = []

    def work(item: int) -> int:
        started.append(item)
        if item == 0:
            raise ValueError("boom")
        time.sleep(0.2)
        return item

    with pytest.raises(ValueError, match="boom"):
        control.map_interruptibly(1, work, list(range(10)))
    assert len(started) <= 2


def test_map_interruptibly_works_on_non_main_thread_and_custom_sigint_handler() -> None:
    from alphaapollo.tool_execution import control

    out: list[list[int]] = []

    def runner() -> None:
        out.append(control.map_interruptibly(2, lambda x: x * 2, [1, 2, 3]))

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join(timeout=10)
    assert out == [[2, 4, 6]]

    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        assert control.map_interruptibly(2, lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    finally:
        signal.signal(signal.SIGINT, previous)
