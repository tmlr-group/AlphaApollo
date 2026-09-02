# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Contract tests for the shared external-agent CLI runner seam."""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external import cli as cli_module
from alphaapollo.reasoning.runtime.external.cli import (
    CliProcessLaunchCancelled,
    CliRun,
    CliSettings,
    finalize_outcome,
    host_cli_runner,
    open_cli_process,
    run_cli,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome


def test_cli_settings_rejects_a_non_callable_runner() -> None:
    with pytest.raises(TypeError, match="runner must be callable"):
        CliSettings(runner="host")  # type: ignore[arg-type]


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


def test_host_runner_kills_an_in_flight_process_when_cancel_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
            timeout_s=30,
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


def test_host_runner_bounds_combined_output_when_requested(tmp_path: Path) -> None:
    result = host_cli_runner(
        [
            sys.executable,
            "-u",
            "-c",
            "import sys; print('x'*256); print('y'*256,file=sys.stderr)",
        ],
        prompt="",
        workspace=tmp_path,
        timeout_s=5,
        env=None,
        max_output_bytes=128,
    )

    assert result.output_limited is True
    assert result.returncode == -1
    assert result.stdout == ""
    assert result.stderr == "external agent output exceeded max_output_bytes=128"


def test_bounded_reader_never_retains_bytes_beyond_the_hard_limit() -> None:
    read_fd, write_fd = os.pipe()
    reader = os.fdopen(read_fd, "rb", buffering=0)
    selector = selectors.DefaultSelector()
    selector.register(reader, selectors.EVENT_READ)
    try:
        os.write(write_fd, b"x" * 100)
        buffers = {read_fd: bytearray()}

        exceeded = cli_module._read_some(
            selector,
            reader,
            buffers,
            max_output_bytes=7,
        )

        assert exceeded is True
        assert buffers[read_fd] == b"x" * 7
    finally:
        os.close(write_fd)
        reader.close()
        selector.close()


def test_host_runner_inherits_only_explicit_file_descriptors(tmp_path: Path) -> None:
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"hello")
        result = host_cli_runner(
            [
                sys.executable,
                "-c",
                "import os,sys; print(os.read(int(sys.argv[1]), 5).decode())",
                str(read_fd),
            ],
            prompt="",
            workspace=tmp_path,
            timeout_s=5,
            env=None,
            pass_fds=(read_fd,),
        )
    finally:
        os.close(read_fd)
        os.close(write_fd)

    assert result.returncode == 0
    assert result.stdout == "hello\n"


def test_interactive_jsonl_rejects_a_pending_record_over_its_independent_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_module, "_MAX_PROCESS_RECORD_BYTES", 32)

    with open_cli_process(
        [sys.executable, "-c", "import sys; sys.stdout.write('x' * 64); sys.stdout.flush()"],
        workspace=tmp_path,
        timeout_s=5,
        env=None,
        max_output_bytes=1024,
    ) as process:
        with pytest.raises(RuntimeError, match="exceeded max_output_bytes"):
            process.read_line(timeout_s=2)
        process.wait(timeout_s=2)
        assert process.termination_reason == "output_limited"


def test_interactive_jsonl_bounds_queued_records_under_a_newline_bomb(tmp_path: Path) -> None:
    with open_cli_process(
        [
            sys.executable,
            "-c",
            "import os; os.write(1, b'{}\\n' * 10000)",
        ],
        workspace=tmp_path,
        timeout_s=5,
        env=None,
        max_output_bytes=1024 * 1024,
    ) as process:
        process.wait(timeout_s=3)
        assert process.termination_reason == "output_limited"


def test_interactive_jsonl_preserves_empty_physical_lines_for_protocol_validation(
    tmp_path: Path,
) -> None:
    with open_cli_process(
        [
            sys.executable,
            "-c",
            "import os; os.write(1, b'\\n{}\\n')",
        ],
        workspace=tmp_path,
        timeout_s=5,
        env=None,
        max_output_bytes=1024 * 1024,
    ) as process:
        assert process.read_line(timeout_s=2) == ""
        assert process.read_line(timeout_s=2) == "{}"
        assert process.read_line(timeout_s=2) is None
        assert process.wait(timeout_s=2) == 0
        assert process.termination_reason is None


def test_legacy_timeout_reports_when_the_killed_tree_outlives_its_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StuckProcess:
        pid = 12345
        returncode = None

        def __init__(self) -> None:
            self.communicate_calls = 0

        def communicate(self, *_args: Any, **_kwargs: Any) -> tuple[str, str]:
            self.communicate_calls += 1
            raise subprocess.TimeoutExpired(cmd=["agent"], timeout=1)

    process = StuckProcess()
    monkeypatch.setattr(cli_module.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(cli_module, "_kill_process_group", lambda _process: True)

    result = host_cli_runner(
        ["agent"],
        prompt="solve",
        workspace=tmp_path,
        timeout_s=1,
        env=None,
    )

    assert process.communicate_calls == 2
    assert result.timed_out is True
    assert result.cleanup_incomplete is True
    assert result.stderr == "partial stream unreadable: the process tree outlived its kill"
    outcome = finalize_outcome(ExternalRunOutcome(final_text="partial"), result, timeout_s=1)
    assert outcome.termination_reason == "timeout"
    assert outcome.provider_metadata == {
        "cleanup_incomplete": True,
        "stderr": result.stderr,
        "timeout_s": 1,
        "partial_stream": True,
    }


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
def test_host_runner_reclaims_same_group_pipe_holders_after_leader_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
            timeout_s=30,
            env=None,
            cancel=threading.Event(),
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


@pytest.mark.skipif(not cli_module._HAS_WAITID, reason="requires waitid with WNOWAIT")
def test_host_runner_reclaims_hidden_same_group_descendants_after_leader_exit(
    tmp_path: Path,
) -> None:
    child_pid_file = tmp_path / "same-group-redirected-child.pid"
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

        assert result.returncode == 0
        assert result.stdout == "done\n"
        assert result.cleanup_incomplete is False
        assert _process_exited(int(child_pid_file.read_text()), timeout_s=5)
    finally:
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1)
        if child_pid is not None:
            _kill_if_alive(child_pid)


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


def test_host_runner_closes_pipes_held_by_a_detached_descendant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
            timeout_s=30,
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


def test_output_limited_run_is_reported_as_an_external_error() -> None:
    outcome = finalize_outcome(
        ExternalRunOutcome(final_text="untrusted partial result"),
        CliRun(
            "",
            "external agent output exceeded max_output_bytes=128",
            -1,
            timed_out=False,
            output_limited=True,
        ),
        timeout_s=10,
    )

    assert outcome.termination_reason == "external_error"
    assert outcome.provider_metadata == {
        "output_limited": True,
        "stderr": "external agent output exceeded max_output_bytes=128",
    }


def test_managed_cli_process_exchanges_lines_and_reaps_on_close(tmp_path: Path) -> None:
    code = (
        "import sys; "
        "line=sys.stdin.readline().rstrip('\\n'); "
        "print('ack:'+line,flush=True); "
        "print('diagnostic',file=sys.stderr,flush=True); "
        "sys.stdin.readline()"
    )

    process = open_cli_process(
        [sys.executable, "-u", "-c", code],
        workspace=tmp_path,
        timeout_s=30,
        env=None,
    )
    process.write_line("initialize")

    assert process.read_line(timeout_s=5) == "ack:initialize"
    deadline = time.monotonic() + 5
    while "diagnostic" not in process.stderr and time.monotonic() < deadline:
        time.sleep(0.01)
    assert process.returncode is None
    assert process.stderr == "diagnostic\n"

    process.close()
    process.close()

    assert process.returncode is not None
    assert process.cleanup_incomplete is False
    assert process.termination_reason == "closed"
    with pytest.raises(RuntimeError, match="not accepting input"):
        process.write_line("after-close")


def test_managed_cli_process_owns_launcher_cleanup_until_reap(tmp_path: Path) -> None:
    cleanup_calls: list[str] = []
    process = open_cli_process(
        [sys.executable, "-u", "-c", "print('done', flush=True)"],
        workspace=tmp_path,
        timeout_s=5,
        env=None,
        cleanup_callbacks=(lambda: cleanup_calls.append("closed"),),
    )

    assert cleanup_calls == []
    assert process.read_line(timeout_s=5) == "done"
    assert process.wait(timeout_s=5) == 0
    assert cleanup_calls == ["closed"]
    process.close()
    assert cleanup_calls == ["closed"]


def test_managed_cli_process_preserves_clean_eof(tmp_path: Path) -> None:
    process = open_cli_process(
        [sys.executable, "-u", "-c", "print('done',flush=True)"],
        workspace=tmp_path,
        timeout_s=5,
        env=None,
    )
    try:
        assert process.read_line(timeout_s=5) == "done"
        assert process.read_line(timeout_s=5) is None
        assert process.wait(timeout_s=5) == 0
        assert process.termination_reason is None
    finally:
        process.close()


def test_managed_cli_process_timeout_kills_the_process_group(tmp_path: Path) -> None:
    process = open_cli_process(
        [sys.executable, "-u", "-c", "import time; print('ready',flush=True); time.sleep(60)"],
        workspace=tmp_path,
        timeout_s=0.2,
        env=None,
    )
    try:
        assert process.read_line(timeout_s=5) == "ready"
        deadline = time.monotonic() + 5
        while process.returncode is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert process.returncode is not None
        assert process.termination_reason == "timeout"
    finally:
        process.close()


def test_managed_cli_process_cancellation_kills_the_process_group(tmp_path: Path) -> None:
    stop = threading.Event()
    process = open_cli_process(
        [sys.executable, "-u", "-c", "import time; print('ready',flush=True); time.sleep(60)"],
        workspace=tmp_path,
        timeout_s=30,
        env=None,
        cancel=stop,
    )
    try:
        assert process.read_line(timeout_s=5) == "ready"
        stop.set()
        deadline = time.monotonic() + 5
        while process.returncode is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert process.returncode is not None
        assert process.termination_reason == "cancelled"
    finally:
        process.close()


@pytest.mark.skipif(not cli_module._HAS_WAITID, reason="requires waitid with WNOWAIT")
def test_managed_cli_process_reclaims_descendants_after_clean_leader_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_module, "_DRAIN_TIMEOUT_S", 0.1)
    child_pid_file = tmp_path / "managed-descendant.pid"
    code = (
        "import pathlib,subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "print('done',flush=True)"
    )
    process = open_cli_process(
        [sys.executable, "-u", "-c", code, str(child_pid_file)],
        workspace=tmp_path,
        timeout_s=30,
        env=None,
    )
    try:
        assert process.read_line(timeout_s=5) == "done"
        assert process.wait(timeout_s=5) == 0
        child_pid = int(child_pid_file.read_text())
        assert _process_exited(child_pid, timeout_s=5)
        assert process.cleanup_incomplete is False
        assert process.termination_reason is None
    finally:
        process.close()
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1)
        if child_pid is not None:
            _kill_if_alive(child_pid)


@pytest.mark.skipif(not cli_module._HAS_WAITID, reason="requires waitid with WNOWAIT")
def test_managed_cli_process_reclaims_descendants_that_redirected_all_streams(
    tmp_path: Path,
) -> None:
    child_pid_file = tmp_path / "managed-hidden-descendant.pid"
    code = (
        "import pathlib,subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "print('done',flush=True)"
    )
    process = open_cli_process(
        [sys.executable, "-u", "-c", code, str(child_pid_file)],
        workspace=tmp_path,
        timeout_s=30,
        env=None,
    )
    try:
        assert process.read_line(timeout_s=5) == "done"
        assert process.wait(timeout_s=5) == 0
        assert process.cleanup_incomplete is False
        assert _process_exited(int(child_pid_file.read_text()), timeout_s=5)
    finally:
        process.close()
        child_pid = _wait_for_pid_file(child_pid_file, timeout_s=1)
        if child_pid is not None:
            _kill_if_alive(child_pid)


def test_managed_cli_timeout_is_not_blocked_by_a_full_stdin_pipe(tmp_path: Path) -> None:
    process = open_cli_process(
        [
            sys.executable,
            "-u",
            "-c",
            "import time; print('ready',flush=True); time.sleep(60)",
        ],
        workspace=tmp_path,
        timeout_s=0.2,
        env=None,
    )
    errors: list[BaseException] = []

    def write_large_line() -> None:
        try:
            process.write_line("x" * (16 * 1024 * 1024))
        except BaseException as exc:  # noqa: BLE001 - asserted on the owner thread
            errors.append(exc)

    try:
        assert process.read_line(timeout_s=5) == "ready"
        writer = threading.Thread(target=write_large_line)
        started = time.monotonic()
        writer.start()
        writer.join(timeout=5)
        elapsed = time.monotonic() - started

        assert not writer.is_alive()
        assert elapsed < 5
        assert errors and isinstance(errors[0], RuntimeError)
        assert process.wait(timeout_s=5) != 0
        assert process.termination_reason == "timeout"
    finally:
        process.close()


def test_managed_cli_process_fails_closed_when_output_exceeds_bound(tmp_path: Path) -> None:
    process = open_cli_process(
        [sys.executable, "-u", "-c", "print('x'*4096,flush=True)"],
        workspace=tmp_path,
        timeout_s=5,
        env=None,
        max_output_bytes=128,
    )
    try:
        with pytest.raises(RuntimeError, match="max_output_bytes=128"):
            process.read_line(timeout_s=5)
        assert process.termination_reason == "output_limited"
    finally:
        process.close()


def test_open_cli_process_rejects_a_pre_cancelled_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = threading.Event()
    stop.set()
    monkeypatch.setattr(
        cli_module.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("pre-cancelled process must not spawn"),
    )

    with pytest.raises(CliProcessLaunchCancelled, match="cancelled before launch"):
        open_cli_process(
            ["agent"],
            workspace=tmp_path,
            timeout_s=5,
            env=None,
            cancel=stop,
        )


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
