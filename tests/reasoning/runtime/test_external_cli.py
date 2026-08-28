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

"""Cancellation of a CLI-backed external agent session.

An external agent owns its model loop, so AlphaApollo cannot cap the turns it
takes. The Environment's budget is the real cap; these tests cover the mechanism
that makes it bind on a process AlphaApollo does not otherwise control.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external import cli
from alphaapollo.reasoning.runtime.external.cli import (
    CancellableSession,
    CliRun,
    CliSettings,
    finalize_outcome,
    run_cli,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome

#: Far longer than the test needs, so a pass proves the cancel did the stopping.
_UNREACHABLE_TIMEOUT_S = 120.0

#: Some cases below need a child that has exited but has *not* been reaped:
#: either to stage that state before the pump observes it, or to assert the
#: pump preserved it. Only ``waitid(..., WNOWAIT)`` can produce it, and CPython
#: does not build it on Apple platforms, so those cases cannot run there. The
#: behaviour they guard degrades by design where ``waitid`` is missing --
#: ``_observe_process_exit`` reaps and authorizes the kill anyway -- so skipping
#: states that plainly instead of erroring inside a helper.
_requires_waitid = pytest.mark.skipif(
    not hasattr(os, "waitid"),
    reason="requires waitid(WNOWAIT) to observe an exited child without reaping it",
)


def _sleeper(seconds: int) -> list[str]:
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]


def _recorded_pid(pid_file: Path) -> int | None:
    try:
        record = pid_file.read_text()
    except (FileNotFoundError, ValueError):
        return None
    if not record.endswith("\n"):
        return None
    try:
        pid = int(record)
    except ValueError:
        return None
    return pid if pid > 0 else None


def _kill_recorded_process(pid_file: Path) -> None:
    """Best-effort cleanup for a deliberately detached test descendant."""

    pid = _recorded_pid(pid_file)
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _wait_for_exit_without_reaping(process: Any, timeout_s: float = 5.0) -> bool:
    """Wait until a test child exits while keeping its PID/PGID reserved.

    Callers must carry ``_requires_waitid``: there is no portable way to see an
    exited child without reaping it, and reaping here would change the state
    the production code is being tested against.
    """

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if (
            os.waitid(
                os.P_PID,
                process.pid,
                os.WEXITED | os.WNOHANG | os.WNOWAIT,
            )
            is not None
        ):
            return True
        time.sleep(0.01)
    return False


def _exited_within(process: Any, timeout_s: float) -> bool:
    """Whether a process has stopped running, reaping it once it has."""

    deadline = time.monotonic() + timeout_s
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return process.poll() is not None


class TestCancellationStopsTheProcess:
    def test_a_cancelled_run_kills_the_agent_without_waitid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fallback for a platform without waitid must still kill the group.

        Every other cancellation test here is satisfied by a run that reports
        cancelled=True and stops waiting. A fallback that reported the leader as
        unsignallable passed all of them while leaving the agent tree running to
        its own wall clock -- the exact outcome cancellation exists to prevent,
        and one leaked process tree per cancelled run across a batch. So assert
        the process, not the report.
        """

        monkeypatch.setattr(cli, "_HAS_WAITID", False)
        spawned: list[Any] = []
        real_popen = cli.subprocess.Popen

        def recording_popen(*args: Any, **kwargs: Any) -> Any:
            process = real_popen(*args, **kwargs)
            spawned.append(process)
            return process

        monkeypatch.setattr(cli.subprocess, "Popen", recording_popen)
        cancel = threading.Event()
        timer = threading.Timer(0.3, cancel.set)
        timer.start()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        try:
            run = run_cli(
                _sleeper(120), prompt="", workspace=tmp_path, settings=settings, cancel=cancel
            )
        finally:
            timer.cancel()

        assert run.cancelled is True
        assert len(spawned) == 1
        assert _exited_within(spawned[0], 5.0)

    def test_armed_cancel_ends_the_run_well_before_its_timeout(self, tmp_path: Path) -> None:
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        started = time.monotonic()
        run = run_cli(
            _sleeper(120), prompt="", workspace=tmp_path, settings=settings, cancel=cancel
        )
        elapsed = time.monotonic() - started

        assert run.cancelled is True
        # Not a timeout: the distinction is "nothing left to do" versus "too slow".
        assert run.timed_out is False
        assert elapsed < 30.0

    def test_an_unarmed_cancel_lets_the_process_finish_normally(self, tmp_path: Path) -> None:
        cancel = threading.Event()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        run = run_cli(
            [sys.executable, "-c", "print('done')"],
            prompt="",
            workspace=tmp_path,
            settings=settings,
            cancel=cancel,
        )

        assert run.cancelled is False
        assert run.timed_out is False
        assert run.returncode == 0
        assert run.stdout.strip() == "done"

    def test_timeout_still_applies_while_a_cancel_is_armed_but_unset(self, tmp_path: Path) -> None:
        cancel = threading.Event()
        settings = CliSettings(cli=sys.executable, timeout_s=0.5)

        run = run_cli(
            _sleeper(120), prompt="", workspace=tmp_path, settings=settings, cancel=cancel
        )

        assert run.timed_out is True
        assert run.cancelled is False


class TestCancellationIsReported:
    def test_a_cancelled_run_is_not_reported_as_a_timeout(self) -> None:
        run = CliRun("", "", returncode=-1, timed_out=False, cancelled=True)
        outcome = finalize_outcome(ExternalRunOutcome(final_text="partial"), run, timeout_s=300.0)

        assert outcome.termination_reason == "cancelled"
        assert outcome.provider_metadata["cancelled_by_runtime"] is True
        assert outcome.provider_metadata["partial_stream"] is True
        # A cancelled run is bounded on purpose, so its timeout is not the story.
        assert "timeout_s" not in outcome.provider_metadata

    def test_a_cancelled_stream_drops_only_its_trailing_fragment(self, tmp_path: Path) -> None:
        def cancelled_runner(argv: list[str], **kwargs: Any) -> CliRun:
            del argv, kwargs
            return CliRun('{"a":1}\n{"b":', "", -1, timed_out=False, cancelled=True)

        settings = CliSettings(cli="agent", runner=cancelled_runner)
        run = run_cli(["agent"], prompt="", workspace=tmp_path, settings=settings)

        assert run.stdout == '{"a":1}\n'
        assert run.dropped_partial_record is True
        assert run.cancelled is True


class TestCancellableSession:
    def test_a_session_forwards_the_signal_it_was_given(self) -> None:
        class _Session(CancellableSession):
            pass

        session = _Session()
        assert session.cancellation is None
        event = threading.Event()
        session.set_cancellation(event)
        assert session.cancellation is event

    def test_a_non_event_signal_is_refused(self) -> None:
        class _Session(CancellableSession):
            pass

        try:
            _Session().set_cancellation(object())  # type: ignore[arg-type]
        except TypeError as exc:
            assert "threading.Event" in str(exc)
        else:  # pragma: no cover - the guard must hold
            raise AssertionError("a non-Event cancellation must be refused")


def test_an_injected_runner_without_a_cancel_parameter_still_works(tmp_path: Path) -> None:
    """``CliSettings.runner`` is public; a pre-existing double must keep working."""

    def legacy_runner(
        argv: list[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: Any,
    ) -> CliRun:
        del argv, prompt, workspace, timeout_s, env
        return CliRun("ok\n", "", 0, timed_out=False)

    settings = CliSettings(cli="agent", runner=legacy_runner)
    run = run_cli(["agent"], prompt="", workspace=tmp_path, settings=settings)

    assert run.stdout == "ok\n"
    assert run.cancelled is False


class TestCancellationBoundaries:
    """The cases where a wrong implementation still passes a happy-path test."""

    def test_a_signal_set_before_the_spawn_stops_it_immediately(self, tmp_path: Path) -> None:
        """A stop that arrives during setup must not be missed.

        A loop that checks the event only after the first wait slice would let a
        pre-armed run continue to its full timeout.
        """

        cancel = threading.Event()
        cancel.set()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        started = time.monotonic()
        run = run_cli(
            _sleeper(120), prompt="", workspace=tmp_path, settings=settings, cancel=cancel
        )

        assert run.cancelled is True
        assert time.monotonic() - started < 30.0

    @_requires_waitid
    def test_a_prearmed_signal_outranks_an_already_exited_child(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fast exit cannot hide a cancellation armed before the pump starts."""

        real_popen = cli.subprocess.Popen

        def return_only_after_child_exit(*args: Any, **kwargs: Any) -> Any:
            process = real_popen(*args, **kwargs)
            assert _wait_for_exit_without_reaping(process)
            return process

        monkeypatch.setattr(cli.subprocess, "Popen", return_only_after_child_exit)
        cancel = threading.Event()
        cancel.set()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        run = run_cli(
            [sys.executable, "-c", "print('done', flush=True)"],
            prompt="",
            workspace=tmp_path,
            settings=settings,
            cancel=cancel,
        )

        assert run.cancelled is True
        assert run.timed_out is False
        assert run.returncode == -1
        assert run.stdout == "done\n"

    def test_cancellation_outranks_the_nonzero_exit_its_own_kill_causes(self) -> None:
        """Killing the process is what makes the exit code non-zero.

        Classifying on the exit code first would report every stop as
        `external_error`, hiding the deliberate ones behind a fake failure.
        """

        run = CliRun("", "stderr noise", returncode=-9, timed_out=False, cancelled=True)
        outcome = finalize_outcome(ExternalRunOutcome(final_text=""), run, timeout_s=300.0)

        assert outcome.termination_reason == "cancelled"
        assert "returncode" not in outcome.provider_metadata

    def test_a_run_that_both_timed_out_and_was_cancelled_reports_cancelled(self) -> None:
        """Both flags can be set by a racing timer; the reason must be stable."""

        run = CliRun("", "", returncode=-1, timed_out=True, cancelled=True)
        outcome = finalize_outcome(ExternalRunOutcome(final_text=""), run, timeout_s=1.0)

        assert outcome.termination_reason == "cancelled"

    def test_a_cancelled_run_with_no_newline_keeps_nothing(self) -> None:
        """The kill can land before the first record ever completes."""

        def cancelled_runner(argv: list[str], **kwargs: Any) -> CliRun:
            del argv, kwargs
            return CliRun('{"partial"', "", -1, timed_out=False, cancelled=True)

        settings = CliSettings(cli="agent", runner=cancelled_runner)
        run = run_cli(["agent"], prompt="", workspace=Path("/tmp"), settings=settings)

        assert run.stdout == ""
        assert run.dropped_partial_record is True

    def test_a_process_that_exits_on_its_own_is_not_reported_as_cancelled(
        self, tmp_path: Path
    ) -> None:
        """The signal fires after the agent already finished.

        An implementation that checked the event after the wait loop, rather
        than checking whether the process finished first, would mislabel a
        completed run as stopped and discard its exit code.
        """

        cancel = threading.Event()
        # Long enough that the process is certainly done first.
        threading.Timer(2.0, cancel.set).start()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        run = run_cli(
            [sys.executable, "-c", "print('fast')"],
            prompt="",
            workspace=tmp_path,
            settings=settings,
            cancel=cancel,
        )

        assert run.cancelled is False
        assert run.returncode == 0
        assert run.stdout.strip() == "fast"

    def test_closed_standard_streams_do_not_disable_cancellation(self, tmp_path: Path) -> None:
        """Pipe EOF is not evidence that the direct process has exited."""

        cancel = threading.Event()
        timer = threading.Timer(0.2, cancel.set)
        timer.start()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        started = time.monotonic()
        try:
            run = run_cli(
                [
                    sys.executable,
                    "-c",
                    "import os,time; [os.close(fd) for fd in (0,1,2)]; time.sleep(120)",
                ],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=cancel,
            )
        finally:
            timer.cancel()
            timer.join()

        assert run.cancelled is True
        assert run.timed_out is False
        assert time.monotonic() - started < 5.0

    def test_closed_standard_streams_do_not_disable_timeout(self, tmp_path: Path) -> None:
        """An armed but unset cancellation signal still leaves the wall bound active."""

        settings = CliSettings(cli=sys.executable, timeout_s=0.2)

        started = time.monotonic()
        run = run_cli(
            [
                sys.executable,
                "-c",
                (
                    "import os,time; print('complete',flush=True); "
                    "[os.close(fd) for fd in (0,1,2)]; time.sleep(120)"
                ),
            ],
            prompt="",
            workspace=tmp_path,
            settings=settings,
            cancel=threading.Event(),
        )

        assert run.timed_out is True
        assert run.cancelled is False
        assert run.stdout == "complete\n"
        assert time.monotonic() - started < 5.0

    def test_cancel_drains_a_complete_record_already_in_the_pipe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Observing stop first must not discard bytes the child already flushed."""

        ready = tmp_path / "output-ready"
        real_popen = cli.subprocess.Popen

        def spawn_after_output_is_ready(*args: Any, **kwargs: Any) -> Any:
            process = real_popen(*args, **kwargs)
            deadline = time.monotonic() + 5.0
            while not ready.exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    process.kill()
                    process.wait()
                    raise AssertionError("child did not flush its record before the test deadline")
                time.sleep(0.01)
            return process

        monkeypatch.setattr(cli.subprocess, "Popen", spawn_after_output_is_ready)
        cancel = threading.Event()
        cancel.set()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        run = run_cli(
            [
                sys.executable,
                "-c",
                (
                    "import pathlib,sys,time; "
                    'print(\'{"type":"complete"}\', flush=True); '
                    "pathlib.Path(sys.argv[1]).touch(); time.sleep(120)"
                ),
                str(ready),
            ],
            prompt="",
            workspace=tmp_path,
            settings=settings,
            cancel=cancel,
        )

        assert run.cancelled is True
        assert run.stdout == '{"type":"complete"}\n'

    def test_a_failing_process_keeps_its_exit_code_while_a_signal_is_armed(
        self, tmp_path: Path
    ) -> None:
        """The cancel path must not swallow a real non-zero exit."""

        cancel = threading.Event()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        run = run_cli(
            [sys.executable, "-c", "import sys; sys.exit(3)"],
            prompt="",
            workspace=tmp_path,
            settings=settings,
            cancel=cancel,
        )

        assert run.cancelled is False
        assert run.returncode == 3

    def test_a_raising_communicate_is_not_hidden_by_the_helper_thread(self, tmp_path: Path) -> None:
        """An exception on the IO thread must reach the caller, not vanish."""

        cancel = threading.Event()
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)

        # A prompt that cannot be encoded makes communicate() raise inside the
        # worker. Swallowing it would turn a real defect into an empty stream.
        with pytest.raises(UnicodeEncodeError):
            run_cli(
                [sys.executable, "-c", "import sys; sys.stdin.read()"],
                prompt="\udcff",
                workspace=tmp_path,
                settings=settings,
                cancel=cancel,
            )


class TestInjectedRunnerCompatibility:
    """`CliSettings.runner` is public; an Environment-backed run must not break it."""

    def test_a_legacy_runner_survives_an_unset_signal(self, tmp_path: Path) -> None:
        """The real Environment-backed path, which the earlier test missed.

        Every Environment-backed session is handed a stop Event whether or not
        it is armed, so a check for "is the signal set" is not enough: the
        keyword still reaches a five-argument double and kills the run before
        the agent starts.
        """

        def legacy_runner(
            argv: list[str],
            *,
            prompt: str,
            workspace: Path,
            timeout_s: float,
            env: Any,
        ) -> CliRun:
            del argv, prompt, workspace, timeout_s, env
            return CliRun("ok\n", "", 0, timed_out=False)

        settings = CliSettings(cli="agent", runner=legacy_runner)

        run = run_cli(
            ["agent"],
            prompt="",
            workspace=tmp_path,
            settings=settings,
            cancel=threading.Event(),  # present, unset - exactly the real path
        )

        assert run.stdout == "ok\n"
        assert run.cancelled is False

    def test_a_legacy_runner_survives_an_armed_signal(self, tmp_path: Path) -> None:
        """It cannot honour the stop, but it must still run rather than raise."""

        def legacy_runner(
            argv: list[str], *, prompt: str, workspace: Path, timeout_s: float, env: Any
        ) -> CliRun:
            del argv, prompt, workspace, timeout_s, env
            return CliRun("ok\n", "", 0, timed_out=False)

        cancel = threading.Event()
        cancel.set()
        settings = CliSettings(cli="agent", runner=legacy_runner)

        run = run_cli(["agent"], prompt="", workspace=tmp_path, settings=settings, cancel=cancel)

        assert run.stdout == "ok\n"

    def test_a_runner_taking_kwargs_still_receives_the_signal(self, tmp_path: Path) -> None:
        seen: dict[str, Any] = {}

        def kwargs_runner(argv: list[str], **kwargs: Any) -> CliRun:
            del argv
            seen.update(kwargs)
            return CliRun("ok\n", "", 0, timed_out=False)

        cancel = threading.Event()
        settings = CliSettings(cli="agent", runner=kwargs_runner)

        run_cli(["agent"], prompt="", workspace=tmp_path, settings=settings, cancel=cancel)

        assert seen["cancel"] is cancel


class TestCancelledRunReclaimsResources:
    @_requires_waitid
    def test_cancel_during_descendant_drain_stops_the_group_immediately(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A leader exit does not give its same-group work a new grace period."""

        monkeypatch.setattr(cli, "_DRAIN_TIMEOUT_S", 2.0)
        cancel = threading.Event()
        pid_file = tmp_path / "cancel-drain.pid"
        heartbeat = tmp_path / "cancel-drain-heartbeat"
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)
        holder_code = (
            "import pathlib,sys,time\n"
            "path = pathlib.Path(sys.argv[1])\n"
            "while True:\n"
            "    path.write_text(str(time.monotonic_ns()))\n"
            "    time.sleep(0.01)\n"
        )
        agent_code = (
            "import pathlib,subprocess,sys,time\n"
            "heartbeat = pathlib.Path(sys.argv[2])\n"
            f"child = subprocess.Popen([sys.executable, '-c', {holder_code!r}, str(heartbeat)])\n"
            "while not heartbeat.exists():\n"
            "    time.sleep(0.01)\n"
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n')\n"
            "print('done', flush=True)\n"
        )
        real_popen = cli.subprocess.Popen
        stopper: threading.Thread | None = None
        exit_wait_failed = False

        def arm_cancel_after_direct_exit(*args: Any, **kwargs: Any) -> Any:
            nonlocal stopper, exit_wait_failed
            process = real_popen(*args, **kwargs)

            def stop_after_exit() -> None:
                nonlocal exit_wait_failed
                if not _wait_for_exit_without_reaping(process):
                    exit_wait_failed = True
                cancel.set()

            stopper = threading.Thread(target=stop_after_exit)
            stopper.start()
            return process

        monkeypatch.setattr(cli.subprocess, "Popen", arm_cancel_after_direct_exit)

        started = time.monotonic()
        try:
            run = run_cli(
                [sys.executable, "-c", agent_code, str(pid_file), str(heartbeat)],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=cancel,
            )
            assert stopper is not None
            stopper.join()
            elapsed = time.monotonic() - started
            time.sleep(0.1)
            stopped_value = heartbeat.read_text()
            time.sleep(0.1)
            assert heartbeat.read_text() == stopped_value
        finally:
            if stopper is not None:
                stopper.join()
            _kill_recorded_process(pid_file)

        assert exit_wait_failed is False
        assert run.cancelled is True
        assert run.timed_out is False
        assert run.stdout == "done\n"
        assert elapsed < 1.0

    @_requires_waitid
    def test_wall_timeout_remains_active_during_descendant_drain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A direct exit does not replace the invocation deadline with the drain bound."""

        monkeypatch.setattr(cli, "_DRAIN_TIMEOUT_S", 2.0)
        pid_file = tmp_path / "timeout-drain.pid"
        settings = CliSettings(cli=sys.executable, timeout_s=0.2)
        agent_code = (
            "import pathlib,subprocess,sys; "
            "child=subprocess.Popen([sys.executable,'-c',"
            "'import time; time.sleep(120)']); "
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n'); "
            "print('done',flush=True)"
        )
        real_popen = cli.subprocess.Popen

        def return_only_after_direct_exit(*args: Any, **kwargs: Any) -> Any:
            process = real_popen(*args, **kwargs)
            assert _wait_for_exit_without_reaping(process)
            return process

        monkeypatch.setattr(cli.subprocess, "Popen", return_only_after_direct_exit)

        started = time.monotonic()
        try:
            run = run_cli(
                [sys.executable, "-c", agent_code, str(pid_file)],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=threading.Event(),
            )
        finally:
            _kill_recorded_process(pid_file)

        assert run.cancelled is False
        assert run.timed_out is True
        assert run.stdout == "done\n"
        assert time.monotonic() - started < 1.0

    def test_timeout_reason_is_stable_when_cancel_arrives_during_final_drain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first observed stop reason cannot change while pipes are closing."""

        monkeypatch.setattr(cli, "_POST_KILL_DRAIN_TIMEOUT_S", 0.4)
        pid_file = tmp_path / "timeout-first-detached.pid"
        settings = CliSettings(cli=sys.executable, timeout_s=0.1)
        agent_code = (
            "import pathlib,subprocess,sys,time; "
            "child=subprocess.Popen([sys.executable,'-c',"
            "'import time; time.sleep(120)'],start_new_session=True); "
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n'); "
            "print('started',flush=True); time.sleep(120)"
        )
        real_popen = cli.subprocess.Popen

        def return_after_detached_pid_is_recorded(*args: Any, **kwargs: Any) -> Any:
            process = real_popen(*args, **kwargs)
            deadline = time.monotonic() + 5.0
            while _recorded_pid(pid_file) is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert _recorded_pid(pid_file) is not None
            return process

        monkeypatch.setattr(cli.subprocess, "Popen", return_after_detached_pid_is_recorded)
        cancel = threading.Event()
        timer = threading.Timer(0.2, cancel.set)
        timer.start()

        try:
            run = run_cli(
                [sys.executable, "-c", agent_code, str(pid_file)],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=cancel,
            )
        finally:
            timer.cancel()
            timer.join()
            _kill_recorded_process(pid_file)

        assert cancel.is_set() is True
        assert run.timed_out is True
        assert run.cancelled is False
        assert run.stdout == "started\n"

    @_requires_waitid
    def test_final_group_kill_keeps_late_complete_output_and_an_unreaped_leader(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The bounded drain must stay safe and preserve bytes flushed before kill."""

        monkeypatch.setattr(cli, "_DRAIN_TIMEOUT_S", 0.2)
        pid_file = tmp_path / "late-writer.pid"
        ready = tmp_path / "late-writer-ready"
        write_now = tmp_path / "write-now"
        written = tmp_path / "late-record-written"
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)
        holder_code = (
            "import pathlib,sys,time\n"
            "ready = pathlib.Path(sys.argv[1])\n"
            "write_now = pathlib.Path(sys.argv[2])\n"
            "written = pathlib.Path(sys.argv[3])\n"
            "print('early-complete-record', flush=True)\n"
            "ready.touch()\n"
            "while not write_now.exists():\n"
            "    time.sleep(0.01)\n"
            "print('late-complete-record', flush=True)\n"
            "written.touch()\n"
            "time.sleep(120)\n"
        )
        agent_code = (
            "import pathlib,subprocess,sys,time\n"
            f"child = subprocess.Popen([sys.executable, '-c', {holder_code!r}, "
            "sys.argv[2], sys.argv[3], sys.argv[4]])\n"
            "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    time.sleep(0.01)\n"
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n')\n"
            "print('agent-complete-record', flush=True)\n"
        )
        real_kill_process_group = cli._kill_process_group
        final_kill_seen = False

        def release_late_record_then_kill(process: Any) -> None:
            nonlocal final_kill_seen
            if not final_kill_seen:
                final_kill_seen = True
                # The leader must still be waitable here. Reaping it earlier
                # would let its PID/PGID be recycled before this group signal.
                assert process.returncode is None
                assert (
                    os.waitid(
                        os.P_PID,
                        process.pid,
                        os.WEXITED | os.WNOHANG | os.WNOWAIT,
                    )
                    is not None
                )
                write_now.touch()
                deadline = time.monotonic() + 5.0
                while not written.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert written.exists(), "pipe holder did not flush its late record"
            real_kill_process_group(process)

        monkeypatch.setattr(cli, "_kill_process_group", release_late_record_then_kill)

        try:
            run = run_cli(
                [
                    sys.executable,
                    "-c",
                    agent_code,
                    str(pid_file),
                    str(ready),
                    str(write_now),
                    str(written),
                ],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=threading.Event(),
            )
        finally:
            _kill_recorded_process(pid_file)

        assert final_kill_seen is True
        assert run.returncode == 0
        assert run.timed_out is False
        assert run.cancelled is False
        assert run.stdout.splitlines() == [
            "early-complete-record",
            "agent-complete-record",
            "late-complete-record",
        ]

    def test_a_finished_process_reclaims_same_group_pipe_holders(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A direct exit must not orphan background work AlphaApollo can still address."""

        monkeypatch.setattr(cli, "_DRAIN_TIMEOUT_S", 0.2)
        pid_file = tmp_path / "same-group.pid"
        heartbeat = tmp_path / "same-group-heartbeat"
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)
        holder_code = (
            "import pathlib,sys,time\n"
            "path = pathlib.Path(sys.argv[1])\n"
            "while True:\n"
            "    path.write_text(str(time.monotonic_ns()))\n"
            "    time.sleep(0.01)\n"
        )
        agent_code = (
            "import pathlib,subprocess,sys,time\n"
            "heartbeat = pathlib.Path(sys.argv[2])\n"
            f"child = subprocess.Popen([sys.executable, '-c', {holder_code!r}, str(heartbeat)])\n"
            "while not heartbeat.exists():\n"
            "    time.sleep(0.01)\n"
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n')\n"
            "print('done', flush=True)\n"
        )

        try:
            run = run_cli(
                [sys.executable, "-c", agent_code, str(pid_file), str(heartbeat)],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=threading.Event(),
            )
            pid = _recorded_pid(pid_file)
            assert pid is not None
            time.sleep(0.1)
            stopped_value = heartbeat.read_text()
            time.sleep(0.1)
            assert heartbeat.read_text() == stopped_value
        finally:
            _kill_recorded_process(pid_file)

        assert run.returncode == 0
        assert run.timed_out is False
        assert run.cancelled is False
        assert run.stdout.strip() == "done"

    def test_a_failed_process_bounds_lingering_pipes_and_keeps_its_exit_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A detached descendant cannot hide the direct process's real failure code."""

        monkeypatch.setattr(cli, "_DRAIN_TIMEOUT_S", 0.2)
        pid_file = tmp_path / "detached-failure.pid"
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)
        agent_code = (
            "import pathlib,subprocess,sys; "
            "child=subprocess.Popen([sys.executable,'-c',"
            "'import time; time.sleep(120)'],start_new_session=True); "
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n'); "
            "print('done',flush=True); sys.exit(3)"
        )

        started = time.monotonic()
        try:
            run = run_cli(
                [sys.executable, "-c", agent_code, str(pid_file)],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=threading.Event(),
            )
        finally:
            _kill_recorded_process(pid_file)

        assert run.returncode == 3
        assert run.timed_out is False
        assert run.cancelled is False
        assert run.stdout.strip() == "done"
        assert time.monotonic() - started < 5.0

    def test_a_detached_descendant_cannot_strand_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An agent's orphan can hold the pipe open after the agent is killed.

        Nothing may then block waiting for an EOF that will never arrive, and
        nothing may be left behind: across a batch, one stranded reader and its
        file descriptors per cancelled run is what exhausts the process.
        """

        monkeypatch.setattr(cli, "_DRAIN_TIMEOUT_S", 0.2)
        settings = CliSettings(cli=sys.executable, timeout_s=_UNREACHABLE_TIMEOUT_S)
        pid_files = [tmp_path / f"detached-{index}.pid" for index in range(3)]
        spawned: list[Any] = []
        real_popen = cli.subprocess.Popen

        def recording_popen(*args: Any, **kwargs: Any) -> Any:
            process = real_popen(*args, **kwargs)
            spawned.append(process)
            return process

        monkeypatch.setattr(cli.subprocess, "Popen", recording_popen)
        readiness_errors: list[Path] = []
        agent_code = (
            "import pathlib,subprocess,sys,time; "
            "child=subprocess.Popen([sys.executable,'-c',"
            "'import time; time.sleep(120)'],start_new_session=True); "
            "print('started',flush=True); "
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n'); time.sleep(120)"
        )

        try:
            for pid_file in pid_files:
                cancel = threading.Event()

                def cancel_after_pid_is_recorded(event: threading.Event, path: Path) -> None:
                    deadline = time.monotonic() + 5.0
                    while _recorded_pid(path) is None and time.monotonic() < deadline:
                        time.sleep(0.01)
                    if _recorded_pid(path) is None:
                        readiness_errors.append(path)
                    event.set()

                stopper = threading.Thread(
                    target=cancel_after_pid_is_recorded, args=(cancel, pid_file)
                )
                stopper.start()
                started = time.monotonic()
                try:
                    # start_new_session puts the descendant outside the agent's
                    # process group while it keeps the inherited output pipes.
                    run = run_cli(
                        [sys.executable, "-c", agent_code, str(pid_file)],
                        prompt="",
                        workspace=tmp_path,
                        settings=settings,
                        cancel=cancel,
                    )
                finally:
                    stopper.join()
                elapsed = time.monotonic() - started

                assert pid_file not in readiness_errors
                assert run.cancelled is True
                # Must not wait for an EOF the orphan will never send.
                assert elapsed < 5.0
                # What the agent managed to say before the stop is still the record.
                assert "started" in run.stdout
        finally:
            for pid_file in pid_files:
                _kill_recorded_process(pid_file)

        # The direct children were reaped and every local end of their pipes was
        # closed; the deliberately detached grandchildren were cleaned above.
        assert all(process.poll() is not None for process in spawned)
        assert all(
            stream is None or stream.closed
            for process in spawned
            for stream in (process.stdin, process.stdout, process.stderr)
        )
