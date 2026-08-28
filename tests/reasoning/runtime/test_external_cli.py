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


def _sleeper(seconds: int) -> list[str]:
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]


class TestCancellationStopsTheProcess:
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
    def test_a_detached_descendant_cannot_strand_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An agent's orphan can hold the pipe open after the agent is killed.

        Nothing may then block waiting for an EOF that will never arrive, and
        nothing may be left behind: across a batch, one stranded reader and its
        file descriptors per cancelled run is what exhausts the process.
        """

        monkeypatch.setattr(cli, "_DRAIN_TIMEOUT_S", 1.0)
        settings = CliSettings(cli="/bin/sh", timeout_s=_UNREACHABLE_TIMEOUT_S)
        before_fds = len(os.listdir("/proc/self/fd"))
        before_threads = len(threading.enumerate())

        for _ in range(3):
            cancel = threading.Event()
            threading.Timer(0.3, cancel.set).start()
            started = time.monotonic()
            # setsid puts the descendant in its own session, so the group kill
            # that ends the agent cannot reach it and it keeps stdout open. A
            # same-group background job would simply be killed alongside the
            # agent and would prove nothing.
            run = run_cli(
                ["/bin/sh", "-c", "echo started; setsid sleep 120 & sleep 120"],
                prompt="",
                workspace=tmp_path,
                settings=settings,
                cancel=cancel,
            )
            elapsed = time.monotonic() - started

            assert run.cancelled is True
            # Must not wait for an EOF the orphan will never send.
            assert elapsed < 30.0
            # What the agent managed to say before the stop is still the record.
            assert "started" in run.stdout

        # Three cancelled runs must not accumulate readers or descriptors.
        assert len(threading.enumerate()) <= before_threads + 1
        assert len(os.listdir("/proc/self/fd")) <= before_fds + 2
