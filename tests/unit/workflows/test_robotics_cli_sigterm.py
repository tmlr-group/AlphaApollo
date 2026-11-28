"""SIGTERM to the robotics command unwinds the run, so its owned services are released."""

from __future__ import annotations

import subprocess
import sys

import pytest

CHILD = r"""
import os, signal, sys, time
import alphacore_cli.robotics as cli
from alphaapollo.workflows import robotics

marker = sys.argv[1]

def run(argv):
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(30)
    finally:
        # Stands in for the run's context managers that stop the worker, Pi and container.
        with open(marker, "w") as handle:
            handle.write("released")
    return 0

cli.main = run
try:
    robotics.main([])
except KeyboardInterrupt:
    sys.exit(143)
"""


def test_sigterm_unwinds_the_run_and_restores_the_handler(tmp_path):
    marker = tmp_path / "released"
    completed = subprocess.run(
        [sys.executable, "-c", CHILD, str(marker)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 143, completed.stderr
    assert marker.read_text() == "released"


def test_sigterm_handler_is_restored_after_the_command(monkeypatch):
    import signal

    import alphacore_cli.robotics as cli

    from alphaapollo.workflows import robotics

    before = signal.getsignal(signal.SIGTERM)
    seen = []
    monkeypatch.setattr(
        cli, "main", lambda argv: seen.append(signal.getsignal(signal.SIGTERM)) or 0
    )
    assert robotics.main([]) == 0
    assert seen and seen[0] is not before
    assert signal.getsignal(signal.SIGTERM) is before


OWNED_CHILD = r"""
import os, signal, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from alphaapollo.workflows import robotics

root = Path(sys.argv[1])
repeat = sys.argv[2] == "repeat"

def evaluate(config, **kwargs):
    worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (root / "pid").write_text(str(worker.pid))
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("SIGTERM did not interrupt")
    finally:
        (root / "entered").write_text("entered")
        if repeat:
            os.kill(os.getpid(), signal.SIGTERM)
        worker.terminate()
        worker.wait(timeout=5)
        (root / "released").write_text("released")

robotics.load_configured_robotics = lambda *a, **k: SimpleNamespace(
    execution=SimpleNamespace(resume=True)
)
robotics.run_robotics_evaluation = evaluate
previous = signal.getsignal(signal.SIGTERM)
# Keep the installed Core CLI main: it owns argument parsing and cancellation handling.
result = robotics.main(["--config", "synthetic-owned-worker.yaml"])
assert signal.getsignal(signal.SIGTERM) == previous
raise SystemExit(result)
"""


@pytest.mark.parametrize("repeat", [False, True])
def test_sigterm_finishes_owned_worker_cleanup_through_core_cli(tmp_path, repeat):
    import os
    import signal
    import time

    pid = None
    try:
        completed = subprocess.run(
            [sys.executable, "-c", OWNED_CHILD, str(tmp_path), "repeat" if repeat else "once"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        pid = int((tmp_path / "pid").read_text())
        assert completed.returncode in {130, 143}, completed.stderr
        assert (tmp_path / "entered").read_text() == "entered"
        assert (tmp_path / "released").read_text() == "released"
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        # A regression must not leave the deliberately isolated test worker behind.
        if pid is None and (tmp_path / "pid").exists():
            pid = int((tmp_path / "pid").read_text())
        if pid is not None:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("test worker survived final cleanup")
