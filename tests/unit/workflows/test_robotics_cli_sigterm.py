"""SIGTERM to the robotics command unwinds the run, so its owned services are released."""

from __future__ import annotations

import subprocess
import sys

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
