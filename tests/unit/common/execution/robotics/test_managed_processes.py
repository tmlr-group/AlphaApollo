"""Managed robotics services must not outlive the harness that started them."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.runtime.services import ManagedProcesses

REPO = Path(__file__).resolve().parents[5]

# A stand-in harness: starts a service (a long sleep with a child of its own) through
# ManagedProcesses, from the main thread or from a short-lived worker thread, prints the
# service's pgid, then waits to be killed.
HARNESS = """
import sys, threading, time
from alphaapollo.domains.robotics.runtime.services import ManagedProcesses
processes = ManagedProcesses(shutdown_timeout_s=1)
service = [sys.executable, "-c",
           "import subprocess, sys, time; "
           "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)']); "
           "time.sleep(300)"]
box = []
if sys.argv[1] == "thread":
    thread = threading.Thread(target=lambda: box.append(processes.spawn(sys.argv[2], "s", service)))
    thread.start()
    thread.join()  # the spawning thread is gone; the service must keep running
else:
    box.append(processes.spawn(sys.argv[2], "s", service))
time.sleep(0.5)
print(box[0].pid, box[0].poll(), flush=True)
time.sleep(300)
"""


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_gone(pgid, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _group_alive(pgid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process semantics")
@pytest.mark.parametrize("spawner", ["main", "thread"])
def test_sigkilled_harness_takes_its_services_down(tmp_path, spawner):
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")])
    )
    harness = subprocess.Popen(
        [sys.executable, "-c", HARNESS, spawner, str(tmp_path)],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    pgid = None
    try:
        pid, status = harness.stdout.readline().split()
        pgid = int(pid)
        assert status == "None"  # still running after its spawning thread exited
        assert _group_alive(pgid)
        harness.send_signal(signal.SIGKILL)
        harness.wait(timeout=10)
        assert _wait_gone(pgid, 10), "service outlived its SIGKILLed harness"
    finally:
        if harness.poll() is None:
            harness.kill()
            harness.wait()
        if pgid is not None and _group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)


def test_close_stops_service_and_watchdog(tmp_path):
    processes = ManagedProcesses(shutdown_timeout_s=1)
    service = processes.spawn(tmp_path, "s", [sys.executable, "-c", "import time; time.sleep(300)"])
    (watchdog,) = processes._watchdogs
    assert watchdog.poll() is None
    processes.close()
    assert service.poll() is not None and watchdog.poll() is not None
    assert processes._watchdogs == []
