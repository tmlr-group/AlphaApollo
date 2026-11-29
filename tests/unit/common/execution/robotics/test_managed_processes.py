"""Managed robotics services must not outlive the harness that started them."""

import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.runtime import services
from alphaapollo.domains.robotics.runtime.services import ManagedProcesses

REPO = Path(__file__).resolve().parents[5]
pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="POSIX ownership")

# A stand-in harness: starts a service (a long sleep with a child of its own) through
# ManagedProcesses, from the main thread or from a short-lived worker thread, prints the
# service's pgid, then waits to be killed.
HARNESS = """
import os, sys, threading, time
from alphaapollo.domains.robotics.runtime.services import ManagedProcesses
processes = ManagedProcesses(shutdown_timeout_s=1)
service = [sys.executable, "-c",
           "import subprocess, sys, time; "
           "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)']); "
           "time.sleep(10)"]
box = []
if sys.argv[1] == "thread":
    thread = threading.Thread(target=lambda: box.append(processes.spawn(sys.argv[2], "s", service)))
    thread.start()
    thread.join()  # the spawning thread is gone; the service must keep running
else:
    box.append(processes.spawn(sys.argv[2], "s", service))
if sys.argv[1] == "fork" and os.fork() == 0:
    time.sleep(8)  # Keeps a copy of the harness's pipe open after it dies.
    os._exit(0)
time.sleep(0.5)
print(box[0].pid, box[0].poll(), flush=True)
time.sleep(300)
"""


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Darwin can report this while the group is waiting to be reaped.
        pass
    return True


def _wait_gone(pgid, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _group_alive(pgid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("spawner", ["main", "thread", "fork"])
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
    try:
        assert select.select([harness.stdout], [], [], 5)[0], "harness did not start its service"
        pid, status = harness.stdout.readline().split()
        pgid = int(pid)
        assert status == "None"  # still running after its spawning thread exited
        assert _group_alive(pgid)
        harness.send_signal(signal.SIGKILL)
        harness.wait(timeout=10)
        assert _wait_gone(pgid, 5), "service outlived its SIGKILLed harness"
    finally:
        if harness.poll() is None:
            harness.kill()
            harness.wait()
        harness.stdout.close()


def test_close_stops_service_and_supervisor(tmp_path):
    processes = ManagedProcesses(shutdown_timeout_s=1)
    service = processes.spawn(tmp_path, "s", [sys.executable, "-c", "import time; time.sleep(300)"])
    try:
        assert service.poll() is None
        assert _group_alive(service.pid)
        processes.close()
        assert service.poll() is not None
        assert not _group_alive(service.pid)
        assert not processes.active
    finally:
        processes.close()


def test_missing_executable_preserves_error_and_releases_supervisor(tmp_path):
    processes = ManagedProcesses(shutdown_timeout_s=0.1)
    with pytest.raises(FileNotFoundError, match="missing-service"):
        processes.spawn(tmp_path, "missing", [tmp_path / "missing-service"])
    assert not processes.active
    processes.close()


def test_interrupted_start_settles_the_started_service(tmp_path, monkeypatch):
    processes = ManagedProcesses(shutdown_timeout_s=0.1)
    command = [sys.executable, "-c", "import time; time.sleep(10)"]
    wait_started = services._OwnedService._wait_started
    launches = []

    def interrupt(service):
        wait_started(service)
        launches.append(service.pid)
        raise KeyboardInterrupt

    monkeypatch.setattr(services._OwnedService, "_wait_started", interrupt)
    with pytest.raises(KeyboardInterrupt):
        processes.spawn(tmp_path, "s", command)
    assert len(launches) == 1
    assert not _group_alive(launches[0])
    assert not processes.active


def test_service_observer_preserves_signal_exit_status(tmp_path):
    processes = ManagedProcesses(shutdown_timeout_s=0.1)
    command = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"]
    service = processes.spawn(tmp_path, "s", command)
    try:
        deadline = time.monotonic() + 5
        while service.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert service.returncode == -signal.SIGTERM
    finally:
        processes.close()


def test_borrowed_group_closes_only_its_launcher(tmp_path):
    command = [sys.executable, "-c", "import time; time.sleep(10)"]
    processes = ManagedProcesses(shutdown_timeout_s=1, isolate_processes=False)
    other = subprocess.Popen(command)
    try:
        service = processes.spawn(tmp_path, "s", command)
        assert os.getpgid(service.pid) == os.getpgrp()
        processes.close()
        assert service.poll() is not None
        assert other.poll() is None
    finally:
        processes.close()
        if other.poll() is None:
            other.terminate()
        other.wait(timeout=5)
