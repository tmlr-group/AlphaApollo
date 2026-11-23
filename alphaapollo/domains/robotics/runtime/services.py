"""Bounded lifecycle for explicitly owned robotics service process groups."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from alphacore.execution.process_group import signal_process_group

# Sidecar run for every service: once the harness process is gone (even SIGKILLed) it stops the
# service's process group the way close() would, TERM and after the shutdown timeout KILL.
# argv: harness pid, service pgid, shutdown timeout. It exits by itself once the group is empty.
WATCHDOG = """
import os, signal, sys, time
harness, pgid, timeout = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])

def alive():
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True

while os.getppid() == harness:
    if not alive():
        sys.exit(0)
    time.sleep(0.2)
try:
    os.killpg(pgid, signal.SIGTERM)
except ProcessLookupError:
    sys.exit(0)
end = time.monotonic() + timeout
while alive() and time.monotonic() < end:
    time.sleep(0.1)
try:
    os.killpg(pgid, signal.SIGKILL)
except ProcessLookupError:
    pass
"""


def _parent_death_signal():
    """``preexec_fn`` arming PR_SET_PDEATHSIG, or None where it would be wrong or unavailable.

    The kernel sends the signal when the forking *thread* exits, so it is armed only for spawns
    from the main thread: a service started on an executor thread must outlive that thread. The
    watchdog sidecar covers every spawn regardless of thread.
    """
    if threading.current_thread() is not threading.main_thread():
        return None
    try:
        import ctypes

        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):  # not Linux
        return None
    harness = os.getpid()

    def arm():
        prctl(1, int(signal.SIGTERM), 0, 0, 0)  # PR_SET_PDEATHSIG
        if os.getppid() != harness:  # the harness died before the signal was armed
            os.kill(os.getpid(), signal.SIGTERM)

    return arm


class ManagedProcesses:
    """Own service launchers and, by default, their process groups.

    With isolate_processes=False, the caller must own and tear down the current
    process group; close() terminates individual launchers without killing that caller.
    """

    def __init__(self, *, shutdown_timeout_s, isolate_processes=True):
        self.shutdown_timeout_s = shutdown_timeout_s
        self.isolate_processes = isolate_processes
        self._processes = []
        self._watchdogs = []

    @property
    def active(self):
        return bool(self._processes)

    def spawn(self, directory, name, command):
        log = (Path(directory) / f"{name}.log").open("wb")
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=self.isolate_processes,
                preexec_fn=_parent_death_signal(),
                env={
                    **os.environ,
                    "no_proxy": "127.0.0.1,localhost,::1",
                    "NO_PROXY": "127.0.0.1,localhost,::1",
                },
            )
        finally:
            log.close()
        self._processes.append((name, process))
        if self.isolate_processes:
            # A shared group belongs to the caller, whose scheduler already reaps it.
            self._watch(process)
        return process

    def _watch(self, process):
        """Start the parent-death watchdog for ``process``'s group (its own session, so the
        service's process group holds only the service)."""
        try:
            watchdog = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    WATCHDOG,
                    str(os.getpid()),
                    str(process.pid),
                    str(self.shutdown_timeout_s),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except BaseException:
            try:
                signal_process_group(process, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            self._processes.pop()
            raise
        self._watchdogs.append(watchdog)

    def close(self):
        errors = []
        for name, process in reversed(self._processes):
            try:
                if not self.isolate_processes:
                    # Task children share their evaluator's process group. The
                    # parent scheduler kills remaining descendants even if the
                    # evaluator crashes before this local cleanup can run.
                    if process.poll() is None:
                        process.terminate()
                    try:
                        process.wait(timeout=self.shutdown_timeout_s)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                    continue
                try:
                    signal_process_group(process, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + self.shutdown_timeout_s
                while time.monotonic() < deadline:
                    process.poll()  # Reap the launcher, but also wait for its descendants.
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.1)
                else:
                    # A launcher can exit before an Isaac child that ignores
                    # SIGTERM. Reaping only the launcher would leak that child.
                    try:
                        signal_process_group(process, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait(timeout=5)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        self._processes.clear()
        for watchdog in self._watchdogs:  # the services are gone; the harness is alive
            try:
                watchdog.kill()
                watchdog.wait(timeout=5)
            except Exception as exc:
                errors.append(f"watchdog: {exc}")
        self._watchdogs.clear()
        if errors:
            raise RuntimeError(f"Service cleanup failed: {errors}")
