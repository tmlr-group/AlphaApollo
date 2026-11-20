"""Bounded lifecycle for explicitly owned robotics service process groups."""

import os
import signal
import subprocess
import time
from pathlib import Path

from alphacore.execution.process_group import signal_process_group


class ManagedProcesses:
    """Own service launchers and, by default, their process groups.

    With isolate_processes=False, the caller must own and tear down the current
    process group; close() terminates individual launchers without killing that caller.
    """

    def __init__(self, *, shutdown_timeout_s, isolate_processes=True):
        self.shutdown_timeout_s = shutdown_timeout_s
        self.isolate_processes = isolate_processes
        self._processes = []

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
                env={
                    **os.environ,
                    "no_proxy": "127.0.0.1,localhost,::1",
                    "NO_PROXY": "127.0.0.1,localhost,::1",
                },
            )
        finally:
            log.close()
        self._processes.append((name, process))
        return process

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
        if errors:
            raise RuntimeError(f"Service cleanup failed: {errors}")
