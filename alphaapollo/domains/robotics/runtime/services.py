"""Bounded lifecycle for explicitly owned robotics services."""

import json
import os
import select
import signal
import subprocess
import sys
import threading
from contextlib import ExitStack
from pathlib import Path

_SUPERVISOR = Path(__file__).with_name("_service_supervisor.py").resolve()
_START_TIMEOUT_S = 15
_CORE_REQUIRED = "Isolated Robotics services require AlphaCore process group API v3"


class _OwnedService:
    """Observe the supervisor, which alone can signal and reap the service."""

    def __init__(self, shutdown_timeout_s):
        self._shutdown_timeout_s = shutdown_timeout_s
        self._supervisor = None
        self._control = None
        self._alive = None
        self.pid = None
        self.returncode = None
        self._error = None
        self._startup_reply = {}

    def start(self, command, *, log, env):
        try:
            from alphacore.execution import owned_process
        except ImportError as exc:
            raise RuntimeError(_CORE_REQUIRED) from exc

        if getattr(owned_process, "PROCESS_GROUP_API_VERSION", 1) < 3:
            raise RuntimeError(_CORE_REQUIRED)
        if isinstance(command, (str, bytes, os.PathLike)):
            command = (command,)
        with ExitStack() as setup:
            control_reader, control_writer = os.pipe()
            setup.callback(os.close, control_reader)
            # Keep this FD independent of Popen. Startup interruption must close
            # it even if subprocess internals still retain the supervisor.
            self._control = os.fdopen(control_writer, "wb", buffering=0)
            alive_reader, alive_writer = os.pipe()
            setup.callback(os.close, alive_writer)
            self._alive = os.fdopen(alive_reader, "rb", buffering=0)
            self._supervisor = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(_SUPERVISOR),
                    str(os.getpid()),
                    str(alive_writer),
                    str(self._shutdown_timeout_s),
                    *command,
                ],
                stdin=control_reader,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                pass_fds=(alive_writer,),
                start_new_session=True,
                env=env,
            )
        self._wait_started()

    def _wait_started(self):
        output = self._supervisor.stdout
        if not select.select([output], [], [], _START_TIMEOUT_S)[0]:
            raise RuntimeError("Timed out waiting for the service supervisor to start its child")
        line = output.readline()
        reply = json.loads(line) if line else {}
        if "pid" in reply:
            self.pid = reply["pid"]
            return
        self._startup_reply = reply
        if reply.get("errno") is not None:
            raise OSError(reply["errno"], reply["error"], reply.get("filename"))
        raise RuntimeError(
            reply.get("error", "Service supervisor exited before starting its child")
        )

    def _read_result(self):
        if self.returncode is not None:
            return
        self._alive.close()
        with self._supervisor.stdout as output:
            result = self._startup_reply
            for line in output:
                result = json.loads(line)
        if "returncode" in result:
            self.returncode = result["returncode"]
        elif result.get("stopped"):
            # No child exit code is available on explicit cancellation.
            self.returncode = 0
        else:
            self.returncode = self._supervisor.returncode or 1
            if self.pid is not None or result.get("cleanup_unconfirmed") or "error" not in result:
                self._error = result.get(
                    "error", "Service supervisor did not confirm owned cleanup"
                )

    def poll(self):
        if self._supervisor.poll() is not None:
            self._read_result()
        return self.returncode

    def is_running(self):
        if self._alive is None or self._alive.closed:
            return False
        if select.select([self._alive], [], [], 0)[0]:
            # EOF is sent at child exit, before potentially long group settlement.
            self._alive.close()
            return False
        return True

    def close(self):
        if self._control is not None:
            self._control.close()
        if self._supervisor is None:
            if self._alive is not None:
                self._alive.close()
            return
        # Leave the owner alive on timeout so it can finish and a close can be retried.
        self._supervisor.wait(timeout=self._shutdown_timeout_s + 6)
        self._read_result()
        if self._error is not None:
            raise RuntimeError(self._error)


def service_is_running(process):
    """Handle both an isolated service and a launcher in a caller-owned group."""
    if isinstance(process, _OwnedService):
        return process.is_running()
    return process.poll() is None


def _parent_death_signal():
    """``preexec_fn`` arming PR_SET_PDEATHSIG, or None where it would be wrong or unavailable.

    The kernel sends the signal when the forking *thread* exits, so it is armed only for spawns
    from the main thread: a service started on an executor thread must outlive that thread. The
    scheduler owns the task process group regardless of the spawning thread.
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

    @property
    def active(self):
        return bool(self._processes)

    def spawn(self, directory, name, command):
        env = {
            **os.environ,
            "no_proxy": "127.0.0.1,localhost,::1",
            "NO_PROXY": "127.0.0.1,localhost,::1",
        }
        path = Path(directory) / f"{name}.log"
        if not self.isolate_processes:
            with path.open("wb") as log:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    preexec_fn=_parent_death_signal(),
                    env=env,
                )
            self._processes.append((name, process))
            return process
        process = _OwnedService(self.shutdown_timeout_s)
        entry = (name, process)
        self._processes.append(entry)
        try:
            with path.open("wb") as log:
                process.start(command, log=log, env=env)
        except BaseException as exc:
            try:
                process.close()
            except Exception as cleanup:
                raise RuntimeError(f"{name}: unable to settle failed startup: {cleanup}") from exc
            self._processes.remove(entry)
            raise
        return process

    def close(self):
        errors = []
        pending = []
        for name, process in reversed(self._processes):
            try:
                if self.isolate_processes:
                    process.close()
                    continue
                # Task children share their evaluator's process group. The
                # scheduler alone owns the group and its descendant cleanup.
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=self.shutdown_timeout_s)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            except Exception as exc:
                pending.append((name, process))
                errors.append(f"{name}: {exc}")
        self._processes[:] = reversed(pending)
        if errors:
            raise RuntimeError(f"Service cleanup failed: {errors}")
