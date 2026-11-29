"""Runs one shell command inside the episode container and leaves nothing behind.

    python -I -S -B -u /opt/shell-runner.py      (request: one JSON line on stdin)

The host starts this fixed program with ``podman exec -i``. The command's
stdout and stderr share this process's stdout; the last line this process
writes to stderr is the status record. This process is undumpable, so the
command (same user) cannot reach its stderr through /proc; the host still
trusts the record only for a call that ended normally and checks from outside
that nothing survived (episode_workspace._finish_bash). stdin stays open after the request
line: when the host closes it (timeout, output limit, cancellation) the
command is stopped.

Whatever the command started is killed before this process exits: every
process in the container except this one and the container's init. Only one
workspace call runs at a time, so nothing else is running there. Outside the
episode container (tests) only the command's own process group is killed.
"""

import json
import os
import resource
import select
import signal
import subprocess
import sys
import time

STATUS_PREFIX = "APOLLO-SHELL-STATUS "
MAX_REQUEST_BYTES = 262144
SHELLS = ("/bin/bash", "/usr/bin/bash", "/bin/sh")
# The command's whole environment: nothing is inherited from the host or from
# the container's own configuration.
BASE_ENVIRONMENT = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/tmp",
    "TMPDIR": "/tmp",
    "LANG": "C.UTF-8",
    "TERM": "dumb",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
}
# Thread pools of numpy, OpenCV and numexpr: without a cap one import of numpy, cv2
# and scipy starts hundreds of threads and fails under the process limit.
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
    "NUMEXPR_NUM_THREADS",
)
_REAP_SECONDS = 5.0
# Without the pids and memory cgroup controllers this runner itself bounds the
# container: it samples the tasks (processes and threads) and the resident memory
# of every process in the container this often and stops the command past either.
_WATCH_SECONDS = 0.1
# RLIMIT_NPROC stays as a backstop against a fork faster than the sampling. Its
# count is not per container (tasks entering by `podman exec` count for the
# rootless user namespace, shared by all containers of the user), so it is set
# this many times above the container's own limit. It is left out where the
# container's user is the engine user itself (see shares_host_user).
NPROC_BACKSTOP_FACTOR = 4
# Longest runner failure text sent to the host.
_MAX_ERROR_CHARS = 300
_PAGE = os.sysconf("SC_PAGE_SIZE")


def environment(extra, threads):
    env = dict(BASE_ENVIRONMENT)
    env.update(dict.fromkeys(_THREAD_VARIABLES, str(max(1, int(threads)))))
    env.update(extra)
    return env


def apply_limits(limits):
    """Lower this process's limits; the command and its children inherit them.

    ``processes`` and ``address_space`` are sent only when the engine cannot
    enforce cgroup limits. Without CAP_SYS_RESOURCE a lowered hard limit
    cannot be raised again.
    """

    applied = {}
    shared = shares_host_user()
    for key, name, factor in (
        ("file_size", "RLIMIT_FSIZE", 1),
        ("address_space", "RLIMIT_AS", 1),
        ("processes", "RLIMIT_NPROC", NPROC_BACKSTOP_FACTOR),
    ):
        value = limits.get(key)
        if value is not None and key == "processes" and shared:
            # The count would include every process and thread of the host user
            # (a simulator alone has hundreds), so no fork could succeed.
            applied["nproc_backstop"] = None
            applied["nproc_backstop_skipped"] = "container user is the host user"
            continue
        if value is not None:
            value = int(value) * factor
            resource.setrlimit(getattr(resource, name), (value, value))
            applied[key if factor == 1 else "nproc_backstop"] = value
    for key in ("processes", "memory"):
        if limits.get(key) is not None:
            applied["watched_" + key] = int(limits[key])
    cpus = limits.get("cpu_affinity")
    if cpus is not None:
        allowed = sorted(os.sched_getaffinity(0))
        start = int(limits.get("cpu_offset", 0)) % len(allowed)
        chosen = {allowed[(start + index) % len(allowed)] for index in range(int(cpus))}
        os.sched_setaffinity(0, chosen)
        applied["cpu_affinity"] = sorted(chosen)
    return applied


def shares_host_user(path="/proc/self/uid_map"):
    """True when this user namespace maps exactly one ID.

    Rootless Podman on a host without subordinate IDs for the user maps the
    container's user onto the engine user itself. RLIMIT_NPROC counts per real
    user, so it would then count every process and thread of that host user,
    not only those of the episode containers.
    """

    try:
        with open(path) as handle:
            rows = [line.split() for line in handle if line.strip()]
    except OSError:
        return False
    return len(rows) == 1 and len(rows[0]) == 3 and rows[0][2] == "1"


def cgroup_limits():
    """The cgroup v2 limits visible from inside, when the engine set any."""

    found = {}
    for name in ("pids.max", "memory.max", "cpu.max"):
        try:
            with open("/sys/fs/cgroup/" + name) as handle:
                found[name] = handle.read().strip()
        except OSError:
            continue
    return found


def become_undumpable():
    """Keep the command away from this process: no /proc/<runner>/fd, no ptrace.

    The command runs as the same user; without this it could write a status
    line of its own to this process's stderr. Its own execve makes it dumpable
    again, so only this runner is affected. Refuses to run without it.
    """

    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0 or libc.prctl(3, 0, 0, 0, 0) != 0:  # PR_SET/GET_DUMPABLE
        raise RuntimeError("the shell runner cannot make itself undumpable")


def become_subreaper():
    """Orphans of the command are re-parented to this process, which reaps them."""

    try:
        import ctypes

        return ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
    except Exception:  # noqa: BLE001 - init then keeps the zombies until the container stops
        return False


def container_usage():
    """Tasks (threads included) and resident bytes of every process in the
    container except init and this runner."""

    own, tasks, resident = os.getpid(), 0, 0
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) in (1, own):
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as handle:
                raw = handle.read()
        except OSError:
            continue  # exited meanwhile
        fields = raw[raw.rindex(b")") + 2 :].split()
        tasks += int(fields[17])  # num_threads
        resident += int(fields[21]) * _PAGE  # rss
    return tasks, resident


def other_processes():
    own = os.getpid()
    return sum(1 for name in os.listdir("/proc") if name.isdigit() and int(name) not in (1, own))


def in_episode_container():
    """True only in the episode container, where kill(-1) reaches nothing but the command."""

    return os.getuid() == 65532 and os.path.exists("/opt/workspace-reader.py")


def kill_everything_else(group):
    """Kill the command's process group and, in the container, every other process."""

    targets = [-group] if group else []
    if in_episode_container():
        targets.append(-1)
    for target in targets:
        try:
            os.kill(target, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def exit_code(status):
    code = os.waitstatus_to_exitcode(status)
    return code if code >= 0 else 128 - code


def run(request):
    started = time.monotonic()
    become_undumpable()
    limits = apply_limits(request.get("limits", {}))
    subreaper = become_subreaper()
    wake_read, wake_write = os.pipe()
    os.set_blocking(wake_write, False)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    signal.set_wakeup_fd(wake_write)
    shell = next((path for path in SHELLS if os.path.exists(path)), None)
    if shell is None:
        raise RuntimeError("the workspace image has no shell")
    child = subprocess.Popen(
        [shell, "-c", request["command"]],
        stdin=subprocess.DEVNULL,
        stdout=1,
        stderr=1,
        cwd="/workspace",
        env=environment(request.get("env", {}), request.get("threads", 1)),
        start_new_session=True,
    )
    try:
        poller = select.poll()
        poller.register(0, select.POLLIN | select.POLLHUP | select.POLLERR)
        poller.register(wake_read, select.POLLIN)
        code, stopped, exceeded = None, False, None
        watched = {
            key: int(value)
            for key, value in request.get("limits", {}).items()
            if key in ("processes", "memory") and value is not None
        }
        watching = bool(watched) and in_episode_container()
        while code is None and not stopped:
            if watching:
                tasks, resident = container_usage()
                if tasks > watched.get("processes", tasks):
                    exceeded, stopped = {"processes": tasks}, True
                    break
                if resident > watched.get("memory", resident):
                    exceeded, stopped = {"memory_bytes": resident}, True
                    break
            for descriptor, _ in poller.poll(int(_WATCH_SECONDS * 1000) if watching else 1000):
                if descriptor == 0:
                    stopped = True  # The host closed stdin: stop the command.
                else:
                    os.read(wake_read, 4096)
            while code is None:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if pid == 0:
                    break
                if pid == child.pid:
                    code = exit_code(status)
    except BaseException:
        kill_everything_else(child.pid)
        raise
    # The command is done or must stop; nothing it started may outlive the call.
    kill_everything_else(child.pid)
    deadline = time.monotonic() + _REAP_SECONDS
    while time.monotonic() < deadline:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            time.sleep(0.01)
            kill_everything_else(child.pid)
        elif pid == child.pid:
            code = exit_code(status)
    return {
        "exit_code": code,
        "stopped": stopped,
        "duration_s": round(time.monotonic() - started, 3),
        "shell": shell,
        "limits": limits,
        "cgroup": cgroup_limits(),
        "subreaper": subreaper,
        # Set when this runner stopped the command past the container's limits.
        "exceeded": exceeded,
        # Meaningful only where this process can see just the container.
        "processes_left": other_processes() if in_episode_container() else 0,
    }


def main():
    line = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
    if len(line) > MAX_REQUEST_BYTES or not line.endswith(b"\n"):
        raise ValueError("invalid shell request")
    request = json.loads(line)
    if not isinstance(request, dict) or not isinstance(request.get("command"), str):
        raise ValueError("invalid shell request")
    status = run(request)
    sys.stdout.flush()
    sys.stderr.write("\n" + STATUS_PREFIX + json.dumps(status) + "\n")


def entry():
    try:
        main()
    except Exception as error:  # noqa: BLE001 - reported to the host, which restarts the container
        kill_everything_else(0)
        # A status without an exit code: the host does not trust it for the command
        # (it restarts the container), but records and reports why the runner failed.
        reason = f"{type(error).__name__}: {error}"[:_MAX_ERROR_CHARS]
        sys.stderr.write(f"shell runner failed: {type(error).__name__}\n")
        sys.stderr.write(
            "\n" + STATUS_PREFIX + json.dumps({"exit_code": None, "runner_error": reason}) + "\n"
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    entry()
