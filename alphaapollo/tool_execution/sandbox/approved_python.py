"""One approved Python program in a disposable, networkless Docker container.

No host mounts, daemon socket, user environment or shell command enter the
container. The existing streaming runner bounds the client; explicit container
removal owns server-side cleanup even when that client times out or is stopped.
"""

import json
import os
import re
import shutil
import subprocess
import time
from urllib.parse import urlsplit

from alphaapollo.tool_execution.sandbox._podman.runner import streaming_runner

IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
LIMITS = {
    "network": "none",
    "host_mounts": False,
    "root_filesystem": "read-only",
    "user": "65534:65534",
    "memory_bytes": 268435456,
    "cpus": 1,
    "pids": 32,
    "workspace_bytes": 16777216,
    "timeout_s": 10,
    "capture_bytes": 65536,
}


def validate_image(image):
    if not isinstance(image, str) or not IMAGE_ID.fullmatch(image):
        raise ValueError(
            "Python requires a locally installed immutable Docker image ID (sha256:…)."
        )


def runtime(image, *, control=None):
    validate_image(image)
    executable = shutil.which("docker")
    if not executable:
        raise ValueError("Python execution requires the local Docker CLI and running daemon.")
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.path.expanduser("~")}

    def inspect(argv):
        timeout = 5
        if control is not None:
            remaining = control.remaining_seconds()
            if remaining is not None:
                timeout = min(timeout, remaining)
        try:
            result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Local Docker did not respond within five seconds.") from exc
        finally:
            if control is not None:
                control.check()
        if result.returncode:
            raise ValueError(
                "Local Docker or the registered Python image is unavailable. "
                "Start Docker and check the image."
            )
        return result.stdout.strip()

    # An explicit local endpoint lets isolated callers select their own engine
    # without changing the user's global Docker context. Never pass arbitrary
    # Docker configuration or credentials through the sanitized environment.
    host = os.environ.get("DOCKER_HOST")
    if not host:
        host = json.loads(
            inspect(
                [executable, "context", "inspect", "--format", "{{json .Endpoints.docker.Host}}"]
            )
        )
    if not isinstance(host, str) or any(ord(char) < 32 for char in host):
        raise ValueError("Python requires a local Unix-socket Docker endpoint.")
    endpoint = urlsplit(host)
    if (
        not host.startswith("unix:///")
        or endpoint.scheme != "unix"
        or endpoint.netloc
        or not endpoint.path.startswith("/")
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError(
            "Python requires a local Unix-socket Docker endpoint; remote engines are refused."
        )
    command = [executable, "--host", host]
    if inspect([*command, "image", "inspect", "--format", "{{.Id}}", image]) != image:
        raise ValueError("Registered Python image identity changed.")
    return command, env


def execute(code, image, command, env, control, timeout, name):
    control.check()
    remaining = control.remaining_seconds()
    create_timeout = 5 if remaining is None else min(5, remaining)
    started = time.monotonic()
    result = None
    cleanup = None
    try:
        create = streaming_runner(
            [
                *command,
                "create",
                "--name",
                name,
                "--pull=never",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user=65534:65534",
                "--memory=256m",
                "--memory-swap=256m",
                "--cpus=1",
                "--pids-limit=32",
                "--ulimit=nofile=64:64",
                "--log-driver=none",
                "--tmpfs=/workspace:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                "--workdir=/workspace",
                "--entrypoint=/usr/bin/timeout",
                image,
                "--signal=KILL",
                f"{timeout}s",
                "python",
                "-I",
                "-B",
                "-u",
                "-c",
                code,
            ],
            timeout_seconds=create_timeout,
            max_capture_bytes=4096,
            env=env,
        )
        try:
            if create.exit_code != 0:
                raise RuntimeError(
                    "Python container creation failed; no successful execution was recorded."
                )
        finally:
            _discard(create)
        control.check()
        remaining = control.remaining_seconds()
        remaining = timeout if remaining is None else min(timeout, remaining)
        if remaining <= 0:
            raise ValueError(
                "Task deadline expired during container setup; Python was not started."
            )
        result = streaming_runner(
            [*command, "start", "--attach", name],
            timeout_seconds=remaining,
            cancellation=control,
            max_capture_bytes=LIMITS["capture_bytes"],
            env=env,
        )
    finally:
        # Killing the CLI does not stop its container. Only this daemon response
        # establishes cleanup; a failed removal leaves the operation uncertain.
        unknown = "Python container cleanup is unconfirmed: " + name
        control.cleanup_errors.append(unknown)
        try:
            cleanup = streaming_runner(
                [*command, "rm", "--force", name],
                timeout_seconds=5,
                max_capture_bytes=4096,
                env=env,
            )
            _discard(cleanup)
            if cleanup.exit_code != 0:
                raise RuntimeError("Python container cleanup is unconfirmed; do not replay.")
            control.cleanup_errors.remove(unknown)
        except BaseException:
            if result:
                _discard(result)
            raise
    try:
        return {
            "stdout": result.stdout.encode()[:1024].decode(errors="ignore"),
            "stderr": result.stderr.encode()[:1024].decode(errors="ignore"),
            "exit_code": result.exit_code,
            "process_returncode": result.process_returncode,
            "timed_out": result.timed_out,
            "cancelled": result.cancelled,
            "output_limit_exceeded": result.output_limit_exceeded,
            "output_truncated": len(result.stdout.encode()) > 1024
            or len(result.stderr.encode()) > 1024,
            "container": name,
            "container_removed": True,
            "image_id": image,
            "elapsed_s": time.monotonic() - started,
        }
    finally:
        _discard(result)


def _discard(result):
    for path in (result.stdout_capture_path, result.stderr_capture_path):
        if path is not None:
            path.unlink(missing_ok=True)
