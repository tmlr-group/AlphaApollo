# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Run one external-agent CLI invocation in one rootless Podman container."""

from __future__ import annotations

import math
import os
import re
import selectors
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from alphaapollo.common.execution.sandbox.podman import (
    PodmanResult,
)
from alphaapollo.common.execution.sandbox.podman import (
    default_runner as default_podman_runner,
)
from alphaapollo.reasoning.runtime.external.bridge.container import (
    CONTAINER_ENVIRONMENT,
    CONTAINER_HOST,
    CONTAINER_WORKSPACE,
    project_container_invocation,
    validate_container_environment_endpoint,
)
from alphaapollo.reasoning.runtime.external.cli import CliRun

__all__ = ["PodmanCliRunner", "PodmanLauncherError"]

_CONTAINER_NAME_PREFIX = "alphaapollo-ext-"
_CONTAINER_HOME = "/tmp/alphaapollo-agent"
_CONTAINER_PATH = "/usr/local/bin:/usr/bin:/bin"
_CONTAINER_TMPFS = "/tmp:rw,nosuid,nodev,noexec,size=268435456,mode=1777"
_IMAGE_REFERENCE = re.compile(
    r"(?:sha256:[0-9a-f]{64}|[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64})\Z"
)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_FIXED_CONTAINER_ENV = frozenset({"HOME", "PATH", "LANG", CONTAINER_ENVIRONMENT})
_PODMAN_CONTROL_ENV_PREFIXES = (
    "CONTAINER_",
    "CONTAINERS_",
    "PODMAN_",
    "STORAGE_",
    "XDG_",
)
_PODMAN_CONTROL_ENV_NAMES = frozenset({"TMPDIR"})
_PODMAN_CLIENT_VERSION_FORMAT = "{{.Client.Version}}"
_PODMAN_VERSION = re.compile(r"(?P<major>[0-9]+)(?:\.[0-9]+)+(?:[-+][0-9A-Za-z.-]+)?\Z")
_PASTA_HOST_LOOPBACK_IP = "169.254.1.3"
_POLL_INTERVAL_S = 0.1
_DRAIN_TIMEOUT_S = 10.0
_IO_CHUNK_BYTES = 64 * 1024
_DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024 * 1024


class PodmanLauncherError(RuntimeError):
    """The selected Podman launcher could not uphold its execution contract."""


PodmanControlRunner = Callable[..., PodmanResult]


@dataclass(frozen=True, slots=True)
class _CommunicationResult:
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False
    output_limited: bool = False


@dataclass(frozen=True, slots=True)
class PodmanCliRunner:
    """A stateless, per-invocation Podman implementation of ``CliRunner``.

    The only host mount is the task workspace. Container names are unique, the
    root filesystem is read-only, ambient host environment is not forwarded,
    and cleanup completes inside this call because sessions do not own runner
    lifecycle hooks. Image environment is part of the immutable image contract.
    """

    image: str
    network: bool = False
    host_loopback: bool = False
    pass_env: Sequence[str] = ()
    memory_bytes: int | None = None
    cpus: float | None = None
    pids_limit: int = 256
    control_timeout_s: float = 5.0
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES
    _control_runner: PodmanControlRunner = field(
        default=default_podman_runner,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not _IMAGE_REFERENCE.fullmatch(self.image):
            raise ValueError(
                "podman image must be immutable: use sha256:<64 hex> or name@sha256:<64 hex>"
            )
        if not isinstance(self.network, bool):
            raise TypeError("podman network must be a bool")
        if not isinstance(self.host_loopback, bool):
            raise TypeError("podman host_loopback must be a bool")
        if self.host_loopback and not self.network:
            raise ValueError("podman host_loopback requires network=true")
        if isinstance(self.pass_env, (str, bytes)) or not isinstance(self.pass_env, Sequence):
            raise TypeError("podman pass_env must be a sequence of names")
        names = tuple(self.pass_env)
        if any(not isinstance(name, str) or not _ENV_NAME.fullmatch(name) for name in names):
            raise ValueError("podman pass_env entries must be environment variable names")
        if len(set(names)) != len(names):
            raise ValueError("podman pass_env entries must be unique")
        fixed = sorted(set(names) & _FIXED_CONTAINER_ENV)
        if fixed:
            raise ValueError(f"podman pass_env cannot override launcher-owned variables: {fixed}")
        control = sorted(
            name
            for name in names
            if name in _PODMAN_CONTROL_ENV_NAMES or name.startswith(_PODMAN_CONTROL_ENV_PREFIXES)
        )
        if control:
            raise ValueError(f"podman pass_env cannot include Podman control variables: {control}")
        if self.memory_bytes is not None and (
            isinstance(self.memory_bytes, bool)
            or not isinstance(self.memory_bytes, int)
            or self.memory_bytes <= 0
        ):
            raise ValueError("podman memory_bytes must be a positive integer when provided")
        if self.cpus is not None and (
            isinstance(self.cpus, bool)
            or not isinstance(self.cpus, (int, float))
            or not math.isfinite(float(self.cpus))
            or self.cpus <= 0
        ):
            raise ValueError("podman cpus must be a finite positive number when provided")
        if (
            isinstance(self.pids_limit, bool)
            or not isinstance(self.pids_limit, int)
            or self.pids_limit <= 0
        ):
            raise ValueError("podman pids_limit must be a positive integer")
        if (
            isinstance(self.control_timeout_s, bool)
            or not isinstance(self.control_timeout_s, (int, float))
            or not math.isfinite(float(self.control_timeout_s))
            or self.control_timeout_s <= 0
        ):
            raise ValueError("podman control_timeout_s must be a finite positive number")
        if (
            isinstance(self.max_output_bytes, bool)
            or not isinstance(self.max_output_bytes, int)
            or self.max_output_bytes <= 0
        ):
            raise ValueError("podman max_output_bytes must be a positive integer")
        if not callable(self._control_runner):
            raise TypeError("podman control runner must be callable")
        object.__setattr__(self, "pass_env", names)
        if self.cpus is not None:
            object.__setattr__(self, "cpus", float(self.cpus))
        object.__setattr__(self, "control_timeout_s", float(self.control_timeout_s))

    def __call__(
        self,
        argv: Sequence[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: Mapping[str, str] | None,
        cancel: threading.Event | None = None,
    ) -> CliRun:
        """Execute ``argv`` without a shell and preserve one bounded JSONL stream."""

        command = _validate_invocation(argv, prompt, workspace, timeout_s, env, cancel)
        if cancel is not None and cancel.is_set():
            return CliRun("", "", returncode=-1, timed_out=False, cancelled=True)

        host_workspace = workspace.resolve(strict=True)
        projected = project_container_invocation(
            command,
            env,
            workspace=host_workspace,
            pass_env=self.pass_env,
            host_loopback=self.host_loopback,
        )
        container_name = f"{_CONTAINER_NAME_PREFIX}{uuid.uuid4().hex[:16]}"
        process_env = _podman_process_environment(
            projected.environment,
            projected.forwarded_env,
        )
        process: subprocess.Popen[bytes] | None = None
        primary_error: BaseException | None = None
        try:
            validate_container_environment_endpoint(host_workspace)
            podman_argv = self._podman_argv(
                container_name,
                host_workspace,
                projected.argv,
                projected.forwarded_env,
            )
            try:
                try:
                    process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                        podman_argv,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=process_env,
                        start_new_session=True,
                    )
                except OSError as exc:
                    raise PodmanLauncherError(
                        "Podman launcher was selected but the podman process could not start"
                    ) from exc
                communication = self._communicate(
                    process,
                    prompt,
                    timeout_s=timeout_s,
                    cancel=cancel,
                    container_name=container_name,
                )
            except BaseException:
                if process is not None and process.poll() is None:
                    self._stop_container(container_name)
                    _kill_process_group(process)
                raise
            return CliRun(
                communication.stdout,
                communication.stderr,
                returncode=(
                    -1
                    if communication.timed_out
                    or communication.cancelled
                    or communication.output_limited
                    else process.returncode
                ),
                timed_out=communication.timed_out,
                cancelled=communication.cancelled,
            )
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            if process is not None:
                try:
                    if not self._remove_container(container_name):
                        raise PodmanLauncherError(
                            f"Podman container {container_name!r} could not be removed"
                        )
                except BaseException as cleanup_error:
                    failure = PodmanLauncherError(
                        f"Podman container {container_name!r} cleanup failed"
                        + (
                            " while propagating " + type(primary_error).__name__
                            if primary_error is not None
                            else ""
                        )
                    )
                    raise failure from cleanup_error

    def _podman_argv(
        self,
        name: str,
        workspace: Path,
        command: Sequence[str],
        forwarded_env: Sequence[str],
    ) -> list[str]:
        mount_source = str(workspace)
        if "," in mount_source:
            raise PodmanLauncherError("task workspace path cannot contain ',' for a Podman mount")
        argv = [
            "podman",
            "run",
            "--interactive",
            "--name",
            name,
            "--pull=never",
            "--userns=keep-id",
            "--read-only",
            "--tmpfs",
            _CONTAINER_TMPFS,
            "--image-volume=ignore",
            "--cap-drop=all",
            "--security-opt=no-new-privileges",
            "--pids-limit",
            str(self.pids_limit),
            "--http-proxy=false",
            "--env",
            f"HOME={_CONTAINER_HOME}",
            "--env",
            f"PATH={_CONTAINER_PATH}",
            "--env",
            "LANG=C.UTF-8",
            "--env",
            f"{CONTAINER_ENVIRONMENT}=podman",
        ]
        argv.extend(self._network_args())
        if self.memory_bytes is not None:
            argv.extend(("--memory", f"{self.memory_bytes}b"))
        if self.cpus is not None:
            argv.extend(("--cpus", str(self.cpus)))
        argv.extend(
            (
                "--mount",
                f"type=bind,src={mount_source},dst={CONTAINER_WORKSPACE},rw,relabel=private",
                "--workdir",
                CONTAINER_WORKSPACE,
            )
        )
        for env_name in forwarded_env:
            argv.extend(("--env", env_name))
        # CliRunner owns the complete invocation. An image-level ENTRYPOINT
        # must not prefix it (for example, turning ``codex exec`` into
        # ``codex codex exec``).
        argv.extend(("--entrypoint", command[0]))
        argv.append(self.image)
        argv.extend(command[1:])
        return argv

    def _network_args(self) -> tuple[str, ...]:
        if not self.network:
            return ("--network", "none")
        if not self.host_loopback:
            # Outbound access for model/MCP endpoints stays in a private network
            # namespace. The Runtime Environment bridge uses a workspace UDS,
            # so this never needs host networking or host-loopback access.
            return ("--network", "private")
        if self._podman_major_version() >= 6:
            # Podman 6 removed slirp4netns. A dedicated pasta address keeps the
            # opt-in narrow and makes the projected hostname resolve to the same
            # loopback mapping instead of pasta's ordinary host address.
            return (
                "--network",
                f"pasta:--map-host-loopback,{_PASTA_HOST_LOOPBACK_IP}",
                "--add-host",
                f"{CONTAINER_HOST}:{_PASTA_HOST_LOOPBACK_IP}",
            )
        # Podman 3.x-5.x rootless networking blocks the host loopback gateway
        # by default. This explicit opt-in is required for a host-local model or
        # remote MCP endpoint; ordinary networked runs retain that protection.
        return ("--network", "slirp4netns:allow_host_loopback=true")

    def _podman_major_version(self) -> int:
        argv = [
            "podman",
            "version",
            "--format",
            _PODMAN_CLIENT_VERSION_FORMAT,
        ]
        try:
            result = self._control(argv, timeout_seconds=self.control_timeout_s)
        except Exception as exc:
            raise PodmanLauncherError("Podman client version probe failed") from exc
        if result.timed_out:
            raise PodmanLauncherError("Podman client version probe timed out")
        if result.exit_code != 0:
            raise PodmanLauncherError("Podman client version probe returned a non-zero status")
        version = result.stdout.strip()
        match = _PODMAN_VERSION.fullmatch(version)
        if match is None:
            raise PodmanLauncherError(
                f"Podman client version probe returned an invalid version: {version!r}"
            )
        return int(match.group("major"))

    def _communicate(
        self,
        process: subprocess.Popen[bytes],
        prompt: str,
        *,
        timeout_s: float,
        cancel: threading.Event | None,
        container_name: str,
    ) -> _CommunicationResult:
        """Exchange bounded bytes while retaining timeout and cancellation control."""

        if process.stdin is None or process.stdout is None or process.stderr is None:
            raise PodmanLauncherError("Podman client pipes are unavailable")
        streams = {
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
        buffers = {
            "stdout": bytearray(),
            "stderr": bytearray(),
        }
        payload = prompt.encode("utf-8")
        sent = 0
        deadline = time.monotonic() + timeout_s
        termination: str | None = None
        drain_deadline: float | None = None
        output_limited = False
        drain_diagnostic = ""
        open_outputs = set(streams)
        selector = selectors.DefaultSelector()

        def close_pipe(pipe: object) -> None:
            try:
                selector.unregister(pipe)
            except KeyError:
                pass
            pipe.close()  # type: ignore[attr-defined]

        try:
            for name, pipe in streams.items():
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ, name)
            os.set_blocking(process.stdin.fileno(), False)
            if payload:
                selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
            else:
                process.stdin.close()

            while True:
                now = time.monotonic()
                new_termination: str | None = None
                if termination is None:
                    cancel_requested = cancel is not None and cancel.is_set()
                    # Crossing the cap was observed in the preceding I/O pass;
                    # a signal sampled afterward must not relabel that failure.
                    if output_limited:
                        new_termination = "output_limited"
                    else:
                        # EOF may have been drained just before this iteration.
                        # Do not relabel that completed result using a later signal
                        # or clock read.
                        process_done = process.poll() is not None
                        if process_done and not open_outputs:
                            break
                        if cancel_requested:
                            new_termination = "cancelled"
                        elif now >= deadline:
                            new_termination = "timed_out"
                if new_termination is not None:
                    termination = new_termination
                    if not process.stdin.closed:
                        close_pipe(process.stdin)
                    if process.poll() is None:
                        self._stop_container(container_name)
                        _kill_process_group(process)
                    drain_deadline = time.monotonic() + _DRAIN_TIMEOUT_S

                process_done = process.poll() is not None
                if process_done and not process.stdin.closed:
                    close_pipe(process.stdin)
                if process_done and not open_outputs:
                    break
                if drain_deadline is not None and now >= drain_deadline:
                    if process.poll() is None:
                        process.kill()
                    drain_diagnostic = (
                        "partial stream unreadable: the Podman client outlived its kill"
                    )
                    break

                wait_s = _POLL_INTERVAL_S
                active_deadline = drain_deadline if drain_deadline is not None else deadline
                wait_s = min(wait_s, max(0.0, active_deadline - now))
                if selector.get_map():
                    events = selector.select(wait_s)
                else:
                    if cancel is not None and termination is None:
                        cancel.wait(wait_s)
                    else:
                        time.sleep(wait_s)
                    events = ()

                for key, _mask in events:
                    if key.data == "stdin":
                        try:
                            sent += os.write(
                                process.stdin.fileno(),
                                payload[sent : sent + _IO_CHUNK_BYTES],
                            )
                        except BrokenPipeError:
                            sent = len(payload)
                        if sent == len(payload):
                            close_pipe(process.stdin)
                        continue

                    stream_name = key.data
                    if output_limited:
                        read_size = _IO_CHUNK_BYTES
                    else:
                        captured = sum(len(buffer) for buffer in buffers.values())
                        read_size = min(
                            _IO_CHUNK_BYTES,
                            max(1, self.max_output_bytes + 1 - captured),
                        )
                    try:
                        chunk = os.read(key.fileobj.fileno(), read_size)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        close_pipe(key.fileobj)
                        open_outputs.remove(stream_name)
                        continue
                    if output_limited:
                        continue
                    buffers[stream_name].extend(chunk)
                    captured = sum(len(buffer) for buffer in buffers.values())
                    if captured > self.max_output_bytes:
                        output_limited = True
                        buffers["stdout"].clear()
                        buffers["stderr"].clear()
        finally:
            selector.close()
            for pipe in (process.stdin, process.stdout, process.stderr):
                if pipe is not None and not pipe.closed:
                    pipe.close()

        if output_limited:
            stderr = f"external agent output exceeded max_output_bytes={self.max_output_bytes}"
        else:
            stderr = bytes(buffers["stderr"]).decode("utf-8", errors="replace")
        if drain_diagnostic:
            stderr = f"{stderr}\n{drain_diagnostic}".lstrip()
        return _CommunicationResult(
            stdout=(
                "" if output_limited else bytes(buffers["stdout"]).decode("utf-8", errors="replace")
            ),
            stderr=stderr,
            timed_out=termination == "timed_out",
            cancelled=termination == "cancelled",
            output_limited=output_limited,
        )

    def _remove_container(self, name: str) -> bool:
        """Force-remove the container and report whether it is truly gone.

        ``rm`` can exceed its control deadline or lose a race on a loaded host
        after the container has already exited and been reaped. A completed
        agent outcome must not be discarded over that: only a container that
        verifiably still exists breaks the cleanup contract.
        """

        removal = self._control(
            ["podman", "rm", "-f", "--ignore", name],
            timeout_seconds=self.control_timeout_s,
        )
        if not removal.timed_out and removal.exit_code == 0:
            return True
        verdict = self._control(
            ["podman", "container", "exists", name],
            timeout_seconds=self.control_timeout_s,
        )
        return not verdict.timed_out and verdict.exit_code == 1

    def _stop_container(self, name: str) -> None:
        # Both commands are best-effort here: the attach process is still killed
        # below and the finally block owns the authoritative force-remove. The
        # container may exit between either control command and cleanup.
        for argv in (
            ["podman", "stop", "--time", "1", name],
            ["podman", "kill", name],
        ):
            try:
                self._control(argv, timeout_seconds=self.control_timeout_s)
            except BaseException:  # noqa: BLE001 - force-remove remains authoritative
                continue

    def _control(self, argv: Sequence[str], *, timeout_seconds: float) -> PodmanResult:
        if self._control_runner is default_podman_runner:
            return default_podman_runner(argv, timeout_seconds=timeout_seconds)
        # Keep the same one-argument fake-runner seam as the common Podman
        # facade while production always gets bounded control calls.
        return self._control_runner(argv)


def _validate_invocation(
    argv: Sequence[str],
    prompt: str,
    workspace: Path,
    timeout_s: float,
    env: Mapping[str, str] | None,
    cancel: threading.Event | None,
) -> tuple[str, ...]:
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or not argv:
        raise TypeError("external CLI argv must be a non-empty sequence")
    command = tuple(argv)
    if any(not isinstance(argument, str) for argument in command):
        raise TypeError("external CLI argv must contain strings")
    if not command[0]:
        raise ValueError("external CLI executable must be a non-empty string")
    if not isinstance(prompt, str):
        raise TypeError("external CLI prompt must be a string")
    if not isinstance(workspace, Path):
        raise TypeError("external CLI workspace must be a Path")
    if not workspace.is_dir():
        raise ValueError("external CLI workspace must be an existing directory")
    resolved = workspace.resolve()
    if resolved == Path(resolved.anchor):
        raise ValueError("filesystem root cannot be used as an external CLI workspace")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(float(timeout_s))
        or timeout_s <= 0
    ):
        raise ValueError("external CLI timeout_s must be a finite positive number")
    if env is not None:
        if not isinstance(env, Mapping):
            raise TypeError("external CLI env must be a mapping")
        if any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in env.items()
        ):
            raise TypeError("external CLI env must map strings to strings")
    if cancel is not None and not isinstance(cancel, threading.Event):
        raise TypeError("external CLI cancel must be a threading.Event")
    return command


def _podman_process_environment(
    source: Mapping[str, str],
    forwarded: Sequence[str],
) -> dict[str, str]:
    process_env = dict(os.environ)
    for name in forwarded:
        value = source.get(name)
        if value is None:
            process_env.pop(name, None)
        else:
            process_env[name] = value
    return process_env


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        if process.poll() is None:
            process.kill()
