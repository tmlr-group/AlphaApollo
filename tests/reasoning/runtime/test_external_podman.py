# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Focused contracts for the rootless-Podman external-agent launcher."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.common.environment.base import EnvironmentTransition
from alphaapollo.common.execution.sandbox.podman import PodmanResult
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    RuntimeEnvironmentSocket,
)
from alphaapollo.reasoning.runtime.external.cli import CliRun
from alphaapollo.reasoning.runtime.external.launchers import build_cli_runner
from alphaapollo.reasoning.runtime.external.launchers import podman as podman_module
from alphaapollo.reasoning.runtime.external.launchers.podman import (
    PodmanCliRunner,
    PodmanLauncherError,
)

IMAGE = f"sha256:{'a' * 64}"


class _ControlRunner:
    """Record Podman lifecycle calls without starting Podman."""

    def __init__(
        self,
        *,
        result: PodmanResult | None = None,
        version_result: PodmanResult | None = None,
    ) -> None:
        self.calls: list[tuple[list[str], float | None]] = []
        self.result = result
        self.version_result = version_result

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> PodmanResult:
        self.calls.append((list(argv), timeout_seconds))
        if argv[1] == "version":
            if self.version_result is not None:
                return self.version_result
            return PodmanResult("3.4.4\n", "", 0)
        if self.result is not None:
            return self.result
        return PodmanResult("", "", 0)


class _CompletedProcess:
    """The small ``Popen`` surface exercised by a successful launcher call."""

    pid = 12345
    returncode: int | None

    def __init__(
        self,
        stdout: str = "result\n",
        stderr: str = "diagnostic\n",
        *,
        hanging: bool = False,
        on_first_poll: Callable[[], None] | None = None,
    ) -> None:
        self._input_reader, input_writer = os.pipe()
        self.stdin = os.fdopen(input_writer, "wb", buffering=0)
        self.stdout = self._read_pipe(stdout.encode())
        self.stderr = self._read_pipe(stderr.encode())
        self.returncode = None
        self._hanging = hanging
        self._on_first_poll = on_first_poll
        self._polled = False
        self.killed = False

    @staticmethod
    def _read_pipe(data: bytes) -> Any:
        reader, writer = os.pipe()
        while data:
            written = os.write(writer, data)
            data = data[written:]
        os.close(writer)
        return os.fdopen(reader, "rb", buffering=0)

    def poll(self) -> int | None:
        if not self._polled:
            self._polled = True
            if self._on_first_poll is not None:
                self._on_first_poll()
        if not self._hanging and self.stdin.closed and self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def read_prompt(self) -> str:
        chunks: list[bytes] = []
        while True:
            chunk = os.read(self._input_reader, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(self._input_reader)
        return b"".join(chunks).decode()


class _HangingProcess(_CompletedProcess):
    """Stay alive until the launcher's process-group kill is recorded."""

    def __init__(
        self,
        *,
        on_first_timeout: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            '{"type":"partial"}\n',
            "still running\n",
            hanging=True,
            on_first_poll=on_first_timeout,
        )


class _ExplodingProcess(_CompletedProcess):
    """Fail after Podman has started so cleanup has to arbitrate the outcome."""

    class _ExplodingPipe:
        closed = False

        def fileno(self) -> int:
            raise LookupError("attach stream failed")

        def close(self) -> None:
            self.closed = True

    def __init__(self) -> None:
        super().__init__()
        self.stdout.close()
        self.stdout = self._ExplodingPipe()


def _install_popen(
    monkeypatch: pytest.MonkeyPatch,
    process: _CompletedProcess,
) -> list[tuple[list[str], dict[str, Any]]]:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_popen(argv: Sequence[str], **kwargs: Any) -> _CompletedProcess:
        calls.append((list(argv), kwargs))
        return process

    monkeypatch.setattr(podman_module.subprocess, "Popen", fake_popen)
    return calls


def _container_name(argv: Sequence[str]) -> str:
    return argv[argv.index("--name") + 1]


def _control_commands(control: _ControlRunner) -> list[list[str]]:
    return [argv for argv, _timeout in control.calls]


def test_launcher_uses_one_resolved_mount_and_preserves_the_cli_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "actual-workspace"
    workspace.mkdir()
    alias = tmp_path / "workspace-alias"
    alias.symlink_to(workspace, target_is_directory=True)
    process = _CompletedProcess(stdout='{"answer":42}\n', stderr="agent warning\n")
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner()
    monkeypatch.setattr(
        podman_module.uuid,
        "uuid4",
        lambda: SimpleNamespace(hex="1234567890abcdef" * 2),
    )
    secret = "not-visible-in-process-arguments"
    runner = PodmanCliRunner(
        image=IMAGE,
        pass_env=("SAFE_EXTERNAL_AGENT_TOKEN",),
        memory_bytes=64 * 1024 * 1024,
        cpus=0.5,
        pids_limit=32,
        _control_runner=control,
    )
    result = runner(
        ["codex", "exec", str(alias / "task.json"), "--json"],
        prompt="solve exactly",
        workspace=alias,
        timeout_s=7,
        env={
            "SAFE_EXTERNAL_AGENT_TOKEN": secret,
            "UNSAFE_EXTERNAL_AGENT_VALUE": "must-not-be-forwarded",
        },
    )

    assert result == CliRun('{"answer":42}\n', "agent warning\n", 0, timed_out=False)
    assert len(popen_calls) == 1
    argv, kwargs = popen_calls[0]
    assert argv == [
        "podman",
        "run",
        "--interactive",
        "--name",
        "alphaapollo-ext-1234567890abcdef",
        "--pull=never",
        "--userns=keep-id",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=268435456,mode=1777",
        "--image-volume=ignore",
        "--cap-drop=all",
        "--security-opt=no-new-privileges",
        "--pids-limit",
        "32",
        "--http-proxy=false",
        "--env",
        "HOME=/tmp/alphaapollo-agent",
        "--env",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "--env",
        "LANG=C.UTF-8",
        "--env",
        "ALPHAAPOLLO_EXTERNAL_CONTAINER=podman",
        "--network",
        "none",
        "--memory",
        f"{64 * 1024 * 1024}b",
        "--cpus",
        "0.5",
        "--mount",
        f"type=bind,src={workspace.resolve()},dst=/workspace,rw,relabel=private",
        "--workdir",
        "/workspace",
        "--env",
        "SAFE_EXTERNAL_AGENT_TOKEN",
        "--entrypoint",
        "codex",
        IMAGE,
        "exec",
        "/workspace/task.json",
        "--json",
    ]
    assert argv.count("--mount") == 1
    assert argv.count("--tmpfs") == 1
    assert "solve exactly" not in argv
    assert secret not in argv
    assert "must-not-be-forwarded" not in argv
    assert kwargs["stdin"] is subprocess.PIPE
    assert kwargs["stdout"] is subprocess.PIPE
    assert kwargs["stderr"] is subprocess.PIPE
    assert "text" not in kwargs
    assert "encoding" not in kwargs
    assert "errors" not in kwargs
    assert kwargs["start_new_session"] is True
    assert "shell" not in kwargs
    assert "cwd" not in kwargs
    assert kwargs["env"]["SAFE_EXTERNAL_AGENT_TOKEN"] == secret
    assert process.read_prompt() == "solve exactly"
    assert _control_commands(control) == [
        ["podman", "rm", "-f", "--ignore", "alphaapollo-ext-1234567890abcdef"]
    ]


def test_network_access_stays_in_a_private_container_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner()
    monkeypatch.setenv("HOST_ONLY_AGENT_SECRET", "ambient-value-must-not-cross")
    for bridge_name in (
        "ALPHAAPOLLO_MCP_SERVERS",
        "ALPHAAPOLLO_INITIAL_CONTENT_PATH",
        "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES",
    ):
        monkeypatch.delenv(bridge_name, raising=False)
    runner = PodmanCliRunner(image=IMAGE, network=True, _control_runner=control)

    runner(["agent"], prompt="prompt", workspace=tmp_path, timeout_s=1, env=None)

    argv = popen_calls[0][0]
    network_index = argv.index("--network")
    assert argv[network_index + 1] == "private"
    assert "--network=host" not in argv
    assert "allow_host_loopback" not in " ".join(argv)
    container_env = [argv[index + 1] for index, value in enumerate(argv) if value == "--env"]
    assert "HOST_ONLY_AGENT_SECRET" not in container_env
    assert "ambient-value-must-not-cross" not in argv
    assert _control_commands(control) == [["podman", "rm", "-f", "--ignore", _container_name(argv)]]


@pytest.mark.parametrize("podman_version", ["3.4.4", "5.7.0-dev"])
def test_host_loopback_requires_network_and_projects_only_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    podman_version: str,
) -> None:
    with pytest.raises(ValueError, match="host_loopback requires network=true"):
        PodmanCliRunner(image=IMAGE, host_loopback=True)

    process = _CompletedProcess()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner(
        version_result=PodmanResult(f"{podman_version}\n", "", 0),
    )
    runner = PodmanCliRunner(
        image=IMAGE,
        network=True,
        host_loopback=True,
        pass_env=("LOCAL_MODEL_URL",),
        _control_runner=control,
    )

    runner(
        ["agent", "http://localhost:8000/v1"],
        prompt="prompt",
        workspace=tmp_path,
        timeout_s=1,
        env={"LOCAL_MODEL_URL": "ws://127.0.0.1:9000/events"},
    )

    argv, kwargs = popen_calls[0]
    network_index = argv.index("--network")
    assert argv[network_index + 1] == "slirp4netns:allow_host_loopback=true"
    assert argv[-2:] == [IMAGE, "http://host.containers.internal:8000/v1"]
    assert argv[argv.index("--entrypoint") + 1] == "agent"
    assert "LOCAL_MODEL_URL" in argv
    assert "ws://host.containers.internal:9000/events" not in argv
    assert kwargs["env"]["LOCAL_MODEL_URL"] == ("ws://host.containers.internal:9000/events")
    assert _control_commands(control) == [
        ["podman", "version", "--format", "{{.Client.Version}}"],
        ["podman", "rm", "-f", "--ignore", _container_name(argv)],
    ]


@pytest.mark.parametrize("podman_version", ["6.0.0", "6.0.0-dev"])
def test_podman_6_uses_a_dedicated_pasta_loopback_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    podman_version: str,
) -> None:
    process = _CompletedProcess()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner(
        version_result=PodmanResult(f"{podman_version}\n", "", 0),
    )
    runner = PodmanCliRunner(
        image=IMAGE,
        network=True,
        host_loopback=True,
        _control_runner=control,
    )

    runner(
        ["agent", "http://127.0.0.1:8000/v1"],
        prompt="prompt",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    argv = popen_calls[0][0]
    network_index = argv.index("--network")
    assert argv[network_index + 1] == ("pasta:--map-host-loopback,169.254.1.3")
    add_host_index = argv.index("--add-host")
    assert argv[add_host_index + 1] == ("host.containers.internal:169.254.1.3")
    assert argv[-2:] == [IMAGE, "http://host.containers.internal:8000/v1"]
    assert "--network=host" not in argv
    assert _control_commands(control) == [
        ["podman", "version", "--format", "{{.Client.Version}}"],
        ["podman", "rm", "-f", "--ignore", _container_name(argv)],
    ]


@pytest.mark.parametrize(
    ("version_result", "message"),
    [
        (PodmanResult("", "", 0), "invalid version"),
        (PodmanResult("6", "", 0), "invalid version"),
        (PodmanResult("", "", 125), "non-zero status"),
        (PodmanResult("", "", -1, timed_out=True), "timed out"),
    ],
)
def test_host_loopback_version_probe_fails_before_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version_result: PodmanResult,
    message: str,
) -> None:
    process = _CompletedProcess()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner(version_result=version_result)

    with pytest.raises(PodmanLauncherError, match=message):
        PodmanCliRunner(
            image=IMAGE,
            network=True,
            host_loopback=True,
            _control_runner=control,
        )(
            ["agent", "http://127.0.0.1:8000/v1"],
            prompt="prompt",
            workspace=tmp_path,
            timeout_s=1,
            env={},
        )

    assert popen_calls == []
    assert _control_commands(control) == [["podman", "version", "--format", "{{.Client.Version}}"]]


def test_host_loopback_wraps_a_version_probe_transport_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess()
    popen_calls = _install_popen(monkeypatch, process)

    def broken_control(_argv: Sequence[str]) -> PodmanResult:
        raise OSError("podman control unavailable")

    with pytest.raises(PodmanLauncherError, match="version probe failed") as error:
        PodmanCliRunner(
            image=IMAGE,
            network=True,
            host_loopback=True,
            _control_runner=broken_control,
        )(
            ["agent", "http://127.0.0.1:8000/v1"],
            prompt="prompt",
            workspace=tmp_path,
            timeout_s=1,
            env={},
        )

    assert isinstance(error.value.__cause__, OSError)
    assert popen_calls == []


@pytest.mark.parametrize(
    "name",
    [
        "CONTAINER_HOST",
        "CONTAINERS_CONF",
        "PODMAN_CONNECTIONS_CONF",
        "STORAGE_DRIVER",
        "XDG_RUNTIME_DIR",
        "TMPDIR",
    ],
)
def test_pass_env_cannot_change_the_podman_control_plane(name: str) -> None:
    with pytest.raises(ValueError, match="Podman control variables"):
        PodmanCliRunner(image=IMAGE, pass_env=(name,))


def test_each_invocation_gets_a_unique_container_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popen_calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_popen(argv: Sequence[str], **kwargs: Any) -> _CompletedProcess:
        popen_calls.append((list(argv), kwargs))
        return _CompletedProcess()

    identities = iter(
        [
            SimpleNamespace(hex="1" * 32),
            SimpleNamespace(hex="2" * 32),
        ]
    )
    monkeypatch.setattr(podman_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(podman_module.uuid, "uuid4", lambda: next(identities))
    runner = PodmanCliRunner(image=IMAGE, _control_runner=_ControlRunner())

    runner(["agent"], prompt="one", workspace=tmp_path, timeout_s=1, env={})
    runner(["agent"], prompt="two", workspace=tmp_path, timeout_s=1, env={})

    names = [_container_name(argv) for argv, _kwargs in popen_calls]
    assert names == ["alphaapollo-ext-1111111111111111", "alphaapollo-ext-2222222222222222"]


def test_launcher_preserves_an_empty_non_executable_argument(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess()
    popen_calls = _install_popen(monkeypatch, process)
    runner = PodmanCliRunner(image=IMAGE, _control_runner=_ControlRunner())

    with pytest.raises(ValueError, match="executable must be a non-empty string"):
        runner(
            ["", "--setting-sources", ""],
            prompt="prompt",
            workspace=tmp_path,
            timeout_s=1,
            env={},
        )

    runner(
        ["claude", "--setting-sources", ""],
        prompt="prompt",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    assert popen_calls[0][0][-4:] == ["claude", IMAGE, "--setting-sources", ""]


def test_timeout_stops_kills_and_removes_the_named_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _HangingProcess()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner()
    process_group_kills: list[int] = []

    def record_kill(child: _CompletedProcess) -> None:
        process_group_kills.append(child.pid)
        child.kill()

    monkeypatch.setattr(
        podman_module,
        "_kill_process_group",
        record_kill,
    )
    monkeypatch.setattr(podman_module, "default_podman_runner", control)

    result = PodmanCliRunner(image=IMAGE, _control_runner=control)(
        ["agent"],
        prompt="work",
        workspace=tmp_path,
        timeout_s=0.01,
        env={},
    )

    name = _container_name(popen_calls[0][0])
    assert result == CliRun(
        '{"type":"partial"}\n',
        "still running\n",
        -1,
        timed_out=True,
    )
    assert process.read_prompt() == "work"
    assert process_group_kills == [process.pid]
    assert _control_commands(control) == [
        ["podman", "stop", "--time", "1", name],
        ["podman", "kill", name],
        ["podman", "rm", "-f", "--ignore", name],
    ]
    assert [timeout for _argv, timeout in control.calls] == [5.0, 5.0, 5.0]


def test_cancellation_stops_kills_and_removes_the_named_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = threading.Event()
    process = _HangingProcess(on_first_timeout=cancel.set)
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner()
    process_group_kills: list[int] = []

    def record_kill(child: _CompletedProcess) -> None:
        process_group_kills.append(child.pid)
        child.kill()

    monkeypatch.setattr(
        podman_module,
        "_kill_process_group",
        record_kill,
    )
    monkeypatch.setattr(podman_module, "default_podman_runner", control)

    result = PodmanCliRunner(image=IMAGE, _control_runner=control)(
        ["agent"],
        prompt="work",
        workspace=tmp_path,
        timeout_s=10,
        env={},
        cancel=cancel,
    )

    name = _container_name(popen_calls[0][0])
    assert result == CliRun(
        '{"type":"partial"}\n',
        "still running\n",
        -1,
        timed_out=False,
        cancelled=True,
    )
    assert process.read_prompt() == "work"
    assert process_group_kills == [process.pid]
    assert _control_commands(control) == [
        ["podman", "stop", "--time", "1", name],
        ["podman", "kill", name],
        ["podman", "rm", "-f", "--ignore", name],
    ]
    assert [timeout for _argv, timeout in control.calls] == [5.0, 5.0, 5.0]


def test_combined_output_at_the_configured_limit_is_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess(stdout="abc", stderr="de")
    _install_popen(monkeypatch, process)

    result = PodmanCliRunner(
        image=IMAGE,
        max_output_bytes=5,
        _control_runner=_ControlRunner(),
    )(
        ["agent"],
        prompt="work",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    assert result == CliRun("abc", "de", 0, timed_out=False)


def test_completed_drained_process_wins_over_the_deadline_on_the_next_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess(stdout="", stderr="")
    _install_popen(monkeypatch, process)
    control = _ControlRunner()
    # The deadline is 1.0: EOF is observed at 0.5, but the owner does not
    # evaluate the completed-and-drained state until its 1.1 poll.
    monotonic = iter((0.0, 0.5, 1.1))
    monkeypatch.setattr(podman_module.time, "monotonic", lambda: next(monotonic))

    result = PodmanCliRunner(image=IMAGE, _control_runner=control)(
        ["agent"],
        prompt="",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    assert result == CliRun("", "", 0, timed_out=False)
    assert process.read_prompt() == ""
    assert [argv[1] for argv, _timeout in control.calls] == ["rm"]


def test_completed_drained_process_wins_over_late_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = threading.Event()
    process = _CompletedProcess(stdout="", stderr="")
    stdout_fd = process.stdout.fileno()
    _install_popen(monkeypatch, process)
    control = _ControlRunner()
    real_read = podman_module.os.read

    def read_then_cancel(file_descriptor: int, size: int) -> bytes:
        chunk = real_read(file_descriptor, size)
        # Cancellation becomes visible only after the selector has observed
        # stdout EOF for an already-completed process.
        if file_descriptor == stdout_fd and not chunk:
            cancel.set()
        return chunk

    monkeypatch.setattr(podman_module.os, "read", read_then_cancel)

    result = PodmanCliRunner(image=IMAGE, _control_runner=control)(
        ["agent"],
        prompt="",
        workspace=tmp_path,
        timeout_s=1,
        env={},
        cancel=cancel,
    )

    assert cancel.is_set()
    assert result == CliRun("", "", 0, timed_out=False)
    assert result.cancelled is False
    assert process.read_prompt() == ""
    assert [argv[1] for argv, _timeout in control.calls] == ["rm"]


def test_output_limit_observed_before_the_deadline_wins_on_the_next_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess(stdout="xx", stderr="", hanging=True)
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner()
    process_group_kills: list[int] = []
    # The cap is crossed during the 0.5 iteration. Its recorded failure must
    # remain authoritative when the owner resumes after the 1.0 deadline.
    monotonic = iter((0.0, 0.5, 1.1, 1.1, 1.2))
    monkeypatch.setattr(podman_module.time, "monotonic", lambda: next(monotonic))

    def record_kill(child: _CompletedProcess) -> None:
        process_group_kills.append(child.pid)
        child.kill()

    monkeypatch.setattr(podman_module, "_kill_process_group", record_kill)

    result = PodmanCliRunner(
        image=IMAGE,
        max_output_bytes=1,
        _control_runner=control,
    )(
        ["agent"],
        prompt="",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    name = _container_name(popen_calls[0][0])
    assert result == CliRun(
        "",
        "external agent output exceeded max_output_bytes=1",
        -1,
        timed_out=False,
    )
    assert process.read_prompt() == ""
    assert process_group_kills == [process.pid]
    assert _control_commands(control) == [
        ["podman", "stop", "--time", "1", name],
        ["podman", "kill", name],
        ["podman", "rm", "-f", "--ignore", name],
    ]


def test_output_limit_observed_before_cancellation_wins_on_the_next_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = threading.Event()
    process = _CompletedProcess(stdout="xx", stderr="", hanging=True)
    stdout_fd = process.stdout.fileno()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner()
    process_group_kills: list[int] = []
    real_read = podman_module.os.read

    def read_then_cancel(file_descriptor: int, size: int) -> bytes:
        chunk = real_read(file_descriptor, size)
        # The bytes that cross the cap have left the pipe before cancellation
        # becomes visible to the next owner-loop iteration.
        if file_descriptor == stdout_fd and chunk:
            cancel.set()
        return chunk

    def record_kill(child: _CompletedProcess) -> None:
        process_group_kills.append(child.pid)
        child.kill()

    monkeypatch.setattr(podman_module.os, "read", read_then_cancel)
    monkeypatch.setattr(podman_module, "_kill_process_group", record_kill)

    result = PodmanCliRunner(
        image=IMAGE,
        max_output_bytes=1,
        _control_runner=control,
    )(
        ["agent"],
        prompt="",
        workspace=tmp_path,
        timeout_s=1,
        env={},
        cancel=cancel,
    )

    name = _container_name(popen_calls[0][0])
    assert cancel.is_set()
    assert result == CliRun(
        "",
        "external agent output exceeded max_output_bytes=1",
        -1,
        timed_out=False,
    )
    assert result.cancelled is False
    assert process.read_prompt() == ""
    assert process_group_kills == [process.pid]
    assert _control_commands(control) == [
        ["podman", "stop", "--time", "1", name],
        ["podman", "kill", name],
        ["podman", "rm", "-f", "--ignore", name],
    ]


def test_output_above_the_configured_limit_stops_and_removes_the_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _HangingProcess()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner()
    process_group_kills: list[int] = []

    def record_kill(child: _CompletedProcess) -> None:
        process_group_kills.append(child.pid)
        child.kill()

    monkeypatch.setattr(podman_module, "_kill_process_group", record_kill)

    result = PodmanCliRunner(
        image=IMAGE,
        max_output_bytes=8,
        _control_runner=control,
    )(
        ["agent"],
        prompt="work",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    name = _container_name(popen_calls[0][0])
    assert result == CliRun(
        "",
        "external agent output exceeded max_output_bytes=8",
        -1,
        timed_out=False,
    )
    assert process_group_kills == [process.pid]
    assert _control_commands(control) == [
        ["podman", "stop", "--time", "1", name],
        ["podman", "kill", name],
        ["podman", "rm", "-f", "--ignore", name],
    ]


def test_nonzero_container_cleanup_fails_loudly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess()
    popen_calls = _install_popen(monkeypatch, process)
    control = _ControlRunner(
        result=PodmanResult("", "permission denied", exit_code=125),
    )

    with pytest.raises(PodmanLauncherError, match="cleanup failed") as error:
        PodmanCliRunner(image=IMAGE, _control_runner=control)(
            ["agent"],
            prompt="work",
            workspace=tmp_path,
            timeout_s=1,
            env={},
        )

    name = _container_name(popen_calls[0][0])
    assert _control_commands(control) == [
        ["podman", "rm", "-f", "--ignore", name],
        ["podman", "container", "exists", name],
    ]
    assert isinstance(error.value.__cause__, PodmanLauncherError)
    assert "could not be removed" in str(error.value.__cause__)


def test_cleanup_failure_is_not_hidden_by_an_invocation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ExplodingProcess()
    _install_popen(monkeypatch, process)
    control = _ControlRunner(
        result=PodmanResult("", "permission denied", exit_code=125),
    )

    with pytest.raises(PodmanLauncherError, match="cleanup failed") as error:
        PodmanCliRunner(image=IMAGE, _control_runner=control)(
            ["agent"],
            prompt="work",
            workspace=tmp_path,
            timeout_s=1,
            env={},
        )

    removal_error = error.value.__cause__
    assert isinstance(removal_error, PodmanLauncherError)
    assert isinstance(removal_error.__context__, LookupError)
    assert "while propagating LookupError" in str(error.value)


class _SequencedControlRunner:
    """Answer each control command from a per-verb script, recording calls."""

    def __init__(self, results: Mapping[str, PodmanResult]) -> None:
        self.calls: list[tuple[list[str], float | None]] = []
        self._results = dict(results)

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> PodmanResult:
        self.calls.append((list(argv), timeout_seconds))
        return self._results.get(argv[1], PodmanResult("", "", 0))


def test_cleanup_race_after_the_container_is_gone_preserves_the_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `rm -f` can exceed its control deadline on a loaded host after the
    # container already exited. The completed agent stream must survive that;
    # `container exists` exit 1 is the proof the cleanup contract still holds.
    process = _CompletedProcess()
    _install_popen(monkeypatch, process)
    control = _SequencedControlRunner(
        {
            "rm": PodmanResult("", "", exit_code=-1, timed_out=True),
            "container": PodmanResult("", "", exit_code=1),
        }
    )

    run = PodmanCliRunner(image=IMAGE, _control_runner=control)(
        ["agent"],
        prompt="work",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    assert run == CliRun("result\n", "diagnostic\n", 0, timed_out=False)
    assert [argv[1] for argv, _timeout in control.calls] == ["rm", "container"]


def test_cleanup_still_fails_when_the_container_verifiably_survives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess()
    _install_popen(monkeypatch, process)
    control = _SequencedControlRunner(
        {
            "rm": PodmanResult("", "", exit_code=-1, timed_out=True),
            "container": PodmanResult("", "", exit_code=0),
        }
    )

    with pytest.raises(PodmanLauncherError, match="cleanup failed") as error:
        PodmanCliRunner(image=IMAGE, _control_runner=control)(
            ["agent"],
            prompt="work",
            workspace=tmp_path,
            timeout_s=1,
            env={},
        )

    assert "could not be removed" in str(error.value.__cause__)


def test_control_timeout_is_validated_and_bounds_every_control_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="control_timeout_s"):
        PodmanCliRunner(image=IMAGE, control_timeout_s=0)

    process = _CompletedProcess()
    _install_popen(monkeypatch, process)
    control = _SequencedControlRunner({})
    monkeypatch.setattr(podman_module, "default_podman_runner", control)

    PodmanCliRunner(image=IMAGE, control_timeout_s=30, _control_runner=control)(
        ["agent"],
        prompt="work",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    assert [timeout for _argv, timeout in control.calls] == [30.0]


@pytest.mark.parametrize("value", [True, 0, -1])
def test_max_output_bytes_must_be_a_positive_integer(value: object) -> None:
    with pytest.raises(ValueError, match="max_output_bytes"):
        PodmanCliRunner(image=IMAGE, max_output_bytes=value)  # type: ignore[arg-type]


def test_launcher_configuration_passes_the_output_limit() -> None:
    runner = build_cli_runner(
        {
            "type": "podman",
            "options": {
                "image": IMAGE,
                "max_output_bytes": 123456,
            },
        }
    )

    assert isinstance(runner, PodmanCliRunner)
    assert runner.max_output_bytes == 123456


def test_host_loopback_version_probe_uses_the_control_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CompletedProcess()
    _install_popen(monkeypatch, process)
    control = _ControlRunner()
    monkeypatch.setattr(podman_module, "default_podman_runner", control)

    PodmanCliRunner(
        image=IMAGE,
        network=True,
        host_loopback=True,
        control_timeout_s=7,
        _control_runner=control,
    )(
        ["agent", "http://127.0.0.1:8000/v1"],
        prompt="work",
        workspace=tmp_path,
        timeout_s=1,
        env={},
    )

    assert [timeout for _argv, timeout in control.calls] == [7.0, 7.0]


def test_missing_podman_fails_loudly_without_a_host_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def missing_podman(_argv: Sequence[str], **_kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        raise FileNotFoundError("podman")

    monkeypatch.setattr(podman_module.subprocess, "Popen", missing_podman)

    with pytest.raises(PodmanLauncherError, match="podman process could not start") as error:
        PodmanCliRunner(image=IMAGE, _control_runner=_ControlRunner())(
            ["agent"],
            prompt="work",
            workspace=tmp_path,
            timeout_s=1,
            env={},
        )

    assert calls == 1
    assert isinstance(error.value.__cause__, FileNotFoundError)


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="set ALPHAAPOLLO_RUN_REAL_PODMAN=1 on a rootless-Podman host",
)
def test_real_podman_runs_a_credential_free_jsonl_fixture(tmp_path: Path) -> None:
    image = os.environ.get("ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE")
    if image is None:
        pytest.fail(
            "ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE must name a local immutable image "
            "when the real Podman smoke is enabled"
        )
    script = (
        "import pathlib,sys\n"
        "prompt=sys.stdin.read()\n"
        "pathlib.Path('/workspace/prompt.txt').write_text(prompt, encoding='utf-8')\n"
        'print(\'{"type":"thread.started","thread_id":"fake-container"}\')\n'
        'print(\'{"type":"item.completed","item":{"id":"fake-message",'
        '"type":"agent_message","text":"fake container ok"}}\')\n'
        'print(\'{"type":"turn.completed","usage":{"input_tokens":0,'
        '"cached_input_tokens":0,"output_tokens":0}}\')\n'
    )

    result = PodmanCliRunner(image=image)(
        ["python3", "-c", script],
        prompt="credential-free live smoke",
        workspace=tmp_path,
        timeout_s=30,
        env={},
    )

    assert result.returncode == 0, result.stderr
    assert result.timed_out is False
    assert result.cancelled is False
    assert result.stderr == ""
    assert (tmp_path / "prompt.txt").read_text(encoding="utf-8") == ("credential-free live smoke")
    assert result.stdout.splitlines() == [
        '{"type":"thread.started","thread_id":"fake-container"}',
        '{"type":"item.completed","item":{"id":"fake-message",'
        '"type":"agent_message","text":"fake container ok"}}',
        '{"type":"turn.completed","usage":{"input_tokens":0,'
        '"cached_input_tokens":0,"output_tokens":0}}',
    ]


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="set ALPHAAPOLLO_RUN_REAL_PODMAN=1 on a rootless-Podman host",
)
def test_real_podman_rejects_output_above_the_configured_limit(tmp_path: Path) -> None:
    image = os.environ.get("ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE")
    if image is None:
        pytest.fail(
            "ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE must name a local immutable image "
            "when the real Podman smoke is enabled"
        )

    result = PodmanCliRunner(image=image, max_output_bytes=8)(
        ["python3", "-c", "import sys;sys.stdout.write('x'*9)"],
        prompt="",
        workspace=tmp_path,
        timeout_s=30,
        env={},
    )

    assert result == CliRun(
        "",
        "external agent output exceeded max_output_bytes=8",
        -1,
        timed_out=False,
    )


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="set ALPHAAPOLLO_RUN_REAL_PODMAN=1 on a rootless-Podman host",
)
def test_real_podman_reaches_projected_ipv4_loopback(tmp_path: Path) -> None:
    image = os.environ.get("ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE")
    if image is None:
        pytest.fail(
            "ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE must name a local immutable image "
            "when the real Podman smoke is enabled"
        )

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract
            body = b"loopback ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        result = PodmanCliRunner(
            image=image,
            network=True,
            host_loopback=True,
        )(
            [
                "python3",
                "-c",
                (
                    "import sys,urllib.request;"
                    "print(urllib.request.urlopen(sys.argv[1]).read().decode())"
                ),
                f"http://{host}:{port}/health",
            ],
            prompt="",
            workspace=tmp_path,
            timeout_s=30,
            env={},
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert result == CliRun("loopback ok\n", "", 0, timed_out=False)


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="set ALPHAAPOLLO_RUN_REAL_PODMAN=1 on a rootless-Podman host",
)
def test_real_podman_round_trips_the_runtime_environment_workspace_uds() -> None:
    image = os.environ.get("ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE")
    if image is None:
        pytest.fail(
            "ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE must name a local immutable image "
            "when the real Podman smoke is enabled"
        )

    class _Environment:
        def __init__(self) -> None:
            self.actions: list[object] = []

        def step(self, action: object) -> EnvironmentTransition:
            self.actions.append(action)
            return EnvironmentTransition(
                observation='<tool_response>\n{"ok": true, "content": "podman uds ok"}\n'
                "</tool_response>",
                reward=0.0,
                done=False,
                metadata={"tool_request": {"tool_id": "bash"}},
            )

    script = (
        "import json,pathlib,socket\n"
        "endpoint=pathlib.Path('/workspace/.alphaapollo-environment.json')\n"
        "descriptor=json.loads(endpoint.read_text(encoding='utf-8'))\n"
        "action={'id':'podman-uds-call','function':{'name':'bash','arguments':"
        "{'command':'echo podman uds'}}}\n"
        "request=json.dumps({'token':descriptor['token'],'action':action},"
        "sort_keys=True,separators=(',',':')).encode()+b'\\n'\n"
        "connection=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)\n"
        "connection.connect(descriptor['container_unix_path'])\n"
        "connection.sendall(request)\n"
        "data=b''\n"
        "while b'\\n' not in data:\n"
        "    chunk=connection.recv(65536)\n"
        "    if not chunk: break\n"
        "    data+=chunk\n"
        "connection.close()\n"
        "line,separator,trailing=data.partition(b'\\n')\n"
        "if not separator or trailing: raise RuntimeError('invalid bridge frame')\n"
        "response=json.loads(line)\n"
        "record={'container_unix_path':descriptor['container_unix_path'],"
        "'response':response}\n"
        "pathlib.Path('/workspace/uds-response.json').write_text("
        "json.dumps(record,sort_keys=True),encoding='utf-8')\n"
        "print(json.dumps({'type':'bridge.completed','payload':response['payload']},"
        "sort_keys=True,separators=(',',':')))\n"
    )

    with tempfile.TemporaryDirectory(prefix="aa-podman-uds-", dir="/tmp") as directory:
        workspace = Path(directory, "robotics-agentic-eval-" + "x" * 120).resolve()
        workspace.mkdir()
        assert len(str(workspace / ".alphaapollo-environment.sock").encode()) > 108
        endpoint = workspace / ENVIRONMENT_SOCKET_NAME
        environment = _Environment()
        owner = RuntimeEnvironmentSocket(environment, endpoint)
        original = endpoint.read_bytes()
        try:
            descriptor = json.loads(original)
            assert descriptor["container_unix_path"] == ("/workspace/.alphaapollo-environment.sock")
            result = PodmanCliRunner(image=image)(
                ["python3", "-c", script],
                prompt="",
                workspace=workspace,
                timeout_s=30,
                env={},
            )

            assert result.returncode == 0, result.stderr
            assert endpoint.read_bytes() == original
            record = json.loads((workspace / "uds-response.json").read_text(encoding="utf-8"))
            assert record["container_unix_path"] == ("/workspace/.alphaapollo-environment.sock")
            assert record["response"]["payload"] == {
                "ok": True,
                "content": "podman uds ok",
            }
            assert environment.actions == [
                {
                    "id": "podman-uds-call",
                    "function": {
                        "name": "bash",
                        "arguments": {"command": "echo podman uds"},
                    },
                }
            ]
            assert len(owner.transitions) == 1
        finally:
            owner.close()
