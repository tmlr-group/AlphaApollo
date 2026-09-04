# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
import select
import signal
import socket
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_ENTRYPOINT_ROOT = _REPOSITORY_ROOT / "docs/reasoning/releases/codex/0.151.0/entrypoints"
_RELAY_SOURCE = _ENTRYPOINT_ROOT / "alphaapollo_release_relay.py"
_SUPERVISOR_SOURCE = _ENTRYPOINT_ROOT / "alphaapollo_codex_supervisor.py"
_STATICX_PATCH_SOURCE = _ENTRYPOINT_ROOT / "alphaapollo-staticx-0.14.2-sealed-fd-v1.patch"


def _load_source(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RELAY = _load_source("alphaapollo_reviewed_release_relay", _RELAY_SOURCE)
SUPERVISOR = _load_source("alphaapollo_reviewed_codex_supervisor", _SUPERVISOR_SOURCE)


def test_staticx_patch_bytes_match_the_reviewed_manifest_identity() -> None:
    assert hashlib.sha256(_STATICX_PATCH_SOURCE.read_bytes()).hexdigest() == (
        "9b2f7bd271168f898f8ba91aed140b8f31740f2a304c1ad51afb03bab6efe124"
    )


class _NeverReaped:
    pid = 81234
    returncode = None

    def wait(self, *, timeout: float) -> None:
        raise subprocess.TimeoutExpired("never", timeout)


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for_pid(path: Path, *, timeout_s: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            value = path.read_text().strip()
        except FileNotFoundError:
            value = ""
        if value:
            return int(value)
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {path.name}")


def _write_dummy_relay(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        + textwrap.dedent(
            """
            import os
            import signal
            import sys
            import time

            ready_index = sys.argv.index("--ready-fd") + 1
            ready_fd = int(sys.argv[ready_index])
            with open(os.environ["DUMMY_RELAY_PID"], "w") as stream:
                stream.write(str(os.getpid()))
                stream.flush()

            def stop(_signum, _frame):
                if os.environ.get("DUMMY_IGNORE_SIGNAL") == "1":
                    return
                raise SystemExit(0)

            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            signal.signal(signal.SIGHUP, stop)
            time.sleep(float(os.environ.get("DUMMY_READY_DELAY", "0")))
            os.write(ready_fd, b"R")
            os.close(ready_fd)
            while True:
                time.sleep(1)
            """
        )
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _supervisor_argv(relay: Path, command: list[str]) -> list[str]:
    return [
        sys.executable,
        str(_SUPERVISOR_SOURCE),
        "--relay",
        str(relay),
        "--relay-mode",
        "responses",
        "--relay-descriptor",
        "/tmp/unused.json",
        "--episode-id",
        "episode-test",
        "--listen",
        "127.0.0.1:18765",
        "--max-request-bytes",
        "1024",
        "--timeout-ms",
        "1000",
        "--ready-timeout-ms",
        "1000",
        "--cleanup-timeout-ms",
        "500",
        "--",
        *command,
    ]


def test_relay_parser_matches_both_session_contracts() -> None:
    mcp = RELAY._parser().parse_args(
        [
            "mcp-stdio",
            "--descriptor",
            "/workspace/.alphaapollo-task.json",
            "--episode-id",
            "episode-1",
        ]
    )
    assert mcp.descriptor == "/workspace/.alphaapollo-task.json"
    responses = RELAY._parser().parse_args(
        [
            "responses",
            "--descriptor",
            "/workspace/.alphaapollo-responses.json",
            "--episode-id",
            "episode-1",
            "--listen",
            "127.0.0.1:8765",
            "--max-request-bytes",
            "8388608",
            "--timeout-ms",
            "300000",
            "--ready-fd",
            "7",
        ]
    )
    assert responses.listen == ("127.0.0.1", 8765)


@pytest.mark.parametrize("value", ["localhost:8765", "0.0.0.0:8765", "127.0.0.1:0"])
def test_relay_rejects_non_loopback_or_invalid_listener(value: str) -> None:
    with pytest.raises(Exception, match="listener"):
        RELAY._listen_address(value)


def test_relay_closes_connection_published_after_stop() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    connection, peer = socket.socketpair()
    connections = RELAY._ResponsesConnections(listener)
    try:
        connections.request_stop()
        assert connections.activate(connection) is False
        peer.settimeout(1)
        assert peer.recv(1) == b""
    finally:
        connection.close()
        peer.close()


def test_supervisor_parser_matches_reviewed_session_contract() -> None:
    args = SUPERVISOR._parser().parse_args(
        _supervisor_argv(
            Path("/runtime/bin/alphaapollo-mcp-relay"),
            [
                "/runtime/bin/codex",
                "app-server",
                "--stdio",
                "--strict-config",
            ],
        )[2:]
    )
    assert args.relay_mode == "responses"
    assert args.command == [
        "--",
        "/runtime/bin/codex",
        "app-server",
        "--stdio",
        "--strict-config",
    ]


def test_unreaped_child_is_fatal() -> None:
    process = _NeverReaped()
    with (
        mock.patch.object(SUPERVISOR, "_kill_group"),
        mock.patch.object(SUPERVISOR, "_wait_for_group_stop", return_value=False),
        pytest.raises(RuntimeError, match="survived SIGKILL"),
    ):
        SUPERVISOR._stop_and_reap(process, timeout_s=0.01)


def test_cleanup_attempts_relay_after_codex_reap_failure() -> None:
    codex = object()
    relay = object()
    with (
        mock.patch.object(
            SUPERVISOR,
            "_stop_and_reap",
            side_effect=(RuntimeError("codex did not reap"), None),
        ) as stop,
        pytest.raises(RuntimeError, match="codex did not reap"),
    ):
        SUPERVISOR._stop_children(codex, relay, timeout_s=0.1)
    assert [call.args[0] for call in stop.call_args_list] == [codex, relay]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux release supervisor")
def test_normal_codex_exit_reaps_relay(tmp_path: Path) -> None:
    relay = tmp_path / "dummy-relay"
    relay_pid_file = tmp_path / "relay.pid"
    _write_dummy_relay(relay)
    result = subprocess.run(
        _supervisor_argv(relay, [sys.executable, "-c", "pass"]),
        env={**os.environ, "DUMMY_RELAY_PID": str(relay_pid_file)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not _process_exists(int(relay_pid_file.read_text()))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux release supervisor")
def test_exited_leader_does_not_leave_same_group_descendant(tmp_path: Path) -> None:
    relay = tmp_path / "dummy-relay"
    relay_pid_file = tmp_path / "relay.pid"
    descendant_pid_file = tmp_path / "descendant.pid"
    _write_dummy_relay(relay)
    descendant_program = (
        "import os,time; "
        "open(os.environ['DUMMY_DESCENDANT_PID'],'w').write(str(os.getpid())); "
        "time.sleep(60)"
    )
    leader_program = (
        "import os,subprocess,sys,time; "
        f"subprocess.Popen([sys.executable,'-c',{descendant_program!r}]); "
        "p=os.environ['DUMMY_DESCENDANT_PID']; "
        'exec("while not os.path.exists(p): time.sleep(0.01)")'
    )
    result = subprocess.run(
        _supervisor_argv(relay, [sys.executable, "-c", leader_program]),
        env={
            **os.environ,
            "DUMMY_RELAY_PID": str(relay_pid_file),
            "DUMMY_DESCENDANT_PID": str(descendant_pid_file),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not _process_exists(int(descendant_pid_file.read_text()))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux release relay")
def test_repeated_signals_interrupt_active_responses_connection(tmp_path: Path) -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    ready_read, ready_write = os.pipe2(os.O_CLOEXEC)
    process = subprocess.Popen(
        [
            sys.executable,
            str(_RELAY_SOURCE),
            "responses",
            "--descriptor",
            str(tmp_path / "unused.json"),
            "--episode-id",
            "episode-test",
            "--listen",
            f"127.0.0.1:{port}",
            "--max-request-bytes",
            "1024",
            "--timeout-ms",
            "60000",
            "--ready-fd",
            str(ready_write),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(ready_write,),
        text=False,
    )
    os.close(ready_write)
    connection: socket.socket | None = None
    try:
        readable, _, _ = select.select([ready_read], [], [], 5)
        assert readable and os.read(ready_read, 1) == b"R"
        connection = socket.create_connection(("127.0.0.1", port), timeout=2)
        connection.sendall(
            b"POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100\r\n\r\n{"
        )
        time.sleep(0.05)
        for _ in range(8):
            with contextlib.suppress(ProcessLookupError):
                process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        os.close(ready_read)
        if connection is not None:
            connection.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux release supervisor")
def test_signal_reaps_both_process_groups(tmp_path: Path) -> None:
    relay = tmp_path / "dummy-relay"
    relay_pid_file = tmp_path / "relay.pid"
    codex_pid_file = tmp_path / "codex.pid"
    _write_dummy_relay(relay)
    codex_program = (
        "import os,time; "
        "open(os.environ['DUMMY_CODEX_PID'],'w').write(str(os.getpid())); "
        "time.sleep(60)"
    )
    process = subprocess.Popen(
        _supervisor_argv(relay, [sys.executable, "-c", codex_program]),
        env={
            **os.environ,
            "DUMMY_RELAY_PID": str(relay_pid_file),
            "DUMMY_CODEX_PID": str(codex_pid_file),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    relay_pid = _wait_for_pid(relay_pid_file)
    codex_pid = _wait_for_pid(codex_pid_file)
    process.send_signal(signal.SIGTERM)
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 128 + signal.SIGTERM, (stdout, stderr)
    assert not _process_exists(relay_pid)
    assert not _process_exists(codex_pid)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux release supervisor")
def test_signal_during_readiness_does_not_start_codex(tmp_path: Path) -> None:
    relay = tmp_path / "dummy-relay"
    relay_pid_file = tmp_path / "relay.pid"
    codex_marker = tmp_path / "codex-started"
    _write_dummy_relay(relay)
    codex_program = f"from pathlib import Path; Path({str(codex_marker)!r}).touch()"
    process = subprocess.Popen(
        _supervisor_argv(relay, [sys.executable, "-c", codex_program]),
        env={
            **os.environ,
            "DUMMY_RELAY_PID": str(relay_pid_file),
            "DUMMY_READY_DELAY": "60",
            "DUMMY_IGNORE_SIGNAL": "1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    relay_pid = _wait_for_pid(relay_pid_file)
    started = time.monotonic()
    process.send_signal(signal.SIGTERM)
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 128 + signal.SIGTERM, (stdout, stderr)
    assert time.monotonic() - started < 2
    assert not _process_exists(relay_pid)
    assert not codex_marker.exists()
