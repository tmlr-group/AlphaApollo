"""Unit tests for the non-podman SandboxManager backends.

`LocalSubprocessBackend` runs a real hardened subprocess (no docker/GPU).
`DockerBackend` is exercised without a docker daemon by bypassing `__init__`
(which would build a real CLISandboxEnv) and injecting a fake env + a patched
`subprocess.run`, so exec/copy_out/release/guards are covered structurally.
"""

from __future__ import annotations

import pathlib

import pytest

from alphaapollo.common.execution.sandbox import manager as mgr
from alphaapollo.common.execution.sandbox.manager import (
    DockerBackend,
    LocalSubprocessBackend,
    SandboxError,
)
from alphaapollo.common.execution.sandbox.protocols import SandboxBackend


# --------------------------------------------------------------------------
# LocalSubprocessBackend (real subprocess)
# --------------------------------------------------------------------------
def test_local_exec_runs_python_and_captures_stdout() -> None:
    be = LocalSubprocessBackend()
    try:
        rec = be.exec("print(23 * 17)")
        assert rec.exit_code == 0
        assert rec.stdout.strip() == "391"
    finally:
        be.release()


def test_local_exec_nonzero_on_error_never_raises() -> None:
    be = LocalSubprocessBackend()
    try:
        rec = be.exec("raise ValueError('boom')")
        assert rec.exit_code != 0
        assert "ValueError" in rec.stderr
    finally:
        be.release()


def test_local_empty_code_is_reported_not_crashed() -> None:
    be = LocalSubprocessBackend()
    try:
        rec = be.exec("   ")
        assert rec.exit_code != 0
    finally:
        be.release()


def test_local_copy_out_copies_workdir_tree(tmp_path: pathlib.Path) -> None:
    be = LocalSubprocessBackend()
    try:
        # write a file into the backend workdir via exec
        be.exec("open('out.txt', 'w').write('local-data')")
        dest = tmp_path / "exported"
        be.copy_out("/ignored", str(dest))
        assert (dest / "out.txt").read_text() == "local-data"
    finally:
        be.release()


def test_local_release_is_idempotent_and_blocks_exec() -> None:
    be = LocalSubprocessBackend()
    workdir = pathlib.Path(be.workdir)
    be.release()
    be.release()  # idempotent, no raise
    assert not workdir.exists()
    with pytest.raises(SandboxError):
        be.exec("print(1)")
    with pytest.raises(SandboxError):
        be.copy_out("/x", "/y")


def test_local_backend_satisfies_protocol() -> None:
    assert isinstance(LocalSubprocessBackend(), SandboxBackend)


# --------------------------------------------------------------------------
# DockerBackend (no docker daemon: bypass __init__, inject fake env)
# --------------------------------------------------------------------------
class _FakeEnvResult:
    def __init__(self, stdout="", stderr="", exit_code=0):
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code

    @property
    def fs_diff(self):
        from dataclasses import dataclass, field

        @dataclass
        class _FsDiff:
            added: list = field(default_factory=list)
            modified: list = field(default_factory=list)
            deleted: list = field(default_factory=list)

        return _FsDiff()


class _FakeEnv:
    def __init__(self):
        self.executed: list[str] = []
        self.closed = False

    def execute(self, cmd):
        self.executed.append(cmd)
        return _FakeEnvResult(stdout="docker-out", exit_code=0)

    def close(self):
        self.closed = True


def _docker_backend_without_daemon(instance_id="abc123"):
    be = object.__new__(DockerBackend)
    be._env = _FakeEnv()
    be._instance_id = instance_id
    be._tool_id = "docker"
    be._network_mode = None
    be._released = False
    return be


def test_docker_exec_maps_envresult_to_record() -> None:
    be = _docker_backend_without_daemon()
    rec = be.exec("echo hi")
    assert rec.stdout == "docker-out"
    assert rec.exit_code == 0
    assert be._env.executed == ["echo hi"]


def test_docker_copy_out_builds_docker_cp_and_fails_loud(monkeypatch) -> None:
    calls = {}

    class _Completed:
        def __init__(self, rc, stderr=""):
            self.returncode = rc
            self.stderr = stderr

    def fake_run(argv, capture_output, text):
        calls["argv"] = argv
        return _Completed(0)

    monkeypatch.setattr(mgr.subprocess, "run", fake_run)
    be = _docker_backend_without_daemon(instance_id="xyz")
    be.copy_out("/workspace", "/host/dest")
    assert calls["argv"] == ["docker", "cp", "openclaw_xyz:/workspace", "/host/dest"]

    def fail_run(argv, capture_output, text):
        return _Completed(1, stderr="no such path")

    monkeypatch.setattr(mgr.subprocess, "run", fail_run)
    with pytest.raises(SandboxError, match="failed to copy"):
        be.copy_out("/nope", "/host/dest")


def test_docker_release_idempotent_and_blocks_exec() -> None:
    be = _docker_backend_without_daemon()
    be.release()
    assert be._env.closed is True
    be.release()  # idempotent
    with pytest.raises(SandboxError):
        be.exec("echo hi")
    with pytest.raises(SandboxError):
        be.copy_out("/x", "/y")


def test_docker_backend_satisfies_protocol() -> None:
    assert isinstance(_docker_backend_without_daemon(), SandboxBackend)
