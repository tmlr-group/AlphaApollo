"""Unit + docker tests for the execution-substrate SandboxManager (02-02, EXEC-01).

The quick GPU/Docker-free suite exercises the hardened ``LocalSubprocessBackend``
(the STATE.md known-debt fix: clean non-inherited env + ``resource.setrlimit`` +
fresh ``tempfile.mkdtemp()`` cwd + no network) end-to-end through
``SandboxManager.acquire -> exec -> release``. The ``DockerBackend`` path (which
wraps the existing ``CLISandboxEnv``) is marked ``docker`` and skipped unless a
real Docker daemon is reachable, so the default run stays Docker-free
(``pytest -m "not docker"``).

No Docker/Ray imports at module top level (acceptance criterion); the Docker
probe is lazy inside a fixture.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from alphaapollo.execution import (
    DockerBackend,
    LocalSubprocessBackend,
    SandboxError,
    SandboxManager,
)
from alphaapollo.schema.models import ToolCallRecord


# ---------------------------------------------------------------------------
# Docker availability probe (lazy — keeps module import Docker-free)
# ---------------------------------------------------------------------------
def _docker_available() -> bool:
    """Best-effort probe for a reachable Docker daemon AND a working SDK.

    Returns False on any import/attribute/connection error so the quick suite
    deselects the Docker path cleanly (the env here has a shadowed ``docker``
    namespace package — that must register as unavailable, not as a hard error).
    """
    try:
        import docker  # noqa: PLC0415 (lazy on purpose)

        client = docker.from_env()
        client.ping()
        return True
    except Exception:  # noqa: BLE001 — any failure means "not available"
        return False


requires_docker = pytest.mark.skipif(
    not _docker_available(),
    reason="Docker daemon / SDK not available",
)

# fs_diff is computed via `git status`, so the fs_diff test needs a container image
# that ships git AND exposes a git repo at /work. The image is INJECTED via this env
# var (never hardcoded to a host-local image); the test skips when it is unset.
_GIT_SANDBOX_IMAGE = os.environ.get("APOLLO_GIT_SANDBOX_IMAGE")

requires_git_sandbox_image = pytest.mark.skipif(
    not _GIT_SANDBOX_IMAGE,
    reason="set APOLLO_GIT_SANDBOX_IMAGE to a docker image that ships git + a /work git repo",
)


# ---------------------------------------------------------------------------
# Local-subprocess backend: dispatch + ToolCallRecord shape (EXEC-01)
# ---------------------------------------------------------------------------
def test_acquire_python_returns_local_backend() -> None:
    """acquire(kind='python') -> LocalSubprocessBackend (not Docker)."""
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python")
    try:
        assert isinstance(backend, LocalSubprocessBackend)
    finally:
        backend.release()


def test_acquire_unknown_kind_fails_loud() -> None:
    """An unknown sandbox kind raises ValueError (fail-loud config)."""
    mgr = SandboxManager()
    with pytest.raises(ValueError):
        mgr.acquire(kind="quantum")


def test_local_exec_returns_toolcallrecord_with_exit_code() -> None:
    """acquire->exec->release returns a ToolCallRecord whose exit_code matches."""
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python")
    try:
        record = backend.exec("print('hello-sandbox')")
        assert isinstance(record, ToolCallRecord)
        assert record.exit_code == 0
        assert "hello-sandbox" in record.stdout
        # local backend has no git diff
        assert record.fs_diff == {}
    finally:
        backend.release()


def test_local_exec_nonzero_exit_on_error() -> None:
    """A failing program yields a non-zero exit_code (no raised exception)."""
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python")
    try:
        record = backend.exec("raise SystemExit(3)")
        assert record.exit_code != 0
    finally:
        backend.release()


# ---------------------------------------------------------------------------
# The known-debt fix: clean env, rlimit, temp cwd, no network
# ---------------------------------------------------------------------------
def test_local_backend_does_not_inherit_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host secret in os.environ must NOT be visible to the subprocess.

    This is the os.environ.copy() debt fix (T-02-04). The clean env exposes only
    PATH / PYTHONHASHSEED / PYTHONNOUSERSITE — no host secrets.
    """
    monkeypatch.setenv("APOLLO_TEST_SECRET", "leak-me-if-you-can")
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python")
    try:
        record = backend.exec(
            "import os; print('SECRET=' + os.environ.get('APOLLO_TEST_SECRET', 'ABSENT'))"
        )
        assert "SECRET=ABSENT" in record.stdout
        assert "leak-me-if-you-can" not in record.stdout
    finally:
        backend.release()


def test_local_backend_env_is_minimal() -> None:
    """The subprocess env is the minimal clean set (no broad host inheritance)."""
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python")
    try:
        record = backend.exec(
            "import os; print('KEYS=' + ','.join(sorted(os.environ.keys())))"
        )
        keys = set()
        for line in record.stdout.splitlines():
            if line.startswith("KEYS="):
                payload = line[len("KEYS="):].strip()
                keys = {k for k in payload.split(",") if k}
        # Only the sanctioned minimal keys may appear (no host secrets / proxy).
        assert keys <= {"PATH", "PYTHONHASHSEED", "PYTHONNOUSERSITE", "LC_CTYPE"}
        assert "PATH" in keys
        assert record.stdout  # sanity
    finally:
        backend.release()


def test_local_backend_timeout_returns_nonzero_no_crash() -> None:
    """A timing-out subprocess returns a non-zero ToolCallRecord, no exception escapes."""
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python", timeout=1)
    try:
        record = backend.exec("import time; time.sleep(30)")
        assert isinstance(record, ToolCallRecord)
        assert record.exit_code != 0
        assert "timed out" in record.stderr.lower() or "timeout" in record.stderr.lower()
    finally:
        backend.release()


def test_local_backend_runs_in_fresh_temp_cwd() -> None:
    """The subprocess cwd is a fresh mkdtemp dir, not the test's cwd."""
    here = os.getcwd()
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python")
    try:
        record = backend.exec("import os; print('CWD=' + os.getcwd())")
        cwd_line = next(
            (ln for ln in record.stdout.splitlines() if ln.startswith("CWD=")), ""
        )
        sub_cwd = cwd_line[len("CWD="):].strip()
        assert sub_cwd
        assert sub_cwd != here
    finally:
        backend.release()


# ---------------------------------------------------------------------------
# Isolation (EXEC-01 / T-02-08): two local backends do not share a cwd
# ---------------------------------------------------------------------------
def test_two_local_backends_are_isolated() -> None:
    """A file written in backend A is NOT visible in backend B (distinct cwds)."""
    mgr = SandboxManager()
    a = mgr.acquire(kind="python")
    b = mgr.acquire(kind="python")
    try:
        a.exec("open('marker.txt', 'w').write('from-A')")
        record_b = b.exec(
            "import os; print('SEES=' + str(os.path.exists('marker.txt')))"
        )
        assert "SEES=False" in record_b.stdout
        # And the cwds themselves differ.
        assert a.workdir != b.workdir
        assert pathlib.Path(a.workdir).exists()
    finally:
        a.release()
        b.release()


def test_release_cleans_up_temp_cwd() -> None:
    """release() removes the backend's temp cwd."""
    mgr = SandboxManager()
    backend = mgr.acquire(kind="python")
    workdir = backend.workdir
    assert pathlib.Path(workdir).exists()
    backend.release()
    assert not pathlib.Path(workdir).exists()


# ---------------------------------------------------------------------------
# #29-C: untested fail-loud / defensive branches (local backend)
# ---------------------------------------------------------------------------
def test_exec_after_release_raises() -> None:
    """Calling exec() on a released backend raises SandboxError (#29-C)."""
    backend = SandboxManager().acquire(kind="python")
    backend.release()
    with pytest.raises(SandboxError):
        backend.exec("print('after-release')")


def test_empty_cmd_returns_no_code_message() -> None:
    """A blank command returns a non-zero 'No code provided' record (#29-C)."""
    backend = SandboxManager().acquire(kind="python")
    try:
        record = backend.exec("   ")
        assert record.exit_code != 0
        assert "No code provided" in record.stderr
    finally:
        backend.release()


def test_nonpositive_timeout_raises() -> None:
    """acquire(timeout<=0) raises ValueError (#29-C)."""
    with pytest.raises(ValueError):
        SandboxManager().acquire(kind="python", timeout=0)


def test_unexpected_exec_error_is_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected error inside exec is caught into a non-zero record, not raised (#29-C).

    Forces the generic ``except Exception`` never-crash branch by making the
    underlying subprocess.run blow up with a non-timeout error.
    """
    import alphaapollo.execution.sandbox_manager as sm

    def _boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("boom-in-subprocess")

    backend = SandboxManager().acquire(kind="python")
    try:
        monkeypatch.setattr(sm.subprocess, "run", _boom)
        record = backend.exec("print('x')")
        assert record.exit_code != 0
        assert "boom-in-subprocess" in record.stderr
    finally:
        backend.release()


def test_release_is_idempotent() -> None:
    """Calling release() twice is safe (no exception) (#29-C)."""
    backend = SandboxManager().acquire(kind="python")
    backend.release()
    backend.release()  # must not raise


# ---------------------------------------------------------------------------
# #29-B1: rlimit is actually enforced (not merely configured)
# ---------------------------------------------------------------------------
def test_local_backend_rlimit_caps_cpu() -> None:
    """A CPU-bound runaway is killed by RLIMIT_CPU, not by the wall-clock timeout (#29-B1).

    With cpu_seconds=1 and a generous wall timeout, a busy loop must be killed by
    the CPU rlimit (SIGXCPU -> negative returncode), and the record must NOT carry
    the 'timed out' message — proving the resource cap fired, not the timeout
    backstop. If rlimits were not applied, only the wall timeout could stop it.
    """
    backend = SandboxManager().acquire(kind="python", cpu_seconds=1, timeout=30)
    try:
        record = backend.exec("while True:\n    pass\n")
        assert record.exit_code != 0
        assert "timed out" not in record.stderr.lower(), (
            "runaway was stopped by the wall timeout, not RLIMIT_CPU"
        )
    finally:
        backend.release()


# ---------------------------------------------------------------------------
# Docker backend (guarded — only runs with a real daemon)
# ---------------------------------------------------------------------------
@pytest.mark.docker
@requires_docker
def test_acquire_cli_returns_docker_backend() -> None:
    """acquire(kind in {cli,lean,swe}) -> DockerBackend with a distinct container."""
    mgr = SandboxManager()
    backend = mgr.acquire(kind="cli", image="ubuntu:22.04")
    try:
        assert isinstance(backend, DockerBackend)
        record = backend.exec("echo docker-hello")
        assert isinstance(record, ToolCallRecord)
        assert record.exit_code == 0
        assert "docker-hello" in record.stdout
    finally:
        backend.release()


@pytest.mark.docker
@requires_docker
def test_two_docker_backends_have_distinct_containers() -> None:
    """Two acquired DockerBackends use distinct instance_ids (no cross-leak)."""
    mgr = SandboxManager()
    a = mgr.acquire(kind="cli", image="ubuntu:22.04")
    b = mgr.acquire(kind="cli", image="ubuntu:22.04")
    try:
        assert a.instance_id != b.instance_id
    finally:
        a.release()
        b.release()


@pytest.mark.docker
@requires_docker
@requires_git_sandbox_image
def test_docker_fs_diff_reports_created_file() -> None:
    """DockerBackend maps a real git fs_diff onto ToolCallRecord.fs_diff (#29).

    fs_diff is computed from `git status`, so this needs a git-equipped image with
    a git repo at /work (injected via APOLLO_GIT_SANDBOX_IMAGE — never a hardcoded
    host-local image). Creating an untracked file must surface it in
    fs_diff['created'] — the asdict(FsDiff) mapping that no other test exercises.
    Drop the fs_diff mapping in _envresult_to_record and this fails.
    """
    backend = SandboxManager().acquire(
        kind="cli", image=_GIT_SANDBOX_IMAGE, workdir="/work"
    )
    try:
        record = backend.exec("echo hello > apollo_fs_diff_probe.txt")
        assert record.exit_code == 0
        assert isinstance(record.fs_diff, dict)
        created = record.fs_diff.get("created", [])
        assert any(p.endswith("apollo_fs_diff_probe.txt") for p in created), record.fs_diff
    finally:
        backend.release()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
