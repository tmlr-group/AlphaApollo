"""GPU/Podman-free tests for podman_cli (argv construction + injectable runner).

A FAKE runner records every podman argv and returns a canned PodmanResult, so these
tests assert the COMMANDS are built correctly — no Podman binary required. The
security boundary is asserted directly: --network none by default, and NEVER a
-v/--volume host mount.
"""

from __future__ import annotations

import sys

import pytest

from alphaapollo.common.execution.sandbox.podman_cli import (
    WORKSPACE,
    PodmanCliError,
    PodmanResult,
    container_exists,
    copy_out,
    exec_in,
    kill_container,
    remove_container,
    run_container,
    streaming_runner,
)
from alphaapollo.common.execution.sandbox.protocols import CancellationToken


class _FakeRunner:
    """Records every argv it is called with; returns a configurable result."""

    def __init__(self, result: PodmanResult | None = None) -> None:
        self.calls: list[list[str]] = []
        self._result = result or PodmanResult(stdout="", stderr="", exit_code=0)

    def __call__(self, argv):
        self.calls.append(list(argv))
        return self._result

    @property
    def last(self) -> list[str]:
        return self.calls[-1]


# --- run_container -----------------------------------------------------------
def test_run_container_argv_detached_named_no_network_no_mount() -> None:
    r = _FakeRunner(PodmanResult(stdout="abc123", stderr="", exit_code=0))
    result = run_container("box1", "python:3.11-slim", runner=r)
    argv = r.last
    assert argv[:2] == ["podman", "run"]
    assert "-d" in argv
    assert argv[argv.index("--name") + 1] == "box1"
    # security: no network by default
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    # security: NEVER a host mount
    assert "-v" not in argv and "--volume" not in argv
    # long-lived container creates the stable in-container workspace first
    assert argv[-3:] == [
        "sh",
        "-c",
        f"mkdir -p {WORKSPACE} && exec sleep infinity",
    ]
    assert argv[-4] == "python:3.11-slim"
    assert result.stdout == "abc123"


def test_run_container_network_true_omits_network_none() -> None:
    r = _FakeRunner()
    run_container("box1", "img", network=True, runner=r)
    assert "--network" not in r.last


def test_run_container_resource_caps_emitted() -> None:
    r = _FakeRunner()
    run_container("box1", "img", memory_bytes=2 * 1024**3, cpus=1.5, pids_limit=64, runner=r)
    argv = r.last
    assert argv[argv.index("--memory") + 1] == f"{2 * 1024**3}b"
    assert argv[argv.index("--cpus") + 1] == "1.5"
    assert argv[argv.index("--pids-limit") + 1] == "64"


def test_run_container_rejects_empty_image_and_name() -> None:
    r = _FakeRunner()
    with pytest.raises(PodmanCliError, match="image"):
        run_container("box1", "", runner=r)
    with pytest.raises(PodmanCliError, match="name"):
        run_container("", "img", runner=r)


def test_run_container_rejects_nonpositive_caps() -> None:
    r = _FakeRunner()
    with pytest.raises(PodmanCliError, match="memory_bytes"):
        run_container("b", "img", memory_bytes=0, runner=r)
    with pytest.raises(PodmanCliError, match="cpus"):
        run_container("b", "img", cpus=0, runner=r)
    with pytest.raises(PodmanCliError, match="pids_limit"):
        run_container("b", "img", pids_limit=-1, runner=r)


# --- exec_in -----------------------------------------------------------------
def test_exec_in_passes_command_as_single_argv_element() -> None:
    r = _FakeRunner(PodmanResult(stdout="391\n", stderr="", exit_code=0))
    dangerous = "print(1); rm -rf /  # metachars stay one arg"
    result = exec_in("box1", dangerous, runner=r)
    argv = r.last
    assert argv[:7] == ["podman", "exec", "--workdir", WORKSPACE, "box1", "bash", "-c"]
    # the whole command is ONE argv element — no host-side shell splitting/injection
    assert argv[7] == dangerous
    assert len(argv) == 8
    assert result.stdout == "391\n"


def test_exec_in_rejects_empty_name() -> None:
    with pytest.raises(PodmanCliError, match="name"):
        exec_in("", "echo hi", runner=_FakeRunner())


def test_exec_in_propagates_nonzero_exit() -> None:
    r = _FakeRunner(PodmanResult(stdout="", stderr="boom", exit_code=1))
    result = exec_in("box1", "false", runner=r)
    assert result.exit_code == 1
    assert result.stderr == "boom"


def test_streaming_runner_emits_live_chunks_and_can_be_cancelled() -> None:
    token = CancellationToken()
    chunks = []

    def on_output(chunk) -> None:
        chunks.append(chunk)
        if "ready" in chunk.text:
            token.cancel()

    result = streaming_runner(
        [
            sys.executable,
            "-c",
            "import time; print('ready', flush=True); time.sleep(30)",
        ],
        timeout_seconds=10,
        on_output=on_output,
        cancellation=token,
    )

    assert result.cancelled is True
    assert result.timed_out is False
    assert result.exit_code == 130
    assert any(chunk.stream == "stdout" and "ready" in chunk.text for chunk in chunks)
    assert result.stdout == "ready\n"
    assert result.stdout_capture_path is not None
    result.stdout_capture_path.unlink()
    assert result.stderr_capture_path is not None
    result.stderr_capture_path.unlink()


# --- remove_container --------------------------------------------------------
def test_remove_container_argv() -> None:
    r = _FakeRunner()
    remove_container("box1", runner=r)
    assert r.last == ["podman", "rm", "-f", "box1"]


def test_remove_container_rejects_empty_name() -> None:
    with pytest.raises(PodmanCliError, match="name"):
        remove_container("", runner=_FakeRunner())


# --- kill_container ----------------------------------------------------------
def test_kill_container_argv() -> None:
    r = _FakeRunner()
    kill_container("box1", runner=r)
    assert r.last == ["podman", "kill", "box1"]


# --- container_exists --------------------------------------------------------
def test_container_exists_true_on_zero_exit() -> None:
    r = _FakeRunner(PodmanResult(stdout="", stderr="", exit_code=0))
    assert container_exists("box1", runner=r) is True
    assert r.last == ["podman", "container", "exists", "box1"]


def test_container_exists_false_on_nonzero_exit() -> None:
    r = _FakeRunner(PodmanResult(stdout="", stderr="", exit_code=1))
    assert container_exists("box1", runner=r) is False


# --- copy_out ----------------------------------------------------------------
def test_copy_out_builds_podman_cp_argv() -> None:
    r = _FakeRunner(PodmanResult(stdout="", stderr="", exit_code=0))
    copy_out("box1", "/workspace", "/host/dest", runner=r)
    assert r.last == ["podman", "cp", "box1:/workspace", "/host/dest"]


def test_copy_out_returns_nonzero_not_raise() -> None:
    r = _FakeRunner(PodmanResult(stdout="", stderr="no such path", exit_code=1))
    res = copy_out("box1", "/nope", "/host/dest", runner=r)
    assert res.exit_code == 1


def test_copy_out_rejects_empty_args() -> None:
    for a, b, c in [("", "/w", "/d"), ("box", "", "/d"), ("box", "/w", "")]:
        with pytest.raises(PodmanCliError):
            copy_out(a, b, c, runner=_FakeRunner())


# --- resource caps: cpu_seconds / max_open_files / cpus (Yiming P1+P2) ---------
def test_run_container_emits_ulimit_cpu_and_nofile() -> None:
    r = _FakeRunner()
    run_container(
        "box",
        "img",
        network=False,
        cpu_seconds=3,
        max_open_files=128,
        runner=r,
    )
    assert "--ulimit" in r.last
    assert "cpu=3" in r.last
    assert "nofile=128" in r.last


def test_nofile_is_floored_at_64() -> None:
    r = _FakeRunner()
    run_container("box", "img", max_open_files=16, runner=r)
    # a tiny nofile would stop the container from starting; floored to 64
    assert "nofile=64" in r.last


def test_cpus_rate_cap_still_emitted() -> None:
    r = _FakeRunner()
    run_container("box", "img", cpus=0.5, runner=r)
    assert "--cpus" in r.last and "0.5" in r.last


def test_cpu_seconds_must_be_positive() -> None:
    with pytest.raises(PodmanCliError):
        run_container("box", "img", cpu_seconds=0, runner=_FakeRunner())


def test_max_open_files_must_be_positive() -> None:
    with pytest.raises(PodmanCliError):
        run_container("box", "img", max_open_files=0, runner=_FakeRunner())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
