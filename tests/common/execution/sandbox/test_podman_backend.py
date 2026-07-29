"""GPU/Podman-free tests for PodmanBackend (contract + profile + result mapping).

A FAKE podman_cli runner records every argv and returns canned results, so these
tests verify the backend WITHOUT Podman: it starts a container from the profile,
maps podman exec output onto ToolCallRecord, releases idempotently, and enforces the
security boundary (--network none, no -v).
"""

from __future__ import annotations

import pytest

from alphaapollo.common.execution.sandbox.podman_backend import PodmanBackend, PodmanBackendError
from alphaapollo.common.execution.sandbox.podman_cli import PodmanResult
from alphaapollo.common.execution.sandbox.profiles import LEAN_DEFAULT, PYTHON_DEFAULT
from alphaapollo.schema.models import ToolCallRecord


class _ScriptedRunner:
    """Records argv and returns queued/canned PodmanResults keyed by podman subcommand."""

    def __init__(self, *, exec_result: PodmanResult | None = None, run_exit: int = 0) -> None:
        self.calls: list[list[str]] = []
        self._exec_result = exec_result or PodmanResult(stdout="", stderr="", exit_code=0)
        self._run_exit = run_exit

    def __call__(self, argv):
        argv = list(argv)
        self.calls.append(argv)
        sub = argv[1] if len(argv) > 1 else ""
        if sub == "run":
            return PodmanResult(stdout="containerid", stderr="", exit_code=self._run_exit)
        if sub == "exec":
            return self._exec_result
        if sub == "rm":
            return PodmanResult(stdout="", stderr="", exit_code=0)
        return PodmanResult(stdout="", stderr="", exit_code=0)

    def argvs_for(self, sub: str) -> list[list[str]]:
        return [c for c in self.calls if len(c) > 1 and c[1] == sub]


# --- container image required ------------------------------------------------
def test_backend_requires_profile_with_image() -> None:
    # PYTHON_DEFAULT has image=None (local subprocess kind) → rejected for podman.
    with pytest.raises(PodmanBackendError, match="image"):
        PodmanBackend(profile=PYTHON_DEFAULT, runner=_ScriptedRunner())


# --- startup ------------------------------------------------------------------
def test_backend_starts_container_from_profile_image_no_network_no_mount() -> None:
    r = _ScriptedRunner()
    backend = PodmanBackend(profile=LEAN_DEFAULT, instance_id="abc", runner=r)
    run_argv = r.argvs_for("run")[0]
    assert backend.container_name == "apollo_pod_abc"
    assert "apollo_pod_abc" in run_argv
    assert LEAN_DEFAULT.image in run_argv
    # security: LEAN_DEFAULT.network is False → --network none, and never -v
    assert "--network" in run_argv and run_argv[run_argv.index("--network") + 1] == "none"
    assert "-v" not in run_argv and "--volume" not in run_argv


def test_backend_raises_when_container_start_fails() -> None:
    r = _ScriptedRunner(run_exit=125)
    with pytest.raises(PodmanBackendError, match="failed to start"):
        PodmanBackend(profile=LEAN_DEFAULT, runner=r)


# --- exec mapping -------------------------------------------------------------
def test_exec_maps_podman_result_to_toolcallrecord() -> None:
    r = _ScriptedRunner(exec_result=PodmanResult(stdout="391\n", stderr="", exit_code=0))
    backend = PodmanBackend(profile=LEAN_DEFAULT, instance_id="abc", runner=r)
    record = backend.exec("python3 -c 'print(23*17)'")
    assert isinstance(record, ToolCallRecord)
    assert record.stdout == "391\n"
    assert record.exit_code == 0
    exec_argv = r.argvs_for("exec")[0]
    assert exec_argv[:3] == ["podman", "exec", "apollo_pod_abc"]
    assert exec_argv[-1] == "python3 -c 'print(23*17)'"  # command is one argv element


def test_exec_propagates_nonzero_exit() -> None:
    r = _ScriptedRunner(exec_result=PodmanResult(stdout="", stderr="err", exit_code=1))
    backend = PodmanBackend(profile=LEAN_DEFAULT, runner=r)
    record = backend.exec("false")
    assert record.exit_code == 1
    assert record.stderr == "err"


# --- release ------------------------------------------------------------------
def test_release_removes_container_and_is_idempotent() -> None:
    r = _ScriptedRunner()
    backend = PodmanBackend(profile=LEAN_DEFAULT, instance_id="abc", runner=r)
    backend.release()
    backend.release()  # second release is a no-op
    rm_calls = r.argvs_for("rm")
    assert rm_calls == [["podman", "rm", "-f", "apollo_pod_abc"]]  # exactly one rm


def test_exec_after_release_raises() -> None:
    backend = PodmanBackend(profile=LEAN_DEFAULT, runner=_ScriptedRunner())
    backend.release()
    with pytest.raises(PodmanBackendError, match="released"):
        backend.exec("echo hi")


# --- isolation ----------------------------------------------------------------
def test_distinct_instances_get_distinct_container_names() -> None:
    r = _ScriptedRunner()
    a = PodmanBackend(profile=LEAN_DEFAULT, runner=r)
    b = PodmanBackend(profile=LEAN_DEFAULT, runner=r)
    assert a.container_name != b.container_name


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))


def test_backend_forwards_profile_cpu_and_nofile_caps_to_run() -> None:
    import dataclasses

    r = _ScriptedRunner()
    prof = dataclasses.replace(LEAN_DEFAULT, cpu_seconds=5, max_open_files=128, cpus=0.5)
    PodmanBackend(profile=prof, instance_id="caps", runner=r)
    run_argv = r.argvs_for("run")[0]
    assert "cpu=5" in run_argv  # RLIMIT_CPU wired (Yiming P1)
    assert "nofile=128" in run_argv  # RLIMIT_NOFILE wired (Yiming P1)
    assert "--cpus" in run_argv and "0.5" in run_argv  # rate cap wired (Yiming P2)
