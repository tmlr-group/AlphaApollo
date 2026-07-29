"""Structural contract tests for the sandbox protocols (house style).

Assert the concrete backends and snapshotter satisfy the runtime_checkable
protocols, so an owner cannot drift the seam without breaking these.
"""

from __future__ import annotations

from alphaapollo.common.execution.sandbox.protocols import (
    SandboxBackend,
    SandboxLifecycle,
    Snapshotter,
)


def test_podman_backend_satisfies_sandbox_backend() -> None:
    from alphaapollo.common.execution.sandbox.podman_backend import PodmanBackend

    assert issubclass(PodmanBackend, SandboxBackend)


def test_docker_and_local_backends_satisfy_sandbox_backend() -> None:
    from alphaapollo.common.execution.sandbox.manager import (
        DockerBackend,
        LocalSubprocessBackend,
    )

    assert issubclass(DockerBackend, SandboxBackend)
    assert issubclass(LocalSubprocessBackend, SandboxBackend)


def test_snapshotter_protocol_satisfied() -> None:
    from alphaapollo.common.execution.workspace.snapshotter import WorkspaceSnapshotter

    assert issubclass(WorkspaceSnapshotter, Snapshotter)


def test_lifecycle_enum_values() -> None:
    assert {m.value for m in SandboxLifecycle} == {
        "per_problem",
        "per_branch",
        "per_call",
    }
