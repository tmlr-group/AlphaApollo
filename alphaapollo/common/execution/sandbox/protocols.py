"""Policy-free sandbox execution seam.

These protocols freeze the *shape* of the sandbox substrate, not any backend
policy. Concrete backends (rootless Podman, Docker/CLISandboxEnv, local
subprocess), lifecycle policy, snapshot mechanics and workspace export are
implementations that satisfy these protocols; benchmark, reward and solve policy
stay outside Common.

Mirrors the house style of ``common/execution/protocols.py`` and
``reasoning/protocols.py``: ``runtime_checkable`` structural protocols plus a
frozen lifecycle enum, no injectable ``Callable`` aliases (those stay module-local),
no concrete implementation.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from alphaapollo.schema.models import ToolCallRecord

if TYPE_CHECKING:
    from alphaapollo.common.execution.artifact_store import ArtifactStore


@dataclass(frozen=True, slots=True)
class OutputChunk:
    """One decoded stdout/stderr update emitted while a command is running."""

    stream: Literal["stdout", "stderr"]
    text: str


@runtime_checkable
class OutputSink(Protocol):
    def __call__(self, chunk: OutputChunk) -> None: ...


class CancellationToken:
    """Thread-safe cooperative cancellation signal for one tool attempt."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)


@runtime_checkable
class SandboxBackend(Protocol):
    """A sandbox backend: run a command, tear down, and export the workspace.

    Satisfied by the rootless-Podman, Docker and local-subprocess backends. All
    three return a persistent :class:`~alphaapollo.schema.models.ToolCallRecord`
    (stdout/stderr/exit_code plus fs_diff/cost evidence); a tool-command failure is
    captured in the record, never raised (the never-crash boundary).
    """

    def exec(self, cmd: str) -> ToolCallRecord: ...

    def release(self) -> None: ...

    def copy_out(self, container_path: str, host_dest: str) -> None: ...


@runtime_checkable
class StreamingSandboxBackend(Protocol):
    """Optional backend capability for live output, cancellation, and artifacts."""

    def exec_stream(
        self,
        cmd: str,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> ToolCallRecord: ...


@runtime_checkable
class Snapshotter(Protocol):
    """Snapshot/restore a workspace directory to a content-addressed ref.

    Satisfied by ``WorkspaceSnapshotter``; injected into sandbox sessions and the
    verifier workspace so a filesystem can be checkpointed and rolled back.
    ``snapshot`` returns a deterministic ref (sha256 of a canonical tar); ``restore``
    round-trips the tree back to that ref.
    """

    def snapshot(self, workspace: str) -> str: ...

    def restore(self, workspace: str, ref: str) -> None: ...


class SandboxLifecycle(str, Enum):
    """How long a sandbox lives before a new one is built.

    The scheduler/loop chooses the policy; the lifecycle manager enforces it.
    """

    PER_PROBLEM = "per_problem"
    PER_BRANCH = "per_branch"
    PER_CALL = "per_call"


__all__ = [
    "CancellationToken",
    "OutputChunk",
    "OutputSink",
    "SandboxBackend",
    "SandboxLifecycle",
    "Snapshotter",
    "StreamingSandboxBackend",
]
