"""alphaapollo.execution — the execution substrate (EXEC-01..04).

Public barrel for the sandboxing, tool-registry, artifact-store and
workspace-snapshot halves of the execution/verification kernel. Mirrors the
``alphaapollo/schema/__init__.py`` re-export idiom and imports **NO verl
symbols** (XCUT-02) — the DockerBackend reaches the Docker SDK only lazily,
through the public ``CLISandboxEnv`` surface.

Import direction: this package imports *from* ``alphaapollo.schema`` (the frozen
bus) and *over* ``alphaapollo.core`` (the Docker sandbox), never the reverse.
"""

from __future__ import annotations

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.execution.sandbox_manager import (
    Backend,
    DockerBackend,
    LocalSubprocessBackend,
    SandboxError,
    SandboxManager,
)
from alphaapollo.execution.tool_registry import ToolRegistry, ToolRegistryError
from alphaapollo.execution.workspace_snapshotter import (
    SnapshotError,
    WorkspaceSnapshotter,
)

__all__ = [
    "ArtifactStore",
    "Backend",
    "DockerBackend",
    "LocalSubprocessBackend",
    "SandboxError",
    "SandboxManager",
    "SnapshotError",
    "ToolRegistry",
    "ToolRegistryError",
    "WorkspaceSnapshotter",
]
