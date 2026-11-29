# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Stable imports for execution workspace contracts and implementations.

Implementations are split by responsibility under ``execution._workspace``;
this module exposes the canonical public API for those owned implementations.
"""

from alphacore.artifacts.store import ArtifactStore, InMemoryArtifactStore
from alphacore.execution.workspace.lease import WorkspaceLease, WorkspaceProvider
from alphacore.execution.workspace.snapshot import SnapshotError, WorkspaceSnapshotter

from alphaapollo.tool_execution._workspace.export import (
    RUNS_DIR_ENV,
    RUNS_MAX_ENV,
    ExportResult,
    WorkspaceExporter,
    WorkspaceExportError,
)
from alphaapollo.tool_execution._workspace.verifier import (
    VerifierWorkspace,
    VerifierWorkspaceError,
)

__all__ = [
    "ArtifactStore",
    "ExportResult",
    "InMemoryArtifactStore",
    "RUNS_DIR_ENV",
    "RUNS_MAX_ENV",
    "SnapshotError",
    "VerifierWorkspace",
    "VerifierWorkspaceError",
    "WorkspaceExportError",
    "WorkspaceExporter",
    "WorkspaceLease",
    "WorkspaceProvider",
    "WorkspaceSnapshotter",
]
