"""alphaapollo.session — single-branch ProblemSession mechanics (SESSION-*).

Public barrel for the session-loop structural state: the ``ProgramGraph`` ops +
``BranchState`` status transitions (SESSION-02) and the 4-file ``Workspace``
generator (SESSION-03, D-12). Mirrors the ``alphaapollo/execution/__init__.py``
re-export idiom and imports **NO verl symbols** (XCUT-02).

Import direction: this package imports *from* ``alphaapollo.schema`` (the frozen
bus) and *over* ``alphaapollo.execution`` / ``alphaapollo.verifiers`` (Phase-2
kernels), never the reverse.

NOTE: 03-05 extends this barrel with ``ProblemSession`` / ``SolutionPackageBuilder``;
append to ``__all__`` below (do not import those — they do not exist yet).
"""

from __future__ import annotations

from alphaapollo.session.program_graph import (
    ProgramGraphError,
    add_node,
    fork,
    next_node,
    transition,
)
from alphaapollo.session.workspace import WorkspaceError, generate_workspace

__all__ = [
    # program_graph (SESSION-02)
    "ProgramGraphError",
    "add_node",
    "next_node",
    "fork",
    "transition",
    # workspace (SESSION-03)
    "generate_workspace",
    "WorkspaceError",
]
