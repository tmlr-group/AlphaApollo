"""alphaapollo.session — single-branch ProblemSession mechanics (SESSION-*).

Public barrel for the session-loop structural state: the ``ProgramGraph`` ops +
``BranchState`` status transitions (SESSION-02) and the 4-file ``Workspace``
generator (SESSION-03, D-12). Mirrors the ``alphaapollo/execution/__init__.py``
re-export idiom and imports **NO verl symbols** (XCUT-02).

Import direction: this package imports *from* ``alphaapollo.schema`` (the frozen
bus) and *over* ``alphaapollo.execution`` / ``alphaapollo.verifiers`` (Phase-2
kernels), never the reverse.

03-05 extends this barrel with the ``ProblemSession`` lifecycle (SESSION-01) and
the ``SolutionPackageBuilder`` (SESSION-04).
"""

from __future__ import annotations

from alphaapollo.session.problem_session import (
    ProblemSessionError,
    ProblemSessionManager,
)
from alphaapollo.session.program_graph import (
    ProgramGraphError,
    add_node,
    fork,
    next_node,
    transition,
)
from alphaapollo.session.solution_builder import (
    SolutionPackageBuilder,
    SolutionPackageError,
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
    # problem_session (SESSION-01)
    "ProblemSessionManager",
    "ProblemSessionError",
    # solution_builder (SESSION-04)
    "SolutionPackageBuilder",
    "SolutionPackageError",
]
