"""alphaapollo.trajectory — the append-only typed-event log (TRAJ-01/02, XCUT-04).

Public barrel for the Phase-3 persistence seam. Mirrors the
``alphaapollo/execution/__init__.py`` re-export idiom and imports **NO verl
symbols** (XCUT-02) and no GPU/Docker runtime — the store is stdlib + the frozen
schema bus + the local content-addressed ArtifactStore only.

Import direction: this package imports *from* ``alphaapollo.schema`` (the frozen
bus) and *over* ``alphaapollo.execution`` (the ArtifactStore blob backend), never
the reverse.
"""

from __future__ import annotations

from alphaapollo.trajectory.store import TrajectoryStore, TrajectoryStoreError

__all__ = [
    "TrajectoryStore",
    "TrajectoryStoreError",
]
