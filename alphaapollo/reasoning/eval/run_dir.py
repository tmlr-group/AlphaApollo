"""Evaluation-owned run directory layout.

``RunDirLayout.root`` is **one problem's** directory. In a batch, each problem gets its
own root under the run, i.e. ``<workdir>/run-NNNN/pNNNN/{traj.jsonl, artifacts/,
generation/, summary.json, REPLAY.md}`` -- a per-problem root so the ``generation/``
subtree is never shared across problems.

The evaluation application owns the per-problem summary and replay files. Runtime
generation capture owns the ``generation/`` subtree, while the canonical Workflow
executor records trajectory events and artifacts through the shared store.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ["RunDirLayout"]


@dataclass(frozen=True)
class RunDirLayout:
    """Paths under one run directory. Frozen so a layout value cannot be re-pointed."""

    root: Path

    @property
    def trajectory(self) -> Path:
        return self.root / "traj.jsonl"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def generation(self) -> Path:
        """Plane-3 generation subtree, owned by runtime generation capture."""

        return self.root / "generation"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    @property
    def replay(self) -> Path:
        return self.root / "REPLAY.md"

    def ensure(self) -> RunDirLayout:
        """Create the run root and the artifacts subtree; return self for chaining."""

        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts.mkdir(parents=True, exist_ok=True)
        return self

    def ensure_generation(self) -> Path:
        """Create and return the generation subtree (called only by the capture side)."""

        self.generation.mkdir(parents=True, exist_ok=True)
        return self.generation
