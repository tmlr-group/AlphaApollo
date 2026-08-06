"""Canonical run_dir layout (Phase 0 micro-contract a).

``RunDirLayout.root`` is **one problem's** directory. In a batch, each problem gets its
own root under the run, i.e. ``<workdir>/run-NNNN/pNNNN/{traj.jsonl, artifacts/,
generation/, summary.json, REPLAY.md}`` -- a per-problem root so the ``generation/``
subtree is never shared across problems.

This replaces the two layouts in the tree today, which this contract reconciles: the
harness currently writes ``run-NNNN/pNNNN.jsonl`` + ``pNNNN-artifacts`` (flat, per
problem file), and ``dump_run`` writes ``<label>/{traj.jsonl, artifacts}``. Migrating
``harness.py`` and ``dump_run.py`` onto this one layout is Jinbo's H1 task; Phase 0
only freezes the shape so the generation subtree (Yiming) and the run_dir writers
(loop/harness) agree on where things live. Ownership: the ``generation/`` subtree is
written by the solver-side capture (Yiming); the loop and harness write everything else.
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
        """Plane-3 generation subtree. Solver-side (Yiming) owns writes here."""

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
