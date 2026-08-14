"""Compose and execute the full Apollo-Bio workflow.

The v1 entry point is ``scripts/run_bio_loop.py``, which runs one loop over one
task with one predictor. This is the level above: data preparation, the loop,
the checks and the report as a single run producing a single run directory.

Scaffold: no implementation.
"""

from __future__ import annotations

from pathlib import Path


def run_bio_task(config: Path, out: Path) -> Path:
    """Run one composed bio task end to end; returns its run directory."""
    raise NotImplementedError("the composed bio workflow is a v2 scaffold; see design.md 5")
