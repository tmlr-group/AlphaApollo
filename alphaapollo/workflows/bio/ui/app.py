"""Assemble and serve the Workbench.

Left is the task and the controls, right is execution and evidence
(design.md 7.1, 7.2).

Scaffold: no implementation.
"""

from __future__ import annotations

from pathlib import Path


def serve(runs_dir: Path, port: int = 7860) -> None:
    """Serve the Workbench over the runs in ``runs_dir``."""
    raise NotImplementedError("the Workbench is a v2 scaffold; see design.md 7")
