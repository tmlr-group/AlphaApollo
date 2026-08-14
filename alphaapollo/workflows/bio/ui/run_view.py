"""Turn ``traj.jsonl`` into what the Workbench displays.

The only place that reads the trajectory format, so a change to the event schema
lands in one file rather than across the components.

Scaffold: no implementation.
"""

from __future__ import annotations

from pathlib import Path


def build_view(run_dir: Path) -> dict:
    """Read one run's trajectory and return the display model for it."""
    raise NotImplementedError("the run view is a v2 scaffold; see design.md 7.3")
