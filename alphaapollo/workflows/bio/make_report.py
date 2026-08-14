"""Render a run into a report where every claim points at an artifact.

Evidence-grounded means a sentence with no artifact behind it does not get
written, rather than getting written and footnoted. The report is built from the
run directory alone, so it can be regenerated from a replay bundle.

Scaffold: no implementation.
"""

from __future__ import annotations

from pathlib import Path


def make_report(run_dir: Path, out: Path) -> Path:
    """Write the report for one run and return its path."""
    raise NotImplementedError("report rendering is a v2 scaffold; see design.md 5")
