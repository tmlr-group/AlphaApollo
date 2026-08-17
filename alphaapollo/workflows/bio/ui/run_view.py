"""Project current Apollo-Bio discovery runs into the UI view model."""

from __future__ import annotations

from pathlib import Path

METRICS = {
    "recall_at_budget": "fraction of real hits recovered within the fixed proposal budget",
    "recall_at_fdr": "best recall at or below the fixed false-discovery-rate threshold",
}


def find_runs(runs_dir: Path) -> list[Path]:
    """Return every discovery run directory below ``runs_dir``, newest first."""

    found = {path.parent for path in runs_dir.rglob("demo_run.json")}
    return sorted(found, key=lambda run: -run.stat().st_mtime)


def build_view(run_dir: Path) -> dict:
    """Project one ``demo_run.json`` manifest."""

    if (run_dir / "demo_run.json").is_file():
        from alphaapollo.workflows.bio.ui.discovery_view import build_discovery_view

        return build_discovery_view(run_dir)
    raise FileNotFoundError(f"no supported Apollo-Bio manifest under {run_dir}")


__all__ = ["METRICS", "build_view", "find_runs"]
