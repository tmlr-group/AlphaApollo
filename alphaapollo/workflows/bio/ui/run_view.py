"""Stable run-to-view projection facade.

Current discovery manifests and historical response-scoring summaries have
different scientific contracts. Dispatch by the manifest that actually exists;
the current path never imports the legacy loop.
"""

from __future__ import annotations

from pathlib import Path

METRICS = {
    "effect_real": "measured distance from control",
    "effect_pred": "predicted distance from control",
    "pearson_delta": "correlation of predicted with real change",
    "deg_overlap": "top-50 moved genes shared",
    "recall_at_budget": "fraction of real hits recovered within the fixed proposal budget",
    "recall_at_fdr": "best recall at or below the fixed false-discovery-rate threshold",
}


def find_runs(runs_dir: Path) -> list[Path]:
    """Return every supported run directory below ``runs_dir``, newest first."""

    found = {
        path.parent for name in ("summary.json", "demo_run.json") for path in runs_dir.rglob(name)
    }
    return sorted(found, key=lambda run: -run.stat().st_mtime)


def build_view(run_dir: Path) -> dict:
    """Project exactly one supported manifest, refusing ambiguous run directories."""

    discovery = (run_dir / "demo_run.json").is_file()
    legacy = (run_dir / "summary.json").is_file()
    if discovery and legacy:
        raise ValueError("run directory contains both demo_run.json and summary.json")
    if discovery:
        from alphaapollo.workflows.bio.ui.discovery_view import build_discovery_view

        return build_discovery_view(run_dir)
    if legacy:
        from alphaapollo.workflows.bio.ui.legacy_view import build_legacy_view

        return build_legacy_view(run_dir)
    raise FileNotFoundError(f"no supported Apollo-Bio manifest under {run_dir}")


__all__ = ["METRICS", "build_view", "find_runs"]
