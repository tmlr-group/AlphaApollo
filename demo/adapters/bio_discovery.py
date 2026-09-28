"""Project a STATE ranking-evolution manifest for the demo Workbench."""

from __future__ import annotations

import json
from pathlib import Path


def _artifacts(run_dir: Path) -> list[tuple[str, int]]:
    artifacts = run_dir / "artifacts"
    return sorted(
        (path.name, path.stat().st_size) for path in artifacts.glob("*") if path.is_file()
    )


def build_discovery_view(run_dir: Path) -> dict:
    """Read one self-evolving discovery run into the stable UI view model."""

    payload = json.loads((run_dir / "demo_run.json").read_text())
    task = payload["task"]
    runtime = payload["runtime"]
    rounds = payload["rounds"]
    evaluated = [one for one in rounds if one.get("metrics")]
    return {
        "kind": "state_gene_discovery_demo",
        "status": payload.get("status", "completed" if runtime.get("locked") else "running"),
        "failure": payload.get("failure"),
        "run_dir": run_dir,
        "run_id": payload["run_id"],
        "task": task["name"],
        "mode": "self-evolving",
        "vc": "STATE",
        "proposer": f"{runtime['agent']} / {runtime['model']}",
        "system": task["phenotype"],
        "objective": ("recall_at_budget", "recall_at_fdr"),
        "rounds": rounds,
        "tally": {
            "scored": len(evaluated),
            "spent": max(0, len(rounds) - 1),
            "free": 0,
        },
        "task_detail": task,
        "runtime": runtime,
        "provenance": payload["provenance"],
        "response_matrix_view": payload.get(
            "response_matrix_view",
            {"available": False, "reason": "run predates raw matrix projection"},
        ),
        "gene_locus_view": payload.get(
            "gene_locus_view",
            {"available": False, "reason": "run predates gene-locus annotation"},
        ),
        "artifacts": _artifacts(run_dir),
    }


__all__ = ["build_discovery_view"]
