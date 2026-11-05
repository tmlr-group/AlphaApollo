"""Discover and project recorded Apollo-Bio runs for the examples.basic.replay."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

METRICS = {
    "recall_at_budget": "fraction of real hits recovered within the fixed proposal budget",
    "recall_at_fdr": "best recall at or below the fixed false-discovery-rate threshold",
}
VC_BASELINE_MANIFEST = "vc_baseline_run.json"


def find_runs(runs_dir: Path) -> list[Path]:
    """Return every discovery run directory below ``runs_dir``, newest first."""

    found = {path.parent for path in runs_dir.rglob("demo_run.json")}
    return sorted(found, key=lambda run: -run.stat().st_mtime)


def find_baseline_runs(runs_dir: Path) -> list[Path]:
    """Return every VC baseline directory below ``runs_dir``, newest first."""

    manifests = runs_dir.rglob(VC_BASELINE_MANIFEST)
    return [path.parent for path in sorted(manifests, key=lambda path: -path.stat().st_mtime_ns)]


def build_view(run_dir: Path, *, baseline_runs: Iterable[Path] = ()) -> dict:
    """Project one ``demo_run.json`` manifest."""

    manifest = run_dir / "demo_run.json"
    if manifest.is_file():
        kind = json.loads(manifest.read_text(encoding="utf-8")).get("kind")
        if kind == "state_drug_perturbation_gpu_smoke":
            from examples.basic.replay.adapters.bio_drug import build_drug_view

            return build_drug_view(run_dir)
        from examples.basic.replay.adapters.bio_discovery import build_discovery_view

        view = build_discovery_view(run_dir)
        view["baseline_comparison"] = _matching_baseline(view, baseline_runs)
        return view
    raise FileNotFoundError(f"no supported Apollo-Bio manifest under {run_dir}")


def _matching_baseline(view: dict, baseline_runs: Iterable[Path]) -> dict | None:
    for run_dir in baseline_runs:
        payload = _load_baseline(run_dir)
        if not _same_task(view, payload):
            continue
        accepted_head = view["runtime"]["accepted_head"]
        accepted = next(
            (
                round_record
                for round_record in view["rounds"]
                if round_record["strategy_id"] == accepted_head
            ),
            None,
        )
        if accepted is None or not accepted.get("metrics"):
            raise ValueError(f"Apollo-Bio accepted head {accepted_head!r} has no metrics")
        apollo_metrics = _metrics(accepted["metrics"], source="Apollo accepted head")
        baseline_metrics = _metrics(payload["metrics"], source="VC baseline")
        return {
            "run_id": payload["run_id"],
            "method": payload["method"]["name"],
            "method_revision": payload["method"]["revision"],
            "apollo_strategy_id": accepted_head,
            "apollo_metrics": apollo_metrics,
            "baseline_metrics": baseline_metrics,
            "delta": {
                metric: apollo_metrics[metric] - baseline_metrics[metric] for metric in METRICS
            },
        }
    return None


def _load_baseline(run_dir: Path) -> Mapping[str, object]:
    path = run_dir / VC_BASELINE_MANIFEST
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("kind") != "state_gene_discovery_vc_baseline":
        raise ValueError(f"unsupported VC baseline manifest at {path}")
    for field in ("run_id", "task", "method", "provenance", "metrics"):
        if field not in payload:
            raise ValueError(f"VC baseline manifest at {path} is missing {field!r}")
    return payload


def _same_task(view: dict, baseline: Mapping[str, object]) -> bool:
    task = baseline["task"]
    provenance = baseline["provenance"]
    if not isinstance(task, Mapping) or not isinstance(provenance, Mapping):
        raise ValueError("VC baseline task and provenance must be objects")
    expected_task = view["task_detail"]
    expected_provenance = view["provenance"]
    return all(
        (
            task.get("dataset") == expected_task["dataset"],
            task.get("phenotype") == expected_task["phenotype"],
            task.get("split") == expected_task["split"],
            task.get("candidate_count") == expected_task["candidate_count"],
            provenance.get("state_checkpoint_sha256")
            == expected_provenance["state_checkpoint_sha256"],
            provenance.get("perturbhd_revision") == expected_provenance["perturbhd_revision"],
        )
    )


def _metrics(value: object, *, source: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{source} metrics must be an object")
    result: dict[str, float] = {}
    for metric in METRICS:
        raw = value.get(metric)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise ValueError(f"{source} {metric} must be finite")
        result[metric] = float(raw)
    return result


__all__ = ["METRICS", "build_view", "find_baseline_runs", "find_runs"]
