"""Validate and project recorded drug-perturbation GPU acceptance runs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

KIND = "state_drug_perturbation_gpu_smoke"


def build_drug_view(run_dir: Path) -> dict:
    """Return a strict UI view for one immutable drug GPU manifest."""

    path = run_dir / "demo_run.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 2 or payload.get("kind") != KIND:
        raise ValueError(f"unsupported drug GPU manifest at {path}")
    for field in ("run_id", "task", "baseline", "inference", "chemistry", "candidates"):
        if field not in payload:
            raise ValueError(f"drug GPU manifest at {path} is missing {field!r}")

    inference = _mapping(payload["inference"], "inference")
    gpu = _mapping(inference.get("gpu"), "inference.gpu")
    if str(gpu.get("host_index")) != "4" or not str(
        inference.get("cuda_confirmation", "")
    ).endswith("cuda:0"):
        raise ValueError("drug GPU manifest does not prove execution on host GPU 4")
    chemistry = _mapping(payload["chemistry"], "chemistry")
    receipt = _mapping(chemistry.get("sandbox_receipt"), "chemistry.sandbox_receipt")
    if receipt.get("exit_code") != 0:
        raise ValueError("drug chemistry sandbox receipt is not successful")
    baseline = _mapping(payload["baseline"], "baseline")
    if baseline.get("metric") != "recall_at_5pct":
        raise ValueError("drug GPU manifest must declare Recall@5% as its metric")
    for field in ("budget_count", "failure_count", "hits_at_budget"):
        value = baseline.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"baseline.{field} must be a non-negative integer")
    expected_recall = (
        baseline["hits_at_budget"] / baseline["failure_count"] if baseline["failure_count"] else 0.0
    )
    if not math.isclose(
        _finite(baseline.get("recall_at_5pct"), "baseline.recall_at_5pct"),
        expected_recall,
    ):
        raise ValueError("drug baseline counts do not reproduce Recall@5%")

    candidates = payload["candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("drug GPU manifest candidates must be a non-empty list")
    for index, candidate in enumerate(candidates):
        _validate_candidate(candidate, index)
    return payload


def _validate_candidate(value: object, index: int) -> None:
    candidate = _mapping(value, f"candidates[{index}]")
    for field in (
        "candidate_id",
        "compound",
        "dose_um",
        "chemistry",
        "released_state",
        "gpu_forward",
    ):
        if field not in candidate:
            raise ValueError(f"candidates[{index}] is missing {field!r}")
    forward = _mapping(candidate["gpu_forward"], f"candidates[{index}].gpu_forward")
    matrix = _mapping(forward.get("response_matrix"), f"candidates[{index}].response_matrix")
    values = matrix.get("values")
    if not isinstance(values, list) or len(values) != 8:
        raise ValueError(f"candidates[{index}] response matrix must have 8 rows")
    if any(not isinstance(row, list) or len(row) != 12 for row in values):
        raise ValueError(f"candidates[{index}] response matrix must be 8 x 12")
    for field in ("effect_rms", "effect_abs_mean"):
        _finite(forward.get(field), f"candidates[{index}].gpu_forward.{field}")
    for row in values:
        for cell in row:
            _finite(cell, f"candidates[{index}].response_matrix.values")


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return float(value)


__all__ = ["KIND", "build_drug_view"]
