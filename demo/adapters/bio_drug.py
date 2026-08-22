"""Validate and project recorded drug-perturbation GPU acceptance runs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

from alphaapollo.common.execution.tools.bio.chemistry import validate_structure_svg

KIND = "state_drug_perturbation_gpu_smoke"


def build_drug_view(run_dir: Path) -> dict:
    """Return a strict UI view for one immutable drug GPU manifest."""

    path = run_dir / "demo_run.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema_version = payload.get("schema_version")
    if schema_version not in {2, 3} or payload.get("kind") != KIND:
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
    if schema_version == 3:
        _validate_evolution(payload.get("evolution"), baseline)
    return payload


def _validate_evolution(value: object, baseline: Mapping[str, object]) -> None:
    evolution = _mapping(value, "evolution")
    required = {
        "agent",
        "model",
        "reasoning_effort",
        "rounds_requested",
        "rounds_completed",
        "hidden_labels_visible_to_agent",
        "evaluator",
        "accepted_head",
        "recall_at_5pct",
        "baseline_recall_at_5pct",
        "delta",
        "rounds",
        "completed_at",
    }
    if not required.issubset(evolution):
        raise ValueError("drug evolution manifest is incomplete")
    if (
        evolution["model"] != "gpt-5.6-sol"
        or evolution["reasoning_effort"] != "high"
        or evolution["rounds_requested"] != 15
        or evolution["rounds_completed"] != 15
        or evolution["hidden_labels_visible_to_agent"] is not False
    ):
        raise ValueError("drug evolution runtime contract is not the recorded 15-round run")
    evaluator = evolution["evaluator"]
    if not isinstance(evaluator, str) or "@sha256:" not in evaluator:
        raise ValueError("drug evolution evaluator is not digest-pinned")
    rounds = evolution["rounds"]
    if not isinstance(rounds, list) or len(rounds) != 16:
        raise ValueError("drug evolution must contain its seed and 15 rounds")
    scores = []
    accepted_head = evolution["accepted_head"]
    if not isinstance(accepted_head, str) or not accepted_head:
        raise ValueError("drug evolution accepted head must be non-empty")
    for index, row_value in enumerate(rounds):
        row = _mapping(row_value, f"evolution.rounds[{index}]")
        if row.get("round") != index or row.get("status") not in {"accepted", "rejected"}:
            raise ValueError("drug evolution round identity or status is invalid")
        strategy_id = row.get("strategy_id")
        ranking = row.get("ranking_top37")
        if not isinstance(strategy_id, str) or not strategy_id:
            raise ValueError("drug evolution strategy identity is invalid")
        if (
            not isinstance(ranking, list)
            or len(ranking) != baseline["budget_count"]
            or len(set(ranking)) != len(ranking)
            or any(
                not isinstance(candidate_id, str) or not candidate_id for candidate_id in ranking
            )
        ):
            raise ValueError("drug evolution ranking prefix does not match the fixed budget")
        scores.append(_finite(row.get("recall_at_5pct"), f"evolution.rounds[{index}].score"))
    baseline_score = _finite(baseline["recall_at_5pct"], "baseline.recall_at_5pct")
    recorded_baseline = _finite(
        evolution["baseline_recall_at_5pct"], "evolution.baseline_recall_at_5pct"
    )
    score = _finite(evolution["recall_at_5pct"], "evolution.recall_at_5pct")
    delta = _finite(evolution["delta"], "evolution.delta")
    accepted_scores = [
        score_value
        for score_value, row in zip(scores, rounds, strict=True)
        if row["status"] == "accepted"
    ]
    head_rows = [
        (row, score_value)
        for row, score_value in zip(rounds, scores, strict=True)
        if row["strategy_id"] == accepted_head
    ]
    if (
        not math.isclose(recorded_baseline, baseline_score)
        or rounds[0]["status"] != "accepted"
        or rounds[0]["strategy_id"] != "vc-effect-rms-seed"
        or not math.isclose(scores[0], baseline_score)
        or len(head_rows) != 1
        or head_rows[0][0]["status"] != "accepted"
        or not math.isclose(head_rows[0][1], score)
        or not math.isclose(score, max(accepted_scores))
        or not math.isclose(delta, score - baseline_score)
        or score <= baseline_score
    ):
        raise ValueError("drug evolution does not prove a strict lift over its baseline")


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
    chemistry = _mapping(candidate["chemistry"], f"candidates[{index}].chemistry")
    formula = chemistry.get("molecular_formula")
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError(f"candidates[{index}] chemistry has no molecular formula")
    _validate_rdkit_svg(chemistry.get("structure_svg"), index)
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


def _validate_rdkit_svg(value: object, index: int) -> None:
    try:
        validate_structure_svg(value)
    except ValueError as error:
        raise ValueError(f"candidates[{index}] chemistry has an unsafe RDKit SVG") from error


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return float(value)


__all__ = ["KIND", "build_drug_view"]
