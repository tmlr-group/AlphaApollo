#!/usr/bin/env python3
"""Trusted suite, strategy validation, scoring, and replay export for CGAL remeshing."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
SUITE_VERSION = "stanford-armadillo-cgal-6.1.1-v1"
FOCUS_KINDS = ("quality", "head", "front", "silhouette", "max_error")
PLACEMENT_POLICIES = ("lindstrom_turk", "bounded_normal_change")


class RemeshingDataError(ValueError):
    """A suite or agent strategy violates the CGAL Workflow contract."""


@dataclass(frozen=True, slots=True)
class RemeshingSuite:
    task_id: str
    statement: str
    suite_version: str
    fixture_id: str
    url: str
    sha256: str
    compressed_filename: str
    mesh_filename: str
    source: str
    usage: str
    face_budget: int

    @property
    def fixture_manifest(self) -> dict[str, str]:
        return {
            "fixture_id": self.fixture_id,
            "url": self.url,
            "sha256": self.sha256,
            "compressed_filename": self.compressed_filename,
            "mesh_filename": self.mesh_filename,
            "source": self.source,
            "usage": self.usage,
        }


@dataclass(frozen=True, slots=True)
class RemeshingStrategy:
    algorithm: str
    focus: str
    batch_faces: int
    target_edge_scale: float
    placement_policy: str


@dataclass(frozen=True, slots=True)
class RemeshingRound:
    iteration: int
    agent_summary: str
    strategy_sha256: str
    code_changed: bool
    strategy: RemeshingStrategy | None
    status: str
    candidate_metrics: dict[str, Any] | None
    tool_receipt: dict[str, Any] | None
    retained_metrics: dict[str, Any]
    snapshot_sha256: str | None
    agent_seconds: float
    evaluation_seconds: float
    error: str | None = None


def load_suite(path: Path) -> RemeshingSuite:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RemeshingDataError(f"could not load CGAL suite: {exc}") from exc
    fields = {
        "task_id",
        "statement",
        "suite_version",
        "fixture_id",
        "url",
        "sha256",
        "compressed_filename",
        "mesh_filename",
        "source",
        "usage",
        "face_budget",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise RemeshingDataError(f"CGAL suite fields must be exactly {sorted(fields)}")
    string_fields = fields - {"face_budget"}
    for field in string_fields:
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise RemeshingDataError(f"CGAL suite {field} must be a non-empty string")
    if payload["suite_version"] != SUITE_VERSION:
        raise RemeshingDataError(f"unsupported CGAL suite {payload['suite_version']!r}")
    budget = payload["face_budget"]
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 100:
        raise RemeshingDataError("CGAL face_budget must be an integer of at least 100")
    return RemeshingSuite(**payload)


def parse_strategy(payload: object) -> RemeshingStrategy:
    fields = {
        "algorithm",
        "focus",
        "batch_faces",
        "target_edge_scale",
        "placement_policy",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise RemeshingDataError(f"strategy fields must be exactly {sorted(fields)}")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise RemeshingDataError("strategy algorithm must be a non-empty string")
    focus = payload["focus"]
    if focus not in FOCUS_KINDS:
        raise RemeshingDataError(f"strategy focus must be one of {FOCUS_KINDS}")
    batch_faces = payload["batch_faces"]
    if isinstance(batch_faces, bool) or not isinstance(batch_faces, int):
        raise RemeshingDataError("strategy batch_faces must be an integer")
    if not 100 <= batch_faces <= 4000:
        raise RemeshingDataError("strategy batch_faces must be between 100 and 4000")
    scale = payload["target_edge_scale"]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise RemeshingDataError("strategy target_edge_scale must be numeric")
    scale = float(scale)
    if not math.isfinite(scale) or not 0.45 <= scale <= 0.95:
        raise RemeshingDataError("strategy target_edge_scale must be between 0.45 and 0.95")
    policy = payload["placement_policy"]
    if policy not in PLACEMENT_POLICIES:
        raise RemeshingDataError(f"strategy placement_policy must be one of {PLACEMENT_POLICIES}")
    return RemeshingStrategy(algorithm.strip(), focus, batch_faces, scale, policy)


def metric_rank(metrics: dict[str, Any]) -> tuple[float, float, float]:
    """Rank legal candidates by sampled error, bad triangles, then minimum angle."""

    error = _number(metrics, "approx_symmetric_error")
    bad = _number(metrics, "bad_triangles")
    angle = _number(metrics, "minimum_angle_deg")
    return error, bad, -angle


def invariant_errors(
    metrics: dict[str, Any], baseline: dict[str, Any], *, face_budget: int
) -> list[str]:
    errors: list[str] = []
    for name in ("connected_components", "boundary_cycles", "euler_characteristic"):
        if metrics.get(name) != baseline.get(name):
            errors.append(f"{name} changed from the initialized baseline")
    if metrics.get("faces") != face_budget:
        errors.append(f"face count is {metrics.get('faces')!r}, expected {face_budget}")
    if metrics.get("degenerate_triangles") != 0:
        errors.append("candidate contains degenerate triangles")
    if metrics.get("self_intersects") is not False:
        errors.append("candidate is self-intersecting or missing the self-intersection audit")
    features = _metric_group(metrics, "features")
    baseline_features = _metric_group(baseline, "features")
    if features.get("reference_sharp_edges") != baseline_features.get("reference_sharp_edges"):
        errors.append("reference sharp-feature identity changed from the initialized baseline")
    if _number(features, "candidate_sharp_edges") <= 0:
        errors.append("candidate contains no detected sharp feature edges")
    drift = _number(features, "approx_symmetric_drift")
    baseline_drift = _number(baseline_features, "approx_symmetric_drift")
    drift_limit = baseline_drift + max(1e-9, baseline_drift * 0.05)
    if drift > drift_limit:
        errors.append(
            f"approximate sharp-feature drift is {drift}, exceeding baseline limit {drift_limit}"
        )
    curvature = _metric_group(metrics, "curvature")
    for name in ("mean_abs", "p95_abs", "max_abs"):
        _number(curvature, name)
    if curvature.get("non_finite_vertices") != 0:
        errors.append("candidate curvature audit contains non-finite vertices")
    return errors


def replay_payload(
    suite: RemeshingSuite,
    *,
    rounds: tuple[RemeshingRound, ...],
    baseline: dict[str, Any],
    retained: dict[str, Any],
    engine_version: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": suite.task_id,
        "fixture": suite.fixture_manifest,
        "face_budget": suite.face_budget,
        "engine_version": engine_version,
        "baseline": baseline,
        "retained_best": retained,
        "rounds": [
            {
                "iteration": round_.iteration,
                "agent_summary": round_.agent_summary,
                "strategy_sha256": round_.strategy_sha256,
                "code_changed": round_.code_changed,
                "strategy": (
                    None
                    if round_.strategy is None
                    else {
                        "algorithm": round_.strategy.algorithm,
                        "focus": round_.strategy.focus,
                        "batch_faces": round_.strategy.batch_faces,
                        "target_edge_scale": round_.strategy.target_edge_scale,
                        "placement_policy": round_.strategy.placement_policy,
                    }
                ),
                "status": round_.status,
                "candidate_metrics": round_.candidate_metrics,
                "tool_receipt": round_.tool_receipt,
                "retained_metrics": round_.retained_metrics,
                "snapshot_sha256": round_.snapshot_sha256,
                "agent_seconds": round_.agent_seconds,
                "evaluation_seconds": round_.evaluation_seconds,
                "error": round_.error,
            }
            for round_ in rounds
        ],
        "run": provenance,
    }


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    public_payload = deepcopy(payload)
    for round_ in public_payload.get("rounds", []):
        for field in ("agent_summary", "error"):
            value = round_.get(field)
            if isinstance(value, str):
                round_[field] = _redact_workspace_paths(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(public_payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(f"window.ALPHAAPOLLO_MATH_RUN={encoded};\n", encoding="utf-8")


def _redact_workspace_paths(value: str) -> str:
    """Keep published replay text useful without exposing an operator workspace."""

    return re.sub(
        r"/(?:[^/)\s'\"`]+/)+((?:candidate|incumbent)\.ply(?:\.cgal\.json)?|"
        r"(?:strategy|problem|experiment_history|last_evaluation)\.json)",
        r"\1",
        value,
    )


def _number(metrics: dict[str, Any], name: str) -> float:
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RemeshingDataError(f"CGAL metrics field {name!r} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise RemeshingDataError(f"CGAL metrics field {name!r} must be finite")
    return value


def _metric_group(metrics: dict[str, Any], name: str) -> dict[str, Any]:
    value = metrics.get(name)
    if not isinstance(value, dict):
        raise RemeshingDataError(f"CGAL metrics field {name!r} must be an object")
    return value


__all__ = [
    "FOCUS_KINDS",
    "PLACEMENT_POLICIES",
    "RemeshingDataError",
    "RemeshingRound",
    "RemeshingStrategy",
    "RemeshingSuite",
    "invariant_errors",
    "load_suite",
    "metric_rank",
    "parse_strategy",
    "replay_payload",
    "write_demo_javascript",
]
