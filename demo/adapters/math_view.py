"""Project recorded AlphaApollo-Math replays into one Workbench contract.

Each Math producer owns a different solution schema.  This adapter preserves the
real geometry or schedule needed by its renderer while giving the shared page one
task identity, one score curve, and one proposal-card shape.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

_ASSIGNMENT = re.compile(r"^window\.[A-Z0-9_]+=(.*);\s*$", re.DOTALL)

_TASKS: dict[str, dict[str, Any]] = {
    "euclidean-steiner-scale-suite": {
        "slug": "steiner-scale",
        "type": "steiner",
        "title": "Connect every point with less wire",
        "heading": "Euclidean Steiner tree construction",
        "intro": "Add useful junctions while keeping every fixed point connected.",
        "description": (
            "Given terminal coordinates, submit an explicit connected tree with optional "
            "Steiner junctions that minimizes total Euclidean edge length."
        ),
        "workflow": (
            "The solver revises one network optimizer, the verifier checks the submitted "
            "tree, and held-out normalized length guides the next round."
        ),
        "validation": "Connectivity, indexing, and explicit tree structure",
        "evaluation": "Normalized Euclidean tree length",
        "scale_key": "terminal_count",
        "scale_noun": "points",
        "score_label": "normalized tree length",
        "curve_scale": "linear",
        "visual_title": "LIVE SOLUTION GEOMETRY",
        "visual_hint": "Drag to rotate · Scroll to zoom",
        "visual_footer": "TERMINALS + SUBMITTED JUNCTIONS",
    },
    "warehouse-mapf-scale-suite": {
        "slug": "warehouse-mapf",
        "type": "mapf",
        "title": "Move every robot without crashing",
        "heading": "Warehouse multi-agent path finding",
        "intro": "Coordinate dense robot fleets through shared warehouse aisles.",
        "description": (
            "Give every robot a legal path to its goal. First remove collisions and "
            "unfinished routes; then reduce how long the fleet takes to finish."
        ),
        "workflow": (
            "The solver revises one fleet planner, the verifier replays every path and "
            "counts coordination failures, and the next round receives the measured debt."
        ),
        "validation": "Legal moves, completed routes, vertex collisions, and edge swaps",
        "evaluation": "Coordination issues, then collision-free makespan",
        "scale_key": "agent_count",
        "scale_noun": "robots",
        "score_label": "coordination issues",
        "curve_scale": "log10",
        "visual_title": "LIVE WAREHOUSE REPLAY",
        "visual_hint": "Robots advance automatically · Scroll to zoom",
        "visual_footer": "STARTS + GOALS + MOVING ROBOTS",
    },
    "non-obtuse-delaunay-mesh": {
        "slug": "non-obtuse-mesh",
        "type": "mesh",
        "title": "Repair the mesh with fewer points",
        "heading": "Non-obtuse Delaunay mesh repair",
        "intro": "Remove every wide triangle, then use as few repair points as possible.",
        "description": (
            "Add freely placed points and retriangulate until no angle exceeds 90 degrees. "
            "A complete repair wins before the number of added points is compared."
        ),
        "workflow": (
            "The solver revises one geometric repair strategy, the verifier rebuilds the "
            "Delaunay mesh, and exact angle measurements guide the next round."
        ),
        "validation": "Finite in-domain points and a valid Delaunay triangulation",
        "evaluation": "Wide triangles first, then added repair points",
        "scale_key": "point_count",
        "scale_noun": "fixed points",
        "score_label": "wide triangles / 100 points",
        "curve_scale": "linear",
        "visual_title": "LIVE TRIANGLE MESH",
        "visual_hint": "Wide triangles are highlighted · Scroll to zoom",
        "visual_footer": "FIXED + FREELY PLACED REPAIR POINTS",
    },
    "flexible-job-shop-scheduling": {
        "slug": "jobshop",
        "type": "jobshop",
        "title": "Finish every job sooner",
        "heading": "Flexible job-shop scheduling",
        "intro": "Assign every operation to an eligible machine without overlap.",
        "description": (
            "Choose a machine and start time for every operation while respecting release "
            "times and job order. The schedule with the earliest finish wins."
        ),
        "workflow": (
            "The solver revises one scheduler, the verifier checks machine and precedence "
            "constraints, and measured makespan guides the next round."
        ),
        "validation": "Eligibility, precedence, release times, and machine non-overlap",
        "evaluation": "Schedule makespan",
        "scale_key": "operation_count",
        "scale_noun": "operations",
        "score_label": "makespan",
        "curve_scale": "linear",
        "visual_title": "LIVE FACTORY SCHEDULE",
        "visual_hint": "Each row is a machine · Scroll to zoom time",
        "visual_footer": "OPERATIONS PLACED ON MACHINE ROWS",
    },
}


def build_math_view(path: Path) -> dict[str, Any]:
    """Read one real Math replay assignment into the shared view model."""

    payload = _read_assignment(path)
    run = payload.get("run", {})
    iterations = run.get("iterations")
    cases = payload.get("cases")
    if not isinstance(iterations, list) or not iterations:
        raise ValueError(f"Math replay has no iteration metadata: {path}")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Math replay has no evaluated cases: {path}")

    suite = payload.get("suite", {})
    task_id = suite.get("task_id")
    spec = _TASKS.get(task_id)
    if spec is None:
        raise ValueError(f"unsupported AlphaApollo-Math task {task_id!r}: {path}")

    replay_cases = [_replay_case(case, spec) for case in cases]
    representative = max(
        replay_cases,
        key=lambda case: (int(case["scale"]), int(case.get("dimension") or 0)),
    )
    solutions = {solution["iteration"]: solution for solution in representative["solutions"]}
    steps = []
    for iteration in iterations:
        number = int(iteration["iteration"])
        solution = solutions.get(number, {})
        steps.append(
            {
                "iteration": number,
                "summary": iteration.get("agent_summary", "No proposal summary recorded."),
                "algorithm": iteration.get("algorithm", "Unlabelled proposal"),
                "valid": iteration.get("valid"),
                "status": solution.get("status", "not-recorded"),
                "code_changed": iteration.get("code_changed"),
                "agent_seconds": iteration.get("agent_seconds"),
                "evaluation_seconds": iteration.get("evaluation_seconds"),
                "candidate_score": solution.get("candidate_score"),
                "best_score": solution.get("best_score"),
                "candidate_improvement": solution.get("candidate_improvement"),
                "best_improvement": solution.get("best_improvement"),
            }
        )

    return {
        "source_path": path,
        "schema_version": payload.get("schema_version"),
        "source": payload.get("source", "unknown"),
        "task_id": task_id,
        "task_slug": spec["slug"],
        "task_type": spec["type"],
        "display": dict(spec),
        "objective": suite.get("objective", run.get("objective", "objective")),
        "algorithm": run.get("algorithm", steps[-1]["algorithm"]),
        "model": run.get("model", "unknown"),
        "run_id": run.get("run_id", "unknown"),
        "agent_invocations": run.get("agent_invocations", len(steps)),
        "tool_calls": run.get("tool_calls"),
        "input_tokens": run.get("input_tokens"),
        "output_tokens": run.get("output_tokens"),
        "evaluation_case_count": suite.get(
            "evaluation_case_count", run.get("evaluation_case_count")
        ),
        "training_case_count": suite.get("training_case_count", run.get("training_case_count")),
        "representative_case": {
            "id": representative["id"],
            "scale": representative["scale"],
            "label": representative["label"],
            "dimension": representative.get("dimension"),
        },
        "replay_cases": replay_cases,
        "steps": steps,
    }


def _read_assignment(path: Path) -> dict[str, Any]:
    match = _ASSIGNMENT.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"unsupported AlphaApollo-Math replay assignment: {path}")
    payload = json.loads(match.group(1))
    if not isinstance(payload, dict):
        raise ValueError(f"AlphaApollo-Math replay must contain an object: {path}")
    return payload


def _replay_case(case: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    task_type = spec["type"]
    scale = int(case.get(spec["scale_key"], 0))
    projection: dict[str, Any] = {
        "id": case.get("id"),
        "task_type": task_type,
        "scale": scale,
        "label": _case_label(case, spec, scale),
        "dimension": case.get("dimension"),
        "solutions": [
            _solution(solution, case, task_type) for solution in case.get("solutions", [])
        ],
    }
    fields = {
        "steiner": ("terminal_count", "terminals", "max_steiner_points"),
        "mapf": ("agent_count", "width", "height", "max_steps", "obstacles", "agents"),
        "mesh": ("point_count", "fixed_points", "domain_polygon"),
        "jobshop": ("operation_count", "machine_count", "job_count"),
    }[task_type]
    projection.update({field: case.get(field) for field in fields})
    return projection


def _case_label(case: dict[str, Any], spec: dict[str, Any], scale: int) -> str:
    if spec["type"] == "steiner":
        return f"{case.get('dimension', 2)}D · {scale:,} {spec['scale_noun']}"
    return f"{scale:,} {spec['scale_noun']}"


def _solution(solution: dict[str, Any], case: dict[str, Any], task_type: str) -> dict[str, Any]:
    candidate = solution.get("candidate")
    best = solution.get("best")
    candidate_score, best_score = _SCORES[task_type](solution, case)
    candidate_improvement, best_improvement = _improvements(candidate, best)
    return {
        "iteration": int(solution.get("iteration", 0)),
        "status": solution.get("status", "not-recorded"),
        "candidate": candidate,
        "best": best,
        "aggregate": solution.get("aggregate"),
        "aggregate_best": solution.get("aggregate_best"),
        "candidate_score": candidate_score,
        "best_score": best_score,
        "candidate_improvement": candidate_improvement,
        "best_improvement": best_improvement,
    }


def _improvements(candidate: Any, best: Any) -> tuple[float | None, float | None]:
    def value(item: Any) -> float | None:
        if not isinstance(item, dict):
            return None
        raw = item.get("improvement_percent")
        return float(raw) if _finite(raw) else None

    return value(candidate), value(best)


def _steiner_scores(
    solution: dict[str, Any], _case: dict[str, Any]
) -> tuple[float | None, float | None]:
    aggregate = solution.get("aggregate") or {}
    return _number(aggregate.get("candidate_normalized_length")), _number(
        aggregate.get("best_normalized_length")
    )


def _mapf_scores(
    solution: dict[str, Any], _case: dict[str, Any]
) -> tuple[float | None, float | None]:
    return _coordination_debt(solution.get("aggregate")), _coordination_debt(
        solution.get("aggregate_best")
    )


def _coordination_debt(metrics: Any) -> float | None:
    if not isinstance(metrics, dict):
        return None
    values = [metrics.get(key) for key in ("invalid_moves", "unfinished_agents", "collisions")]
    if not all(_finite(value) for value in values):
        return None
    return float(sum(values))


def _mesh_scores(
    solution: dict[str, Any], case: dict[str, Any]
) -> tuple[float | None, float | None]:
    scale = case.get("point_count")
    if not _finite(scale) or float(scale) <= 0:
        return None, None

    def rate(item: Any) -> float | None:
        if not isinstance(item, dict) or not _finite(item.get("obtuse_count")):
            return None
        return 100.0 * float(item["obtuse_count"]) / float(scale)

    return rate(solution.get("candidate")), rate(solution.get("best"))


def _jobshop_scores(
    solution: dict[str, Any], _case: dict[str, Any]
) -> tuple[float | None, float | None]:
    def makespan(item: Any) -> float | None:
        return _number(item.get("makespan")) if isinstance(item, dict) else None

    return makespan(solution.get("candidate")), makespan(solution.get("best"))


def _number(value: Any) -> float | None:
    return float(value) if _finite(value) else None


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_ScoreProjector = Callable[[dict[str, Any], dict[str, Any]], tuple[float | None, float | None]]
_SCORES: dict[str, _ScoreProjector] = {
    "steiner": _steiner_scores,
    "mapf": _mapf_scores,
    "mesh": _mesh_scores,
    "jobshop": _jobshop_scores,
}

__all__ = ["build_math_view"]
