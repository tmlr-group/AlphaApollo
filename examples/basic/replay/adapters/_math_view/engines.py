"""CGAL, MATLAB, and SageMath engine-workflow replay projections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from examples.basic.replay.adapters._math_view.scoring import (
    _benchmark,
    _finite,
    _percent_reduction,
    _score_improvement,
)
from examples.basic.replay.adapters._math_view.tasks import _TASKS


def _build_cgal_view(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Project the CGAL task's single-fixture replay without inventing geometry."""

    spec = _TASKS["cgal-feature-remeshing"]
    baseline = _cgal_metrics(payload.get("baseline"), "baseline", path)
    raw_rounds = payload.get("rounds")
    if not isinstance(raw_rounds, list) or not raw_rounds:
        raise ValueError(f"CGAL Math replay has no rounds: {path}")
    face_budget = payload.get("face_budget")
    if not isinstance(face_budget, int) or isinstance(face_budget, bool) or face_budget < 1:
        raise ValueError(f"CGAL Math replay has an invalid face budget: {path}")

    solutions, steps = _project_cgal_rounds(raw_rounds, baseline, path)
    case: dict[str, Any] = {
        "id": payload.get("fixture", {}).get("fixture_id", "recorded-cgal-fixture"),
        "task_type": "cgal",
        "scale": face_budget,
        "label": f"{face_budget:,} faces",
        "dimension": 3,
        "face_budget": face_budget,
        "engine_version": payload.get("engine_version", "CGAL"),
        "solutions": solutions,
    }
    case["benchmark"] = _benchmark(case, case["solutions"], spec)
    run = payload.get("run") or {}
    return {
        "source_path": path,
        "schema_version": payload.get("schema_version"),
        "source": "recorded CGAL 6.1.1 workflow replay",
        "task_id": "cgal-feature-remeshing",
        "task_slug": spec["slug"],
        "task_type": spec["type"],
        "display": dict(spec),
        "objective": (
            "minimize approximate symmetric surface error, then poor triangles, under fixed "
            "mesh invariants"
        ),
        "algorithm": steps[-1]["algorithm"],
        "model": run.get("model", "unknown"),
        "run_id": run.get("run_id", "unknown"),
        "agent_invocations": run.get("agent_invocations", len(steps)),
        "tool_calls": run.get("tool_calls"),
        "input_tokens": run.get("input_tokens"),
        "output_tokens": run.get("output_tokens"),
        "evaluation_case_count": 1,
        "training_case_count": None,
        "representative_case": {
            "id": case["id"],
            "scale": face_budget,
            "label": case["label"],
            "dimension": 3,
        },
        "replay_cases": [case],
        "steps": steps,
    }


def _project_cgal_rounds(
    raw_rounds: list[Any], baseline: dict[str, Any], path: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    solutions: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "status": "unanswered",
            "candidate": baseline,
            "best": baseline,
            "candidate_score": baseline["bad_triangles"],
            "best_score": baseline["bad_triangles"],
            "candidate_improvement": 0.0,
            "best_improvement": 0.0,
        }
    ]
    steps: list[dict[str, Any]] = []
    previous_iteration = 0
    for raw in raw_rounds:
        if not isinstance(raw, dict):
            raise ValueError(f"CGAL Math replay contains a malformed round: {path}")
        iteration = raw.get("iteration")
        if iteration != previous_iteration + 1:
            raise ValueError(f"CGAL Math replay rounds must be contiguous: {path}")
        previous_iteration = iteration
        raw_candidate = raw.get("candidate_metrics")
        candidate = (
            None
            if raw_candidate is None
            else _cgal_metrics(raw_candidate, f"round {iteration}", path)
        )
        retained = _cgal_metrics(raw.get("retained_metrics"), f"round {iteration} retained", path)
        if candidate is not None:
            candidate = {**candidate, "strategy": raw.get("strategy") or {}}
        status = "invalid" if raw.get("status") == "rejected-invalid-mesh" else raw.get("status")
        candidate_score = None if candidate is None else candidate["bad_triangles"]
        best_score = retained["bad_triangles"]
        candidate_improvement = (
            None
            if candidate_score is None
            else _percent_reduction(baseline["bad_triangles"], candidate_score)
        )
        best_improvement = _percent_reduction(baseline["bad_triangles"], best_score)
        solutions.append(
            {
                "iteration": iteration,
                "status": status,
                "candidate": candidate,
                "best": retained,
                "candidate_score": candidate_score,
                "best_score": best_score,
                "candidate_improvement": candidate_improvement,
                "best_improvement": best_improvement,
            }
        )
        strategy = raw.get("strategy") or {}
        steps.append(
            {
                "iteration": iteration,
                "summary": raw.get("agent_summary", "No proposal summary recorded."),
                "algorithm": strategy.get("algorithm", "Unlabelled remeshing attempt"),
                "valid": status != "invalid",
                "status": status,
                "code_changed": raw.get("code_changed"),
                "agent_seconds": raw.get("agent_seconds"),
                "evaluation_seconds": raw.get("evaluation_seconds"),
                "candidate_score": candidate_score,
                "best_score": best_score,
                "candidate_improvement": candidate_improvement,
                "best_improvement": best_improvement,
            }
        )
    return solutions, steps


def _engine_workflow_view(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    """Project MATLAB/Sage trusted Verifier evidence into the Workbench contract."""

    task_id = payload.get("task_id")
    spec = _TASKS.get(task_id)
    if spec is None or spec["type"] not in {"topology", "spectral"}:
        raise ValueError(f"unsupported Math engine workflow {task_id!r}: {path}")
    problem = payload.get("problem")
    baseline = payload.get("baseline")
    rounds = payload.get("rounds")
    if not isinstance(problem, dict) or not isinstance(baseline, dict):
        raise ValueError(f"Math engine replay has no complete baseline: {path}")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError(f"Math engine replay has no rounds: {path}")

    score_key = _engine_score_key(spec["type"])
    baseline_score = _state_score(baseline, score_key, path)
    solutions = [
        _engine_solution(
            iteration=0,
            status="unanswered",
            candidate=baseline,
            best=baseline,
            candidate_score=baseline_score,
            best_score=baseline_score,
            baseline_score=baseline_score,
            direction=spec["score_direction"],
        )
    ]
    steps: list[dict[str, Any]] = []
    for index, record in enumerate(rounds, 1):
        if not isinstance(record, dict):
            raise ValueError(f"Math engine replay contains a malformed round: {path}")
        candidate = record.get("candidate_snapshot")
        retained = record.get("retained_snapshot")
        if not isinstance(retained, dict):
            raise ValueError(f"Math engine round has no retained snapshot: {path}")
        if not isinstance(candidate, dict):
            candidate = retained
        best_score = _metric_score(record.get("retained_metrics"), score_key, path)
        candidate_score = _optional_metric_score(
            record.get("candidate_metrics"), score_key, fallback=best_score, path=path
        )
        iteration = int(record.get("iteration", index))
        solution = _engine_solution(
            iteration=iteration,
            status=str(record.get("status", "not-recorded")),
            candidate=candidate,
            best=retained,
            candidate_score=candidate_score,
            best_score=best_score,
            baseline_score=baseline_score,
            direction=spec["score_direction"],
        )
        solutions.append(solution)
        strategy = record.get("strategy") if isinstance(record.get("strategy"), dict) else {}
        steps.append(
            {
                "iteration": iteration,
                "summary": record.get("agent_summary", "No proposal summary recorded."),
                "algorithm": strategy.get(
                    "algorithm", strategy.get("strategy", "Unlabelled proposal")
                ),
                "valid": record.get("error") is None,
                "status": solution["status"],
                "code_changed": record.get("code_changed"),
                "agent_seconds": record.get("agent_seconds"),
                "evaluation_seconds": record.get("evaluation_seconds"),
                "candidate_score": candidate_score,
                "best_score": best_score,
                "candidate_improvement": solution["candidate_improvement"],
                "best_improvement": solution["best_improvement"],
            }
        )
    return _engine_view(
        payload=payload,
        path=path,
        spec=spec,
        problem=problem,
        solutions=solutions,
        steps=steps,
        baseline_score=baseline_score,
        controller="model-driven" if payload.get("run") else "verifier replay",
    )


def _engine_view(
    *,
    payload: dict[str, Any],
    path: Path,
    spec: dict[str, Any],
    problem: dict[str, Any],
    solutions: list[dict[str, Any]],
    steps: list[dict[str, Any]],
    baseline_score: float,
    controller: str,
) -> dict[str, Any]:
    case = _engine_case(problem, spec, solutions, baseline_score)
    run = payload.get("run") if isinstance(payload.get("run"), dict) else {}
    display = dict(spec)
    model_driven = controller == "model-driven"
    display["trajectory_label"] = (
        "LLM OUTPUT TRAJECTORY" if model_driven else "DETERMINISTIC CONTROL TRAJECTORY"
    )
    display["identity_copy"] = (
        "AlphaApollo revises one general solution, then the Verifier measures every round."
        if model_driven
        else "A transparent smoke policy drives the real engine; this replay is not an LLM run."
    )
    return {
        "source_path": path,
        "schema_version": payload.get("schema_version"),
        "source": payload.get("source", "unknown"),
        "task_id": payload["task_id"],
        "task_slug": spec["slug"],
        "task_type": spec["type"],
        "display": display,
        "objective": spec["evaluation"],
        "algorithm": steps[-1]["algorithm"] if steps else controller,
        "model": run.get("model", controller),
        "run_id": run.get("run_id", path.stem),
        "agent_invocations": run.get("agent_invocations", len(steps)),
        "tool_calls": payload.get("tool_calls"),
        "input_tokens": run.get("input_tokens"),
        "output_tokens": run.get("output_tokens"),
        "evaluation_case_count": 1,
        "training_case_count": 0,
        "representative_case": {
            "id": case["id"],
            "scale": case["scale"],
            "label": case["label"],
            "dimension": None,
        },
        "replay_cases": [case],
        "steps": steps,
    }


def _cgal_metrics(value: object, label: str, path: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"CGAL Math replay has no {label} metrics: {path}")
    required = (
        "approx_symmetric_error",
        "bad_triangles",
        "faces",
        "minimum_angle_deg",
        "self_intersects",
        "features",
        "curvature",
    )
    if any(key not in value for key in required):
        raise ValueError(f"CGAL Math replay has incomplete {label} metrics: {path}")
    return dict(value)


def _engine_case(
    problem: dict[str, Any],
    spec: dict[str, Any],
    solutions: list[dict[str, Any]],
    baseline_score: float,
) -> dict[str, Any]:
    task_type = spec["type"]
    if task_type == "topology":
        nelx = int(problem["nelx"])
        nely = int(problem["nely"])
        fields = {"nelx": nelx, "nely": nely, "element_count": nelx * nely}
        scale = nelx * nely
        label = f"{nelx} × {nely} · {scale:,} elements"
    else:
        scale = int(problem["node_count"])
        fields = {
            "node_count": scale,
            "edge_budget": int(problem["edge_budget"]),
            "max_degree": int(problem["max_degree"]),
        }
        label = f"{scale} nodes · {int(problem['edge_budget'])} edges"
    final_score = float(solutions[-1]["best_score"])
    improvement = _score_improvement(final_score, baseline_score, spec["score_direction"])
    improved = improvement > 0
    direction = "lower" if spec["score_direction"] == "lower" else "higher"
    benchmark = {
        "baseline_name": spec["baseline"]["name"],
        "baseline_iteration": 0,
        "baseline_origin": "Start",
        "baseline_score": baseline_score,
        "best_score": final_score,
        "improvement_percent": improvement,
        "status": "BEAT BASELINE" if improved else "DID NOT BEAT BASELINE",
        "state": "improved" if improved else "incomplete",
        "detail": f"The retained score is {improvement:.2f}% better; {direction} is better.",
    }
    return {
        "id": spec["slug"],
        "task_type": task_type,
        "scale": scale,
        "label": label,
        "dimension": None,
        "solutions": solutions,
        "benchmark": benchmark,
        **fields,
    }


def _engine_solution(
    *,
    iteration: int,
    status: str,
    candidate: dict[str, Any],
    best: dict[str, Any],
    candidate_score: float,
    best_score: float,
    baseline_score: float,
    direction: str,
) -> dict[str, Any]:
    return {
        "iteration": iteration,
        "status": status,
        "candidate": candidate,
        "best": best,
        "aggregate": None,
        "aggregate_best": None,
        "candidate_score": candidate_score,
        "best_score": best_score,
        "candidate_improvement": _score_improvement(candidate_score, baseline_score, direction),
        "best_improvement": _score_improvement(best_score, baseline_score, direction),
    }


def _engine_score_key(task_type: str) -> str:
    return "compliance" if task_type == "topology" else "algebraic_connectivity"


def _state_score(state: dict[str, Any], key: str, path: Path) -> float:
    return _metric_score(state.get("metrics"), key, path)


def _metric_score(metrics: Any, key: str, path: Path) -> float:
    if not isinstance(metrics, dict) or not _finite(metrics.get(key)):
        raise ValueError(f"Math engine replay has no finite {key}: {path}")
    return float(metrics[key])


def _optional_metric_score(
    metrics: Any,
    key: str,
    *,
    fallback: float,
    path: Path,
) -> float:
    """Use the retained score when a rejected round has no candidate metrics."""

    if metrics is None:
        return fallback
    return _metric_score(metrics, key, path)
