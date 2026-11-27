"""Entry point and suite-based replay projection for AlphaApollo-Math views."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from examples.basic.replay.adapters._math_view.engines import (
    _build_cgal_view,
    _engine_workflow_view,
)
from examples.basic.replay.adapters._math_view.scoring import (
    _SCORES,
    _benchmark,
    _improvements,
    _normalized_knot_solution,
)
from examples.basic.replay.adapters._math_view.tasks import _TASKS

_ASSIGNMENT = re.compile(r"^window\.[A-Z0-9_]+=(.*);\s*$", re.DOTALL)


def build_math_view(path: Path) -> dict[str, Any]:
    """Read one real Math replay assignment into the shared view model."""

    payload = _read_assignment(path)
    if payload.get("task_id") == "cgal-feature-remeshing":
        return _build_cgal_view(path, payload)
    if payload.get("source") == "alphaapollo_math_workflow":
        return _engine_workflow_view(payload, path)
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
    public_demo_case_count = len(replay_cases) if spec["type"] == "knot" else None
    representative = max(
        replay_cases,
        key=lambda case: (int(case["scale"]), int(case.get("dimension") or 0)),
    )
    steps = _project_suite_steps(iterations, representative, spec)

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
        "round_budget": run.get("round_budget", len(steps)),
        "optimization_rounds": run.get("optimization_rounds", len(steps)),
        "valid_replays": run.get("valid_replays"),
        "invalid_rounds": run.get("invalid_rounds"),
        "retained_improvements": run.get("retained_improvements"),
        "tool_calls": run.get("tool_calls"),
        "tool_call_attempts": run.get("tool_call_attempts", run.get("tool_calls")),
        "executed_tool_calls": run.get("executed_tool_calls"),
        "successful_tool_calls": run.get("successful_tool_calls"),
        "failed_tool_calls": run.get("failed_tool_calls"),
        "refused_tool_calls": run.get("refused_tool_calls"),
        "unmatched_tool_calls": run.get("unmatched_tool_calls"),
        "submitted_certificate_steps": run.get("submitted_certificate_steps"),
        "matched_certificate_steps": run.get("matched_certificate_steps"),
        "input_tokens": run.get("input_tokens"),
        "output_tokens": run.get("output_tokens"),
        "public_demo_case_count": (
            suite.get("public_demo_case_count", run.get("public_demo_case_count"))
            or public_demo_case_count
            if spec["type"] == "knot"
            else None
        ),
        "evaluation_case_count": (
            suite.get("evaluation_case_count", run.get("evaluation_case_count"))
            if spec["type"] != "knot"
            else None
        ),
        "training_case_count": (
            suite.get("training_case_count", run.get("training_case_count"))
            if spec["type"] != "knot"
            else None
        ),
        "representative_case": {
            "id": representative["id"],
            "scale": representative["scale"],
            "label": representative["label"],
            "dimension": representative.get("dimension"),
        },
        "replay_cases": replay_cases,
        "steps": steps,
    }


def _project_suite_steps(
    iterations: list[dict[str, Any]],
    representative: dict[str, Any],
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    solutions = {solution["iteration"]: solution for solution in representative["solutions"]}
    steps: list[dict[str, Any]] = []
    for iteration in iterations:
        number = int(iteration["iteration"])
        solution = solutions.get(number, {})
        candidate_changed = iteration.get("candidate_changed")
        if spec["type"] == "knot" and candidate_changed is None:
            candidate_changed = iteration.get("code_changed")
        step = {
            "iteration": number,
            "summary": iteration.get("agent_summary", "No proposal summary recorded."),
            "algorithm": iteration.get("algorithm", "Unlabelled proposal"),
            "valid": iteration.get("valid"),
            "status": solution.get("status", "not-recorded"),
            "code_changed": iteration.get("code_changed") if spec["type"] != "knot" else None,
            "candidate_changed": candidate_changed,
            "agent_seconds": iteration.get("agent_seconds"),
            "evaluation_seconds": iteration.get("evaluation_seconds"),
            "candidate_score": solution.get("candidate_score"),
            "best_score": solution.get("best_score"),
            "candidate_improvement": solution.get("candidate_improvement"),
            "best_improvement": solution.get("best_improvement"),
            "tool_call_attempts": iteration.get("tool_call_attempts"),
            "executed_tool_calls": iteration.get("executed_tool_calls"),
            "successful_tool_calls": iteration.get("successful_tool_calls"),
            "failed_tool_calls": iteration.get("failed_tool_calls"),
            "refused_tool_calls": iteration.get("refused_tool_calls"),
            "unmatched_tool_calls": iteration.get("unmatched_tool_calls"),
        }
        if spec["type"] == "knot":
            candidate = solution.get("candidate")
            candidate = candidate if isinstance(candidate, dict) else {}
            step.update(
                {
                    "certificate_moves": candidate.get("moves", []),
                    "peak_crossing_count": candidate.get("peak_crossing_count"),
                    "regina_version": candidate.get("regina_version"),
                    "verifier_error": iteration.get("error"),
                    "verifier_feedback": iteration.get("verifier_feedback"),
                    "submitted_certificate_steps": iteration.get("submitted_certificate_steps"),
                    "matched_certificate_steps": iteration.get("matched_certificate_steps"),
                    "certificate_tool_trace_matched": iteration.get(
                        "certificate_tool_trace_matched"
                    ),
                    "max_certificate_length": representative.get("max_certificate_length"),
                    "max_temporary_crossing_increase": representative.get(
                        "max_temporary_crossing_increase"
                    ),
                }
            )
        steps.append(step)
    return steps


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
    solutions = [_solution(solution, case, task_type) for solution in case.get("solutions", [])]
    projection: dict[str, Any] = {
        "id": case.get("id"),
        "task_type": task_type,
        "scale": scale,
        "label": _case_label(case, spec, scale),
        "dimension": case.get("dimension"),
        "solutions": solutions,
    }
    fields = {
        "steiner": ("terminal_count", "terminals", "max_steiner_points"),
        "mapf": ("agent_count", "width", "height", "max_steps", "obstacles", "agents"),
        "mesh": ("point_count", "fixed_points", "domain_polygon"),
        "jobshop": ("operation_count", "machine_count", "job_count"),
        "knot": (
            "initial_crossing_count",
            "max_certificate_length",
            "max_temporary_crossing_increase",
        ),
    }[task_type]
    projection.update({field: case.get(field) for field in fields})
    projection["benchmark"] = _benchmark(case, solutions, spec)
    return projection


def _case_label(case: dict[str, Any], spec: dict[str, Any], scale: int) -> str:
    if spec["type"] == "steiner":
        return f"{case.get('dimension', 2)}D · {scale:,} {spec['scale_noun']}"
    return f"{scale:,} {spec['scale_noun']}"


def _solution(solution: dict[str, Any], case: dict[str, Any], task_type: str) -> dict[str, Any]:
    candidate = solution.get("candidate")
    best = solution.get("best")
    if task_type == "knot":
        candidate = _normalized_knot_solution(candidate)
        best = _normalized_knot_solution(best)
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
