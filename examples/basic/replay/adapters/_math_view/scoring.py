"""Score extraction, Gauss validation, and baseline comparisons for Math replays."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

_GAUSS_TOKEN = re.compile(r"^([+-])[<>](\d+)$")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: Any) -> float | None:
    return float(value) if _finite(value) else None


def _percent_reduction(baseline: float, value: float) -> float | None:
    return 100.0 * (baseline - value) / baseline if baseline != 0 else None


def _score_improvement(score: float, baseline: float, direction: str) -> float:
    if baseline == 0:
        return 0.0 if score == 0 else (-math.inf if direction == "lower" else math.inf)
    signed = (baseline - score) / abs(baseline)
    return 100.0 * (signed if direction == "lower" else -signed)


def _preferred_score(solution: dict[str, Any]) -> float | None:
    best = solution.get("best_score")
    return best if _finite(best) else _number(solution.get("candidate_score"))


def _improvements(candidate: Any, best: Any) -> tuple[float | None, float | None]:
    def value(item: Any) -> float | None:
        if not isinstance(item, dict):
            return None
        raw = item.get("improvement_percent")
        return float(raw) if _finite(raw) else None

    return value(candidate), value(best)


def _normalized_knot_solution(value: object) -> object:
    """Preserve a knot solution while dropping incomplete Gauss diagnostics."""

    if not isinstance(value, dict):
        return value
    normalized = dict(value)
    crossing_count = value.get("crossing_count")
    tokens = value.get("oriented_gauss")
    valid = (
        isinstance(crossing_count, int)
        and not isinstance(crossing_count, bool)
        and crossing_count >= 0
        and isinstance(tokens, list)
        and len(tokens) == 2 * crossing_count
    )
    occurrences: dict[int, list[str]] = {}
    if valid:
        for token in tokens:
            match = _GAUSS_TOKEN.fullmatch(token) if isinstance(token, str) else None
            if match is None:
                valid = False
                break
            crossing = int(match.group(2))
            if not 1 <= crossing <= crossing_count:
                valid = False
                break
            occurrences.setdefault(crossing, []).append(match.group(1))
        if valid:
            valid = set(occurrences) == set(range(1, crossing_count + 1)) and all(
                len(passes) == 2 and set(passes) == {"+", "-"} for passes in occurrences.values()
            )
    normalized["oriented_gauss"] = list(tokens) if valid else None
    return normalized


def _benchmark(
    case: dict[str, Any], solutions: list[dict[str, Any]], spec: dict[str, Any]
) -> dict[str, Any]:
    """Compare the retained best with the first Verifier-scored reference."""

    scored = []
    for solution in solutions:
        score = _preferred_score(solution)
        if score is not None:
            scored.append((solution, score))
    if not scored:
        raise ValueError(f"Math replay case {case.get('id')!r} has no scored baseline")
    baseline_solution, baseline_score = scored[0]
    final_solution, best_score = scored[-1]
    assert baseline_score is not None and best_score is not None
    improvement = (
        100.0 * (baseline_score - best_score) / baseline_score
        if baseline_score != 0.0
        else (0.0 if best_score == 0.0 else None)
    )
    status, state, detail = _benchmark_outcome(
        case, final_solution, spec["type"], baseline_score, best_score
    )
    baseline_iteration = int(baseline_solution["iteration"])
    return {
        "baseline_name": spec["baseline"]["name"],
        "baseline_iteration": baseline_iteration,
        "baseline_origin": "Start" if baseline_iteration == 0 else f"Round {baseline_iteration}",
        "baseline_score": baseline_score,
        "best_score": best_score,
        "improvement_percent": improvement,
        "status": status,
        "state": state,
        "detail": detail,
    }


def _benchmark_outcome(
    case: dict[str, Any],
    final_solution: dict[str, Any],
    task_type: str,
    baseline_score: float,
    best_score: float,
) -> tuple[str, str, str]:
    if task_type == "mapf":
        metrics = final_solution.get("aggregate_best") or final_solution.get("aggregate") or {}
        feasible = int(metrics.get("feasible_cases") or 0)
        total = int(metrics.get("case_count") or case.get("evaluation_case_count") or 0)
        if total > 0 and feasible == total:
            ratio = metrics.get("mean_makespan_ratio")
            detail = (
                f"Makespan is {float(ratio):.3f}× the Verifier lower bound."
                if _finite(ratio)
                else "Every measured warehouse is collision-free."
            )
            return "ALL CASES FEASIBLE", "complete", detail
        issues = int(round(best_score))
        return (
            f"{feasible}/{total} CASES FEASIBLE",
            "incomplete",
            f"{issues:,} coordination issues remain at this scale.",
        )

    if task_type == "mesh":
        shown = final_solution.get("best") or final_solution.get("candidate") or {}
        added = len(shown.get("added_points") or [])
        if best_score == 0.0:
            return (
                "ZERO WIDE TRIANGLES",
                "complete",
                f"The shown repair reaches the target with {added:,} added points.",
            )
        return (
            "REPAIR INCOMPLETE",
            "incomplete",
            f"{best_score:.3f} wide triangles per 100 fixed points remain.",
        )

    if task_type == "knot":
        if best_score == 0.0:
            return (
                "ZERO-CROSSING DIAGRAM",
                "complete",
                "Trusted Regina replay reduced the retained diagram to zero crossings.",
            )
        return (
            "DIAGRAM IMPROVED" if best_score < baseline_score else "NO RETAINED IMPROVEMENT",
            "improved" if best_score < baseline_score else "incomplete",
            f"{best_score:,.0f} trusted crossings remain in the retained diagram.",
        )

    if task_type == "cgal":
        final = final_solution.get("best") or final_solution.get("candidate") or {}
        bad = int(final.get("bad_triangles") or 0)
        if best_score < baseline_score:
            return (
                "BEAT INITIALIZED MESH",
                "improved",
                f"The retained mesh has {bad:,} poor triangles after independent verification.",
            )
        attempts = case["solutions"][1:]
        measured = sum(solution.get("candidate") is not None for solution in attempts)
        return (
            "BASELINE RETAINED",
            "incomplete",
            f"{measured} of {len(attempts)} attempts produced measured candidates; "
            "all measured regressions were rolled back.",
        )

    improved = best_score < baseline_score
    state = "improved" if improved else "incomplete"
    status = "BEAT BASELINE" if improved else "DID NOT BEAT BASELINE"
    if task_type == "steiner":
        count = int((final_solution.get("aggregate") or {}).get("case_count") or 1)
        detail = f"Measured across {count} held-out networks at this scale."
    else:
        detail = f"Selected schedule finishes in {best_score:,.0f} time units."
    return status, state, detail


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


def _knot_scores(
    solution: dict[str, Any], _case: dict[str, Any]
) -> tuple[float | None, float | None]:
    def crossings(item: Any) -> float | None:
        return _number(item.get("crossing_count")) if isinstance(item, dict) else None

    return crossings(solution.get("candidate")), crossings(solution.get("best"))


_ScoreProjector = Callable[[dict[str, Any], dict[str, Any]], tuple[float | None, float | None]]
_SCORES: dict[str, _ScoreProjector] = {
    "steiner": _steiner_scores,
    "mapf": _mapf_scores,
    "mesh": _mesh_scores,
    "jobshop": _jobshop_scores,
    "knot": _knot_scores,
}
