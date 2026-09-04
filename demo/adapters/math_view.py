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

_GAUSS_TOKEN = re.compile(r"^([+-])[<>](\d+)$")

_ASSIGNMENT = re.compile(r"^window\.[A-Z0-9_]+=(.*);\s*$", re.DOTALL)

_TASKS: dict[str, dict[str, Any]] = {
    "euclidean-steiner-scale-suite": {
        "slug": "steiner-scale",
        "type": "steiner",
        "title": "Connect every point with less wire",
        "heading": "Build lower-cost infrastructure networks",
        "intro": "Small geometry improvements compound across every kilometer of a network.",
        "technical_name": "Euclidean Steiner tree construction",
        "application": {
            "sector": "Telecom and utilities",
            "mission": "Plan a lower-cost fiber backbone",
            "story": (
                "A network operator must connect hundreds or thousands of sites and may "
                "place junction boxes wherever they reduce the total cable required."
            ),
            "impact": (
                "The same design pressure appears in fiber, utility corridors, pipelines, "
                "and circuit routing. Even a small percentage reduction can save substantial "
                "material and construction cost at scale."
            ),
            "success": "Every site connected; lower total length wins",
        },
        "baseline": {
            "name": "Terminal-only MST",
            "note": (
                "A minimum spanning tree connects the required sites directly without adding "
                "new junctions. It is a practical reference, not the exact Steiner optimum."
            ),
        },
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
        "heading": "Keep a robotic warehouse moving",
        "intro": "Fleet coordination turns shared aisles into reliable order throughput.",
        "technical_name": "Multi-agent path finding",
        "application": {
            "sector": "Warehouse automation",
            "mission": "Route a dense robot fleet through shared aisles",
            "story": (
                "Hundreds of robots must carry orders between storage and packing stations "
                "without blocking one another, swapping through the same edge, or colliding."
            ),
            "impact": (
                "A stronger planner lets the same building move more orders with fewer traffic "
                "jams, emergency stops, and idle robots."
            ),
            "success": "Every robot arrives collision-free; then finish sooner",
        },
        "baseline": {
            "name": "Independent shortest paths",
            "note": (
                "Round one routes each robot independently. It is fast but ignores fleet-level "
                "conflicts, so improvement is meaningful only if the remaining failures are "
                "shown as well."
            ),
        },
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
        "heading": "Prepare geometry for reliable simulation",
        "intro": "Repair poor elements without making the engineering model unnecessarily large.",
        "technical_name": "Non-obtuse Delaunay mesh repair",
        "application": {
            "sector": "Engineering simulation",
            "mission": "Repair a mesh before running physical analysis",
            "story": (
                "Engineers convert parts, terrain, and scanned geometry into triangle meshes "
                "before simulating heat, stress, or flow. Wide triangles must be repaired while "
                "keeping the model compact."
            ),
            "impact": (
                "Poorly shaped elements can degrade numerical behavior, while every added point "
                "increases downstream simulation cost. The useful solution balances both."
            ),
            "success": "Zero wide triangles; fewer repair points break ties",
        },
        "baseline": {
            "name": "No repair points",
            "note": (
                "The original Delaunay mesh is measured before any new points are added. Zero "
                "wide triangles is an exact completion target; minimum point count is not known."
            ),
        },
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
        "heading": "Deliver more orders with the same factory",
        "intro": "Better schedules turn machine flexibility into shorter production cycles.",
        "technical_name": "Flexible job-shop scheduling",
        "application": {
            "sector": "Factory operations",
            "mission": "Schedule a flexible production line",
            "story": (
                "Each customer order contains dependent operations, and each operation can run "
                "on only a subset of machines. The factory must assign and time all work without "
                "machine overlap."
            ),
            "impact": (
                "Reducing the final completion time means more orders per shift, less work in "
                "progress, and faster delivery without buying additional equipment."
            ),
            "success": "Every operation is valid; lower factory makespan wins",
        },
        "baseline": {
            "name": "Sequential first-fit",
            "note": (
                "A deterministic greedy scheduler chooses the earliest available eligible "
                "machine. It is a reproducible reference, not a proven optimal schedule."
            ),
        },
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
    "cgal-feature-remeshing": {
        "slug": "cgal-remeshing",
        "type": "cgal",
        "title": "Improve a 50,000-face surface mesh",
        "heading": "Repair triangle quality without losing the shape",
        "intro": "Each bounded CGAL attempt is measured before it can replace the trusted mesh.",
        "technical_name": "Feature-preserving CGAL surface remeshing",
        "application": {
            "sector": "Geometry processing",
            "mission": "Prepare a scanned surface for reliable simulation",
            "story": (
                "A scanned model contains 50,000 triangles. The task redistributes them to "
                "reduce geometric error and poor elements without changing topology or "
                "damaging sharp features."
            ),
            "impact": (
                "Cleaner surface meshes improve downstream simulation, rendering, and "
                "manufacturing pipelines. A plausible-looking mesh is not enough: every "
                "candidate must pass independent geometric checks."
            ),
            "success": "Preserve legality and shape; lower error, then fewer poor triangles",
        },
        "baseline": {
            "name": "Initialized 50k-face mesh",
            "note": (
                "The initialized CGAL simplification is the retained reference. Every candidate "
                "must preserve the protected shape and topology before its triangle-quality "
                "improvement can be retained."
            ),
        },
        "description": (
            "Choose bounded region, batch, target-scale, and placement controls; submit a "
            "complete 50,000-face candidate that preserves the protected mesh invariants."
        ),
        "workflow": (
            "The solver revises one remeshing strategy, CGAL produces a complete candidate, "
            "and the trusted Verifier independently measures it before retaining or rolling "
            "it back."
        ),
        "validation": (
            "Face budget, connected topology, degeneracy, self-intersection, finite curvature, "
            "and protected-feature drift"
        ),
        "evaluation": "Approximate symmetric surface error, then poor-triangle count",
        "scale_key": "face_budget",
        "scale_noun": "faces",
        "score_label": "poor triangles",
        "curve_scale": "linear",
        "visual_title": "REMESHING DIAGNOSTIC VIEW",
        "visual_hint": "Drag to rotate · Step through all measured attempts",
        "visual_footer": "METRIC-DRIVEN WIREFRAME · RECORDED VALUES ARE AUTHORITATIVE",
    },
    "fixed-material-multiload-topology": {
        "slug": "matlab-topology",
        "type": "topology",
        "title": "Grow a stiffer bridge with fixed material",
        "heading": "Redistribute material across three load cases",
        "intro": (
            "Every round preserves the same material budget while MATLAB re-solves the structure."
        ),
        "technical_name": "Fixed-material multi-load topology optimization",
        "application": {
            "sector": "Structural engineering",
            "mission": "Design a bridge that stays stiff under multiple loads",
            "story": (
                "A bridge deck must withstand a central load, an offset vehicle load, and side "
                "wind without using more than 38 percent of the available material."
            ),
            "impact": (
                "A better material layout reduces deformation without increasing mass, making "
                "the same design budget work harder across competing operating conditions."
            ),
            "success": "Material fixed at 38%; lower weighted compliance wins",
        },
        "baseline": {
            "name": "Uniform density field",
            "note": (
                "The reference spreads all available material uniformly. MATLAB evaluates it "
                "with the same finite-element model used for every retained candidate."
            ),
        },
        "description": (
            "Redistribute a fixed amount of material over a 240 by 80 finite-element grid while "
            "preserving all three load cases and reducing weighted compliance."
        ),
        "workflow": (
            "The Agent directly calls MATLAB to produce each density; the Verifier then "
            "recomputes its metrics and retains only a feasible strict improvement."
        ),
        "validation": "Density bounds, grid shape, three loads, and fixed volume fraction",
        "evaluation": "Weighted compliance under a fixed reference model",
        "scale_key": "element_count",
        "scale_noun": "elements",
        "score_label": "weighted compliance",
        "score_direction": "lower",
        "curve_scale": "linear",
        "visual_title": "LIVE MATERIAL DENSITY",
        "visual_hint": "Bright cells carry more material · Scroll to zoom",
        "visual_footer": "COMPLETE MATLAB DENSITY FIELD",
    },
    "fixed-budget-spectral-network": {
        "slug": "sage-spectral",
        "type": "spectral",
        "title": "Remove weak links without adding edges",
        "heading": "Strengthen a network under a fixed edge budget",
        "intro": "SageMath searches bounded rewires; NumPy independently scores the result.",
        "technical_name": "Fixed-budget spectral graph optimization",
        "application": {
            "sector": "Resilient network design",
            "mission": "Rewire a network so local failures are less likely to split it",
            "story": (
                "Eighty sites must remain connected with exactly 120 links and no overloaded "
                "hub, even when a few structurally weak links fail."
            ),
            "impact": (
                "Higher algebraic connectivity indicates fewer narrow bottlenecks, improving "
                "the network's ability to route around localized failures."
            ),
            "success": "Exactly 120 edges and degree at most five; higher connectivity wins",
        },
        "baseline": {
            "name": "Initial fixed-budget graph",
            "note": (
                "The reference is the complete feasible starting graph. SageMath recomputes its "
                "Laplacian spectrum before any edge swap is accepted."
            ),
        },
        "description": (
            "Rewire an 80-node simple connected graph without changing its 120-edge budget or "
            "maximum-degree constraint, maximizing algebraic connectivity."
        ),
        "workflow": (
            "The Agent directly calls SageMath to search bounded edge swaps; the Verifier "
            "independently recomputes lambda_2 and retains only a feasible improvement."
        ),
        "validation": "Simple connected graph, exact edge budget, and bounded maximum degree",
        "evaluation": "Laplacian algebraic connectivity",
        "scale_key": "node_count",
        "scale_noun": "nodes",
        "score_label": "algebraic connectivity",
        "score_direction": "higher",
        "curve_scale": "linear",
        "visual_title": "LIVE SPECTRAL NETWORK",
        "visual_hint": "Node color follows the Fiedler vector · Scroll to zoom",
        "visual_footer": "COMPLETE SAGEMATH GRAPH STATE",
    },
    "regina-monster-knot-simplification": {
        "slug": "knot-simplification",
        "type": "knot",
        "title": "Untangle a knot with checked local moves",
        "heading": "Simplify topology without trusting the model's claim",
        "intro": (
            "Every retained improvement is replayed by Regina before it becomes the new state."
        ),
        "technical_name": "Reidemeister-move knot diagram simplification",
        "application": {
            "sector": "Computational topology",
            "mission": "Reduce a knot diagram through certified local transformations",
            "story": (
                "A model proposes state-local Reidemeister moves, while an independent "
                "topology engine replays the complete certificate and owns acceptance."
            ),
            "impact": (
                "The pattern demonstrates auditable tool-using search: generation explores, "
                "but deterministic domain software controls validity and best-so-far state."
            ),
            "success": "Preserve the link type; lower crossing count wins",
        },
        "baseline": {
            "name": "Original Monster diagram",
            "note": (
                "The ten-crossing Regina example is the trusted starting state. Every later "
                "diagram is derived from recorded, replayed Reidemeister moves."
            ),
        },
        "description": (
            "Submit a complete knot state and bounded move certificate. The Verifier replays "
            "each move in Regina and retains only a lower-crossing result."
        ),
        "workflow": (
            "Fresh model rounds inspect and transform the retained state; Regina validates the "
            "certificate, records Gauss data, and returns precise revision feedback."
        ),
        "validation": "State digests, component count, move legality, and bounded crossing height",
        "evaluation": "Retained crossing count",
        "scale_key": "initial_crossing_count",
        "scale_noun": "starting crossings",
        "score_label": "crossings",
        "curve_scale": "linear",
        "visual_title": "TRUSTED GAUSS CHORD REPLAY",
        "visual_hint": (
            "Green/large = over · orange/small = under · chevron = other-strand direction"
        ),
        "visual_footer": "+ OVER · − UNDER · › LEFT→RIGHT · ‹ RIGHT→LEFT",
    },
}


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
    solutions = {solution["iteration"]: solution for solution in representative["solutions"]}
    steps = []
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

    case: dict[str, Any] = {
        "id": payload.get("fixture", {}).get("fixture_id", "recorded-cgal-fixture"),
        "task_type": "cgal",
        "scale": face_budget,
        "label": f"{face_budget:,} faces",
        "dimension": 3,
        "face_budget": face_budget,
        "engine_version": payload.get("engine_version", "CGAL"),
        "solutions": [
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
        ],
    }
    steps = []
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
        case["solutions"].append(
            {
                "iteration": iteration,
                "status": status,
                "candidate": candidate,
                "best": retained,
                "candidate_score": candidate_score,
                "best_score": best_score,
                "candidate_improvement": (
                    None
                    if candidate_score is None
                    else _percent_reduction(baseline["bad_triangles"], candidate_score)
                ),
                "best_improvement": _percent_reduction(baseline["bad_triangles"], best_score),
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
                "candidate_improvement": (
                    None
                    if candidate_score is None
                    else _percent_reduction(baseline["bad_triangles"], candidate_score)
                ),
                "best_improvement": _percent_reduction(baseline["bad_triangles"], best_score),
            }
        )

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


def _percent_reduction(baseline: float, value: float) -> float | None:
    return 100.0 * (baseline - value) / baseline if baseline != 0 else None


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


def _score_improvement(score: float, baseline: float, direction: str) -> float:
    if baseline == 0:
        return 0.0 if score == 0 else (-math.inf if direction == "lower" else math.inf)
    signed = (baseline - score) / abs(baseline)
    return 100.0 * (signed if direction == "lower" else -signed)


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


def _preferred_score(solution: dict[str, Any]) -> float | None:
    best = solution.get("best_score")
    return best if _finite(best) else _number(solution.get("candidate_score"))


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


def _knot_scores(
    solution: dict[str, Any], _case: dict[str, Any]
) -> tuple[float | None, float | None]:
    def crossings(item: Any) -> float | None:
        return _number(item.get("crossing_count")) if isinstance(item, dict) else None

    return crossings(solution.get("candidate")), crossings(solution.get("best"))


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
    "knot": _knot_scores,
}

__all__ = ["build_math_view"]
