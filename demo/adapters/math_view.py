"""Project a recorded AlphaApollo-Math replay into the demo Workbench.

The Math demo publishes a JavaScript assignment so its static page can open
without a backend. This reader keeps the real geometry, submitted solutions,
and best-so-far scores needed by the Workbench's interactive replay while
projecting the verbose iteration metadata into compact proposal cards.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ASSIGNMENT = re.compile(r"^window\.[A-Z0-9_]+=(.*);\s*$", re.DOTALL)


def build_math_view(path: Path) -> dict:
    """Read one real Math replay assignment into a compact, stable view model."""

    match = _ASSIGNMENT.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"unsupported AlphaApollo-Math replay assignment: {path}")
    payload = json.loads(match.group(1))
    run = payload.get("run", {})
    iterations = run.get("iterations")
    cases = payload.get("cases")
    if not isinstance(iterations, list) or not iterations:
        raise ValueError(f"Math replay has no iteration metadata: {path}")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Math replay has no evaluated cases: {path}")

    representative = max(
        cases,
        key=lambda case: (
            int(case.get("terminal_count", case.get("operation_count", 0))),
            int(case.get("dimension", 0)),
        ),
    )
    solutions = {
        int(solution["iteration"]): solution
        for solution in representative.get("solutions", [])
        if "iteration" in solution
    }
    steps = []
    for iteration in iterations:
        number = int(iteration["iteration"])
        solution = solutions.get(number, {})
        aggregate = solution.get("aggregate", {})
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
                "candidate_score": aggregate.get("candidate_normalized_length"),
                "best_score": aggregate.get("best_normalized_length"),
                "candidate_improvement": aggregate.get("candidate_improvement_percent"),
                "best_improvement": aggregate.get("best_improvement_percent"),
            }
        )

    suite = payload.get("suite", {})
    return {
        "source_path": path,
        "schema_version": payload.get("schema_version"),
        "source": payload.get("source", "unknown"),
        "task_id": suite.get("task_id", "AlphaApollo-Math replay"),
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
            "id": representative.get("id", "largest evaluated case"),
            "scale": representative.get("terminal_count", representative.get("operation_count")),
            "dimension": representative.get("dimension"),
        },
        "replay_cases": [_replay_case(case) for case in cases],
        "steps": steps,
    }


def _replay_case(case: dict) -> dict:
    return {
        "id": case.get("id"),
        "dimension": case.get("dimension", 2),
        "terminal_count": case.get("terminal_count", case.get("operation_count", 0)),
        "terminals": case.get("terminals", []),
        "solutions": [
            {
                "iteration": solution.get("iteration"),
                "status": solution.get("status", "not-recorded"),
                "candidate": solution.get("candidate"),
                "best": solution.get("best"),
                "aggregate": solution.get("aggregate", {}),
            }
            for solution in case.get("solutions", [])
        ],
    }


__all__ = ["build_math_view"]
