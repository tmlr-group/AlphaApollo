"""Persistent workspace and deterministic robot-routing feedback."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification import (
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from examples.math.robot_routing.problem import (
    GridCase,
    MapfDataError,
    MapSuite,
    OptimizationRound,
    RoundCaseResult,
    ScoredPlan,
    candidate_status,
    demo_payload,
    generate_instance,
    load_suite,
    parse_and_score_candidate,
)
from alphaapollo.reasoning.verification.math.support import (
    FeedbackVerifierConfig,
    candidate_process_environment,
    candidate_runtime_seconds,
)

PLANNER_FILENAME = "planner.py"
PROBLEM_FILENAME = "problem.json"
LAST_EVALUATION_FILENAME = "last_evaluation.json"

STARTER_PLANNER = '''#!/usr/bin/env python3
"""Empty scaffold: the first Apollo agent call must implement the planner."""


def main() -> None:
    raise NotImplementedError("no initial solution; implement planner.py from the problem")


if __name__ == "__main__":
    main()
'''

WORKSPACE_README = """# Warehouse MAPF optimization workspace

AlphaApollo calls Codex repeatedly in this same directory. `planner.py` starts
as an intentionally unimplemented scaffold. The first call must create a
general planner; later calls revise that same algorithm using trusted feedback.

`problem.json` contains one public training warehouse at each of 100, 300, and
1000 robots. Trusted evaluation sends nine held-out warehouses on stdin inside
a disposable directory. Held-out grids and endpoints are not written into this
persistent workspace. The next call sees aggregate results by scale in
`last_evaluation.json`.

`planner.py` must read a non-empty stdin problem during evaluation and fall back
to `problem.json` for local training. It prints exactly one JSON object:

```json
{
  "algorithm": "short description of the implemented planner",
  "cases": [
    {"id": "case-id-from-input", "paths": ["RRUWW", "LLDD"]}
  ]
}
```

There is one U/D/L/R/W string per robot, in input order, with at most
`max_steps` characters. A path ends in implicit waits. The host replays all
robots simultaneously. Its lexicographic objective minimizes:

1. moves outside the grid or into shelves;
2. robots not resting at their goals;
3. vertex collisions plus head-on edge swaps;
4. makespan, then total arrival time, once collision-free.

Colliding output is still measured rather than rejected, so early revisions can
make graded progress toward feasibility. Malformed JSON, missing cases, unknown
moves, and overlong paths make the whole round invalid. Stdout is reserved for
the one result object. Modify the planner algorithm, not a cached candidate.
"""


def initialize_agent_workspace(suite: MapSuite, workspace: Path) -> None:
    """Create public training data and an unimplemented planner scaffold."""

    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / PLANNER_FILENAME).write_text(STARTER_PLANNER, encoding="utf-8")
    (workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
    _write_json(
        workspace / PROBLEM_FILENAME,
        _problem_payload(suite, suite.training_cases, split="public training"),
    )


def _problem_payload(
    suite: MapSuite,
    cases: tuple[GridCase, ...],
    *,
    split: str,
) -> dict[str, Any]:
    payload_cases = []
    for case in cases:
        instance = generate_instance(case)
        payload_cases.append(
            {
                "id": case.id,
                "width": case.width,
                "height": case.height,
                "agent_count": case.agent_count,
                "max_steps": case.max_steps,
                "obstacles": [list(cell) for cell in sorted(instance.obstacles)],
                "agents": [
                    {"start": list(agent.start), "goal": list(agent.goal)}
                    for agent in instance.agents
                ],
            }
        )
    return {
        "task_id": suite.task_id,
        "generator_version": suite.generator_version,
        "split": split,
        "moves": "U/D/L/R/W; paths end in implicit waits",
        "objective": [
            "illegal moves",
            "unfinished robots",
            "vertex collisions plus head-on swaps",
            "makespan",
            "total arrival time",
        ],
        "cases": payload_cases,
    }


class MapfFeedbackVerifier(Verifier):
    """Execute the current planner once and return trusted aggregate feedback."""

    def __init__(
        self,
        suite: MapSuite,
        *,
        workspace: Path,
        algorithm_versions: Path,
        round_budget: int,
        timeout_s: float = 180.0,
        evidence_path: Path | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if round_budget <= 0:
            raise ValueError("round_budget must be positive")
        self._suite = suite
        self._workspace = workspace
        self._algorithm_versions = algorithm_versions
        self._algorithm_versions.mkdir(parents=True, exist_ok=False)
        self._round_budget = round_budget
        self._timeout_s = timeout_s
        self._evidence_path = evidence_path
        self._best: dict[str, ScoredPlan | None] = {
            case.id: None for case in suite.evaluation_cases
        }
        self._rounds: list[OptimizationRound] = []
        self._previous_digest = hashlib.sha256(STARTER_PLANNER.encode()).hexdigest()
        (self._algorithm_versions / "round-00-scaffold.py").write_text(
            STARTER_PLANNER,
            encoding="utf-8",
        )

    @property
    def rounds(self) -> tuple[OptimizationRound, ...]:
        return tuple(self._rounds)

    def verify_batch(
        self,
        requests: list[VerificationRequest] | tuple[VerificationRequest, ...],
    ) -> list[VerificationResult]:
        if len(requests) > 1:
            raise ValueError("the persistent MAPF verifier requires concurrency one")
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "finish":
            return self._final_result(request)
        if step_id != "evaluate":
            raise ValueError(f"unexpected verifier step {step_id!r}")
        if len(self._rounds) >= self._round_budget:
            raise RuntimeError("received more planner rounds than the configured budget")
        round_ = self._evaluate_round(request, len(self._rounds) + 1)
        self._rounds.append(round_)
        aggregates = _aggregate_results(round_, self._suite)
        feedback = _feedback(round_, aggregates)
        _write_json(
            self._workspace / LAST_EVALUATION_FILENAME,
            {
                "iteration": round_.iteration,
                "algorithm_sha256": round_.algorithm_sha256,
                "code_changed": round_.code_changed,
                "valid": round_.error is None,
                "error": round_.error,
                "feedback": feedback,
                "scales": aggregates,
            },
        )
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass" if round_.error is None else "fail",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details={
                "iteration": round_.iteration,
                "algorithm_sha256": round_.algorithm_sha256,
                "code_changed": round_.code_changed,
                "error": round_.error,
                "scales": aggregates,
            },
            trust_level=2,
            false_positive_risk=0.0,
        )

    def _evaluate_round(self, request: VerificationRequest, iteration: int) -> OptimizationRound:
        started = time.perf_counter()
        digest = ""
        code_changed = False
        algorithm = "invalid planner output"
        error: str | None = None
        scored: dict[str, ScoredPlan] | None = None
        try:
            planner_path = self._workspace / PLANNER_FILENAME
            source = planner_path.read_text(encoding="utf-8")
            if not source.strip():
                raise MapfDataError(f"{PLANNER_FILENAME} is empty")
            digest = hashlib.sha256(source.encode()).hexdigest()
            code_changed = digest != self._previous_digest
            self._previous_digest = digest
            (self._algorithm_versions / f"round-{iteration:02d}.py").write_text(
                source,
                encoding="utf-8",
            )
            _write_json(
                self._workspace / PROBLEM_FILENAME,
                _problem_payload(
                    self._suite,
                    self._suite.training_cases,
                    split="public training",
                ),
            )
            evaluation_input = json.dumps(
                _problem_payload(
                    self._suite,
                    self._suite.evaluation_cases,
                    split="held-out evaluation",
                ),
                separators=(",", ":"),
            )
            with tempfile.TemporaryDirectory(prefix="apollo-mapf-evaluation-") as directory:
                evaluation_workspace = Path(directory)
                (evaluation_workspace / PLANNER_FILENAME).write_text(
                    source,
                    encoding="utf-8",
                )
                completed = subprocess.run(
                    [sys.executable, PLANNER_FILENAME],
                    cwd=evaluation_workspace,
                    check=False,
                    capture_output=True,
                    input=evaluation_input,
                    text=True,
                    timeout=self._timeout_s,
                    env=candidate_process_environment(evaluation_workspace),
                )
            if completed.returncode != 0:
                stderr = completed.stderr.strip()[-1200:]
                raise MapfDataError(
                    f"planner exited with code {completed.returncode}: {stderr or 'no stderr'}"
                )
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError as exc:
                raise MapfDataError(f"planner stdout is not one JSON object: {exc}") from exc
            algorithm, scored = parse_and_score_candidate(
                self._suite.evaluation_cases,
                payload,
                iteration=iteration,
            )
        except subprocess.TimeoutExpired:
            error = f"planner exceeded the {self._timeout_s:.1f}s host timeout"
        except (OSError, UnicodeError, MapfDataError) as exc:
            error = str(exc)

        case_results: list[RoundCaseResult] = []
        if scored is None:
            case_results.extend(
                RoundCaseResult(
                    case_id=case.id,
                    status="invalid",
                    candidate=None,
                    best=self._best[case.id],
                )
                for case in self._suite.evaluation_cases
            )
        else:
            for case in self._suite.evaluation_cases:
                candidate = scored[case.id]
                status = candidate_status(candidate, self._best[case.id])
                if status == "improved":
                    self._best[case.id] = candidate
                case_results.append(
                    RoundCaseResult(
                        case_id=case.id,
                        status=status,
                        candidate=candidate,
                        best=self._best[case.id],
                    )
                )
        return OptimizationRound(
            iteration=iteration,
            agent_summary=request.candidate.strip()[:2000],
            algorithm=algorithm,
            algorithm_sha256=digest,
            code_changed=code_changed,
            agent_seconds=candidate_runtime_seconds(request),
            evaluation_seconds=time.perf_counter() - started,
            cases=tuple(case_results),
            error=error,
        )

    def _final_result(self, request: VerificationRequest) -> VerificationResult:
        if len(self._rounds) != self._round_budget:
            raise RuntimeError(
                f"finalizer received {len(self._rounds)} rounds; expected {self._round_budget}"
            )
        if self._evidence_path is not None:
            _write_json(
                self._evidence_path,
                demo_payload(self._suite, rounds=self.rounds, provenance={}),
            )
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=f"Completed {len(self._rounds)} Verifier-scored planner revisions.",
            details={"optimization_rounds": len(self._rounds)},
            trust_level=2,
            false_positive_risk=0.0,
        )


def _aggregate_results(
    round_: OptimizationRound,
    suite: MapSuite,
) -> list[dict[str, Any]]:
    by_id = {result.case_id: result for result in round_.cases}
    aggregates = []
    for agent_count in sorted({case.agent_count for case in suite.evaluation_cases}):
        cases = tuple(case for case in suite.evaluation_cases if case.agent_count == agent_count)
        results = tuple(by_id[case.id] for case in cases)
        candidates = tuple(result.candidate for result in results if result.candidate is not None)
        bests = tuple(result.best for result in results if result.best is not None)
        status_counts = {
            status: sum(result.status == status for result in results)
            for status in ("improved", "matched-best", "regressed", "invalid")
        }
        raw = _plan_totals(candidates) if len(candidates) == len(results) else None
        best = _plan_totals(bests) if len(bests) == len(results) else None
        aggregates.append(
            {
                "agent_count": agent_count,
                "case_count": len(cases),
                "raw": raw,
                "best": best,
                "status_counts": status_counts,
            }
        )
    return aggregates


def _plan_totals(plans: tuple[ScoredPlan, ...]) -> dict[str, Any]:
    feasible = tuple(plan for plan in plans if plan.feasible)
    return {
        "feasible_cases": len(feasible),
        "invalid_moves": sum(plan.invalid_moves for plan in plans),
        "unfinished_agents": sum(plan.unfinished_agents for plan in plans),
        "vertex_collisions": sum(plan.vertex_collisions for plan in plans),
        "edge_swaps": sum(plan.edge_swaps for plan in plans),
        "collisions": sum(plan.collisions for plan in plans),
        "mean_makespan_ratio": (
            sum(plan.makespan / plan.lower_bound_makespan for plan in feasible) / len(feasible)
            if feasible
            else None
        ),
        "mean_total_cost_ratio": (
            sum(plan.total_cost / plan.lower_bound_total_cost for plan in feasible) / len(feasible)
            if feasible
            else None
        ),
    }


def _feedback(round_: OptimizationRound, aggregates: list[dict[str, Any]]) -> str:
    lines = [
        f"Verifier feedback for planner round {round_.iteration}:",
        f"planner.py changed since the previous round: {'yes' if round_.code_changed else 'no'}.",
    ]
    if round_.error is not None:
        lines.append(f"INVALID CANDIDATE: {round_.error}")
    for aggregate in aggregates:
        raw = aggregate["raw"]
        best = aggregate["best"]
        if raw is None:
            best_copy = "none yet" if best is None else _compact_metrics(best)
            lines.append(
                f"- {aggregate['agent_count']} robots x {aggregate['case_count']} held-out: "
                f"invalid; retained best {best_copy}."
            )
            continue
        lines.append(
            f"- {aggregate['agent_count']} robots x {aggregate['case_count']} held-out: "
            f"raw {_compact_metrics(raw)}; best {_compact_metrics(best)}; statuses "
            f"{aggregate['status_counts']['improved']} improved / "
            f"{aggregate['status_counts']['matched-best']} matched / "
            f"{aggregate['status_counts']['regressed']} regressed."
        )
    lines.append(
        "Use these measurements and the existing planner.py for the next revision. "
        "First remove illegal moves and unfinished robots, then collisions; optimize "
        "makespan only after feasibility. Change the general algorithm, not cached paths."
    )
    return "\n".join(lines)


def _compact_metrics(metrics: dict[str, Any] | None) -> str:
    if metrics is None:
        return "none"
    makespan = metrics["mean_makespan_ratio"]
    makespan_text = "n/a" if makespan is None else f"{makespan:.3f}x-LB"
    return (
        f"{metrics['feasible_cases']} feasible, {metrics['invalid_moves']} illegal moves, "
        f"{metrics['unfinished_agents']} unfinished, {metrics['vertex_collisions']} vertex "
        f"+ {metrics['edge_swaps']} swap collisions, makespan {makespan_text}"
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def create_verifier(config: dict[str, Any]) -> MapfFeedbackVerifier:
    """Build one fresh stateful Verifier from a registered custom resource."""

    settings = FeedbackVerifierConfig.from_mapping(config)
    suite = load_suite(settings.suite)
    initialize_agent_workspace(suite, settings.workspace)
    return MapfFeedbackVerifier(
        suite,
        workspace=settings.workspace,
        algorithm_versions=settings.algorithm_versions,
        round_budget=settings.round_budget,
        timeout_s=settings.timeout_s,
        evidence_path=settings.evidence_path,
    )
