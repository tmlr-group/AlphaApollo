"""Persistent workspace and deterministic feedback for the Steiner loop."""

from __future__ import annotations

import hashlib
import json
import math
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
from examples.math.steiner.problem import (
    OptimizationRound,
    RoundCaseResult,
    ScaleCase,
    ScaleSuite,
    ScoredCandidate,
    SteinerDataError,
    baseline_candidates,
    candidate_status,
    demo_payload,
    generate_terminals,
    load_suite,
    parse_and_score_candidate,
)
from alphaapollo.reasoning.verification.math.support import (
    FeedbackVerifierConfig,
    candidate_process_environment,
    candidate_runtime_seconds,
)

OPTIMIZER_FILENAME = "optimizer.py"
PROBLEM_FILENAME = "problem.json"
LAST_EVALUATION_FILENAME = "last_evaluation.json"

STARTER_OPTIMIZER = '''#!/usr/bin/env python3
"""Empty scaffold: the first Apollo agent call must implement the solver."""


def main() -> None:
    raise NotImplementedError("no initial solution; implement optimizer.py from the problem")


if __name__ == "__main__":
    main()
'''

WORKSPACE_README = """# Steiner optimization workspace

AlphaApollo calls Codex repeatedly in this same directory. `optimizer.py` is
an intentionally unimplemented scaffold, not an initial solution. The first
call must solve the task from the problem statement; later calls revise the
same file using trusted feedback.

`problem.json` contains six public training cases across 2D and 3D. For trusted
evaluation the host runs `python optimizer.py`, sends eighteen held-out cases on
stdin, validates the submitted topology, and sums only the submitted tree edges.
The host never chooses edges for the optimizer. Evaluation runs in a disposable
working directory. The next round receives aggregate results in its prompt and
in `last_evaluation.json`; held-out coordinates are not written into this workspace.

`optimizer.py` must read a problem object from stdin when stdin is non-empty and
fall back to `problem.json` for local training runs.

`optimizer.py` must print exactly one JSON object:

```json
{
  "algorithm": "short description of the implemented algorithm",
  "cases": [
    {
      "id": "case-id-from-input",
      "steiner_points": [[0.25, 0.30]],
      "edges": [[0, 100], [100, 1]]
    }
  ]
}
```

All requested case ids are required exactly once. Node ids index terminals first,
then submitted Steiner points. Edges must form one explicit tree over every node:
exactly `node_count - 1` unique, in-range, non-self edges with no cycle. Do not
move terminals. Steiner points must be unique finite coordinates in the case's
unit square or unit cube and respect its limit. Stdout is reserved for JSON.
"""


def initialize_agent_workspace(suite: ScaleSuite, workspace: Path) -> None:
    """Create the public problem and an unimplemented scaffold for a unique run."""

    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / OPTIMIZER_FILENAME).write_text(STARTER_OPTIMIZER, encoding="utf-8")
    (workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
    _write_json(
        workspace / PROBLEM_FILENAME,
        _problem_payload(suite, suite.training_cases, split="public training"),
    )


def _problem_payload(
    suite: ScaleSuite,
    cases: tuple[ScaleCase, ...],
    *,
    split: str,
) -> dict[str, Any]:
    return {
        "task_id": suite.task_id,
        "generator_version": suite.generator_version,
        "split": split,
        "objective": "minimize the sum of submitted explicit tree-edge lengths",
        "node_indexing": "terminals first, then steiner_points",
        "cases": [
            {
                "id": case.id,
                "dimension": case.dimension,
                "terminal_count": case.terminal_count,
                "max_steiner_points": case.max_steiner_points,
                "terminals": [list(point) for point in generate_terminals(case)],
            }
            for case in cases
        ],
    }


class SteinerFeedbackVerifier(Verifier):
    """Execute the current algorithm once and return trusted score feedback."""

    def __init__(
        self,
        suite: ScaleSuite,
        *,
        workspace: Path,
        algorithm_versions: Path,
        round_budget: int,
        timeout_s: float = 30.0,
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
        self._baselines = baseline_candidates(suite.evaluation_cases)
        self._best: dict[str, ScoredCandidate] = dict(self._baselines)
        self._rounds: list[OptimizationRound] = []
        self._previous_digest = hashlib.sha256(STARTER_OPTIMIZER.encode()).hexdigest()
        (self._algorithm_versions / "round-00-scaffold.py").write_text(
            STARTER_OPTIMIZER,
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
            raise ValueError("the persistent Steiner verifier requires concurrency one")
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "finish":
            return self._final_result(request)
        if step_id != "evaluate":
            raise ValueError(f"unexpected verifier step {step_id!r}")
        if len(self._rounds) >= self._round_budget:
            raise RuntimeError("received more optimizer rounds than the configured budget")
        round_ = self._evaluate_round(request, len(self._rounds) + 1)
        self._rounds.append(round_)
        feedback = _feedback(round_, self._suite, self._baselines)
        _write_json(
            self._workspace / LAST_EVALUATION_FILENAME,
            _last_evaluation_payload(round_, self._suite, self._baselines, feedback),
        )
        details = {
            "iteration": round_.iteration,
            "algorithm_sha256": round_.algorithm_sha256,
            "code_changed": round_.code_changed,
            "error": round_.error,
            "cases": [
                {
                    "id": result.case_id,
                    "status": result.status,
                    "candidate_length": (
                        None if result.candidate is None else result.candidate.length
                    ),
                    "best_length": result.best.length,
                }
                for result in round_.cases
            ],
        }
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass" if round_.error is None else "fail",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details=details,
            trust_level=2,
            false_positive_risk=0.0,
        )

    def _evaluate_round(self, request: VerificationRequest, iteration: int) -> OptimizationRound:
        started = time.perf_counter()
        source = ""
        digest = ""
        code_changed = False
        algorithm = "invalid optimizer output"
        error: str | None = None
        scored: dict[str, ScoredCandidate] | None = None
        try:
            optimizer_path = self._workspace / OPTIMIZER_FILENAME
            source = optimizer_path.read_text(encoding="utf-8")
            if not source.strip():
                raise SteinerDataError(f"{OPTIMIZER_FILENAME} is empty")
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
                allow_nan=False,
            )
            with tempfile.TemporaryDirectory(prefix="apollo-steiner-evaluation-") as directory:
                evaluation_workspace = Path(directory)
                (evaluation_workspace / OPTIMIZER_FILENAME).write_text(
                    source,
                    encoding="utf-8",
                )
                completed = subprocess.run(
                    [sys.executable, OPTIMIZER_FILENAME],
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
                raise SteinerDataError(
                    f"optimizer exited with code {completed.returncode}: {stderr or 'no stderr'}"
                )
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError as exc:
                raise SteinerDataError(f"optimizer stdout is not one JSON object: {exc}") from exc
            algorithm, scored = parse_and_score_candidate(
                self._suite.evaluation_cases,
                payload,
                iteration=iteration,
            )
        except subprocess.TimeoutExpired:
            error = f"optimizer exceeded the {self._timeout_s:.1f}s host timeout"
        except (OSError, UnicodeError, SteinerDataError) as exc:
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
        feedback = f"Completed {len(self._rounds)} Verifier-scored optimizer revisions."
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details={"optimization_rounds": len(self._rounds)},
            trust_level=2,
            false_positive_risk=0.0,
        )


def _feedback(
    round_: OptimizationRound,
    suite: ScaleSuite,
    baselines: dict[str, ScoredCandidate],
) -> str:
    lines = [
        f"Verifier feedback for optimization round {round_.iteration}:",
        f"optimizer.py changed since the previous round: {'yes' if round_.code_changed else 'no'}.",
    ]
    if round_.error is not None:
        lines.append(f"INVALID CANDIDATE: {round_.error}")
    for aggregate in _aggregate_results(round_, suite, baselines):
        counts = aggregate["status_counts"]
        if aggregate["raw_improvement_percent"] is None:
            lines.append(
                f"- {aggregate['dimension']}D {aggregate['terminal_count']} terminals x "
                f"{aggregate['case_count']} held-out: "
                f"invalid; retained aggregate best improvement "
                f"{aggregate['best_improvement_percent']:.4f}%."
            )
            continue
        lines.append(
            f"- {aggregate['dimension']}D {aggregate['terminal_count']} terminals x "
            f"{aggregate['case_count']} held-out: "
            f"raw mean improvement {aggregate['raw_improvement_percent']:.4f}% "
            f"(worst seed {aggregate['worst_raw_improvement_percent']:.4f}%); "
            f"aggregate best {aggregate['best_improvement_percent']:.4f}%; "
            f"statuses {counts['improved']} improved / {counts['matched-best']} matched / "
            f"{counts['regressed']} regressed; average "
            f"{aggregate['average_steiner_points']:.1f} Steiner points, "
            f"{aggregate['average_low_degree_steiner']:.1f} with degree 1 or 2."
        )
    lines.append(
        "Use these measured results and the existing optimizer.py for the next revision. "
        "Change the algorithm itself; do not hand-write a precomputed candidate file."
    )
    return "\n".join(lines)


def _last_evaluation_payload(
    round_: OptimizationRound,
    suite: ScaleSuite,
    baselines: dict[str, ScoredCandidate],
    feedback: str,
) -> dict[str, Any]:
    return {
        "iteration": round_.iteration,
        "algorithm_sha256": round_.algorithm_sha256,
        "code_changed": round_.code_changed,
        "valid": round_.error is None,
        "error": round_.error,
        "feedback": feedback,
        "scales": _aggregate_results(round_, suite, baselines),
    }


def _aggregate_results(
    round_: OptimizationRound,
    suite: ScaleSuite,
    baselines: dict[str, ScoredCandidate],
) -> list[dict[str, Any]]:
    by_id = {result.case_id: result for result in round_.cases}
    aggregates: list[dict[str, Any]] = []
    families = sorted({(case.dimension, case.terminal_count) for case in suite.evaluation_cases})
    for dimension, terminal_count in families:
        cases = tuple(
            case
            for case in suite.evaluation_cases
            if (case.dimension, case.terminal_count) == (dimension, terminal_count)
        )
        results = tuple(by_id[case.id] for case in cases)
        candidates = tuple(result.candidate for result in results if result.candidate is not None)
        raw_improvements = tuple(
            (baselines[result.case_id].length - result.candidate.length)
            / baselines[result.case_id].length
            * 100.0
            for result in results
            if result.candidate is not None
        )
        best_improvements = tuple(
            (baselines[result.case_id].length - result.best.length)
            / baselines[result.case_id].length
            * 100.0
            for result in results
        )
        status_counts = {
            status: sum(result.status == status for result in results)
            for status in ("improved", "matched-best", "regressed", "invalid")
        }
        all_valid = len(candidates) == len(results)
        aggregates.append(
            {
                "dimension": dimension,
                "terminal_count": terminal_count,
                "case_count": len(cases),
                "raw_improvement_percent": (
                    math.fsum(raw_improvements) / len(raw_improvements) if all_valid else None
                ),
                "worst_raw_improvement_percent": min(raw_improvements) if all_valid else None,
                "best_improvement_percent": math.fsum(best_improvements) / len(best_improvements),
                "average_steiner_points": (
                    math.fsum(len(candidate.steiner_points) for candidate in candidates)
                    / len(candidates)
                    if all_valid
                    else None
                ),
                "average_low_degree_steiner": (
                    math.fsum(
                        candidate.degree_one_steiner + candidate.degree_two_steiner
                        for candidate in candidates
                    )
                    / len(candidates)
                    if all_valid
                    else None
                ),
                "status_counts": status_counts,
            }
        )
    return aggregates


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def create_verifier(config: dict[str, Any]) -> SteinerFeedbackVerifier:
    """Build one fresh stateful Verifier from a registered custom resource."""

    settings = FeedbackVerifierConfig.from_mapping(config)
    suite = load_suite(settings.suite)
    initialize_agent_workspace(suite, settings.workspace)
    return SteinerFeedbackVerifier(
        suite,
        workspace=settings.workspace,
        algorithm_versions=settings.algorithm_versions,
        round_budget=settings.round_budget,
        timeout_s=settings.timeout_s,
        evidence_path=settings.evidence_path,
    )
