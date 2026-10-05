"""Persistent workspace and deterministic feedback for job-shop scheduling."""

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

from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from examples.math.jobshop.problem import (
    ScheduleCase,
    ScheduleCaseResult,
    ScheduleDataError,
    ScheduleRound,
    ScheduleSuite,
    ScoredSchedule,
    baseline_schedules,
    candidate_status,
    demo_payload,
    generate_jobs,
    generate_release_times,
    load_suite,
    parse_and_score_candidate,
)
from alphaapollo.reasoning.verification.math.support import (
    FeedbackVerifierConfig,
    candidate_process_environment,
    candidate_runtime_seconds,
)

OPTIMIZER_FILENAME = "scheduler.py"
PROBLEM_FILENAME = "problem.json"
LAST_EVALUATION_FILENAME = "last_evaluation.json"

STARTER_OPTIMIZER = '''#!/usr/bin/env python3
"""Empty scaffold: the first Apollo agent call must implement the scheduler."""


def main() -> None:
    raise NotImplementedError("no initial solution; implement scheduler.py")


if __name__ == "__main__":
    main()
'''

WORKSPACE_README = """# Flexible job-shop scheduling workspace

AlphaApollo calls Codex ten times in this same directory. The first call starts
from an empty `scheduler.py`; later calls revise it using trusted held-out scores.

Each job has ten ordered operations and a release time. Every operation can run on several machines
with a different duration on each. Choose a machine and start time for every
operation. Operations in one job must stay in order, and one machine cannot run
two operations at once. The objective is the time when the final operation ends.

`problem.json` has one public case at 100, 300, and 1000 operations. The host runs
the scheduler on three unseen cases per scale, validates every assignment, and
retains the best makespan. `scheduler.py` reads the same object from stdin during
evaluation and may fall back to problem.json locally. Print exactly one object:

```json
{
  "algorithm":"description",
  "cases":[{
    "id":"case-id",
    "assignments":[{"job":0,"operation":0,"machine":2,"start":0}]
  }]
}
```

Return each operation exactly once. Times must be finite and non-negative. Keep
stdout reserved for JSON. Improve the general scheduling algorithm; do not cache
solutions for public cases.
"""


def _problem_payload(
    suite: ScheduleSuite, cases: tuple[ScheduleCase, ...], *, split: str
) -> dict[str, Any]:
    return {
        "task_id": suite.task_id,
        "split": split,
        "objective": "minimize makespan",
        "cases": [
            {
                "id": case.id,
                "operation_count": case.operation_count,
                "machine_count": case.machine_count,
                "jobs": [
                    {
                        "release_time": release_time,
                        "operations": [
                            {
                                "eligible": [
                                    {"machine": machine, "duration": duration}
                                    for machine, duration in operation.eligible
                                ]
                            }
                            for operation in job
                        ],
                    }
                    for job, release_time in zip(
                        generate_jobs(case), generate_release_times(case), strict=True
                    )
                ],
            }
            for case in cases
        ],
    }


def initialize_agent_workspace(suite: ScheduleSuite, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / OPTIMIZER_FILENAME).write_text(STARTER_OPTIMIZER, encoding="utf-8")
    (workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
    _write_json(
        workspace / PROBLEM_FILENAME,
        _problem_payload(suite, suite.training_cases, split="public training"),
    )


class JobShopFeedbackVerifier(Verifier):
    """Execute the current scheduler and return trusted held-out makespans."""

    def __init__(
        self,
        suite: ScheduleSuite,
        *,
        workspace: Path,
        algorithm_versions: Path,
        round_budget: int,
        timeout_s: float,
        evidence_path: Path | None = None,
    ) -> None:
        self._suite = suite
        self._workspace = workspace
        self._algorithm_versions = algorithm_versions
        self._algorithm_versions.mkdir(parents=True, exist_ok=False)
        self._round_budget = round_budget
        self._timeout_s = timeout_s
        self._evidence_path = evidence_path
        self._baselines = baseline_schedules(suite.evaluation_cases)
        self._best: dict[str, ScoredSchedule] = dict(self._baselines)
        self._rounds: list[ScheduleRound] = []
        self._previous_digest = hashlib.sha256(STARTER_OPTIMIZER.encode()).hexdigest()
        (self._algorithm_versions / "round-00-scaffold.py").write_text(
            STARTER_OPTIMIZER, encoding="utf-8"
        )

    @property
    def rounds(self) -> tuple[ScheduleRound, ...]:
        return tuple(self._rounds)

    def verify_batch(
        self, requests: list[VerificationRequest] | tuple[VerificationRequest, ...]
    ) -> list[VerificationResult]:
        if len(requests) > 1:
            raise ValueError("job-shop feedback requires concurrency one")
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "finish":
            if len(self._rounds) != self._round_budget:
                raise RuntimeError("job-shop finalizer received the wrong round count")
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
                feedback=f"Completed {len(self._rounds)} trusted scheduling evaluations.",
                details={"optimization_rounds": len(self._rounds)},
                trust_level=2,
                false_positive_risk=0.0,
            )
        if step_id != "evaluate" or len(self._rounds) >= self._round_budget:
            raise RuntimeError(f"unexpected job-shop verifier step {step_id!r}")
        round_ = self._evaluate_round(request, len(self._rounds) + 1)
        self._rounds.append(round_)
        aggregates = _aggregate(round_, self._suite, self._baselines)
        feedback = _feedback(round_, aggregates)
        _write_json(
            self._workspace / LAST_EVALUATION_FILENAME,
            {
                "iteration": round_.iteration,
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
            details={"iteration": round_.iteration, "error": round_.error},
            trust_level=2,
            false_positive_risk=0.0,
        )

    def _evaluate_round(self, request: VerificationRequest, iteration: int) -> ScheduleRound:
        started = time.perf_counter()
        digest = ""
        changed = False
        algorithm = "invalid scheduler output"
        error: str | None = None
        scored: dict[str, ScoredSchedule] | None = None
        try:
            source = (self._workspace / OPTIMIZER_FILENAME).read_text(encoding="utf-8")
            if not source.strip():
                raise ScheduleDataError("scheduler.py is empty")
            digest = hashlib.sha256(source.encode()).hexdigest()
            changed = digest != self._previous_digest
            self._previous_digest = digest
            (self._algorithm_versions / f"round-{iteration:02d}.py").write_text(
                source, encoding="utf-8"
            )
            evaluation_input = json.dumps(
                _problem_payload(
                    self._suite, self._suite.evaluation_cases, split="held-out evaluation"
                ),
                separators=(",", ":"),
                allow_nan=False,
            )
            with tempfile.TemporaryDirectory(prefix="apollo-jobshop-evaluation-") as directory:
                evaluation_workspace = Path(directory)
                (evaluation_workspace / OPTIMIZER_FILENAME).write_text(source, encoding="utf-8")
                completed = subprocess.run(
                    [sys.executable, OPTIMIZER_FILENAME],
                    cwd=evaluation_workspace,
                    input=evaluation_input,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=self._timeout_s,
                    env=candidate_process_environment(evaluation_workspace),
                )
            if completed.returncode != 0:
                raise ScheduleDataError(
                    f"scheduler exited with code {completed.returncode}: "
                    f"{completed.stderr.strip()[-1200:] or 'no stderr'}"
                )
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError as exc:
                raise ScheduleDataError(f"stdout is not one JSON object: {exc}") from exc
            algorithm, scored = parse_and_score_candidate(
                self._suite.evaluation_cases, payload, iteration=iteration
            )
        except subprocess.TimeoutExpired:
            error = f"scheduler exceeded the {self._timeout_s:.1f}s host timeout"
        except (OSError, UnicodeError, ScheduleDataError) as exc:
            error = str(exc)

        results: list[ScheduleCaseResult] = []
        for case in self._suite.evaluation_cases:
            candidate = None if scored is None else scored[case.id]
            if candidate is None:
                status = "invalid"
            else:
                status = candidate_status(candidate, self._best[case.id])
                if status == "improved":
                    self._best[case.id] = candidate
            results.append(ScheduleCaseResult(case.id, status, candidate, self._best[case.id]))
        return ScheduleRound(
            iteration=iteration,
            agent_summary=request.candidate.strip()[:2000],
            algorithm=algorithm,
            algorithm_sha256=digest,
            code_changed=changed,
            agent_seconds=candidate_runtime_seconds(request),
            evaluation_seconds=time.perf_counter() - started,
            cases=tuple(results),
            error=error,
        )


def _aggregate(
    round_: ScheduleRound,
    suite: ScheduleSuite,
    baselines: dict[str, ScoredSchedule],
) -> list[dict[str, Any]]:
    by_id = {result.case_id: result for result in round_.cases}
    values: list[dict[str, Any]] = []
    for count in sorted({case.operation_count for case in suite.evaluation_cases}):
        cases = tuple(case for case in suite.evaluation_cases if case.operation_count == count)
        results = tuple(by_id[case.id] for case in cases)
        candidates = tuple(result.candidate for result in results if result.candidate is not None)
        raw_normalized = (
            math.fsum(
                candidate.makespan / baselines[result.case_id].makespan
                for candidate, result in zip(candidates, results, strict=True)
            )
            / len(results)
            if len(candidates) == len(results)
            else None
        )
        best_normalized = math.fsum(
            result.best.makespan / baselines[result.case_id].makespan for result in results
        ) / len(results)
        values.append(
            {
                "operation_count": count,
                "case_count": len(cases),
                "raw_normalized_makespan": raw_normalized,
                "best_normalized_makespan": best_normalized,
                "raw_improvement_percent": (
                    None if raw_normalized is None else (1.0 - raw_normalized) * 100.0
                ),
                "best_improvement_percent": (1.0 - best_normalized) * 100.0,
                "statuses": {
                    status: sum(result.status == status for result in results)
                    for status in ("improved", "matched-best", "regressed", "invalid")
                },
            }
        )
    return values


def _feedback(round_: ScheduleRound, aggregates: list[dict[str, Any]]) -> str:
    lines = [
        f"Verifier feedback for scheduling round {round_.iteration}:",
        f"scheduler.py changed: {'yes' if round_.code_changed else 'no'}.",
    ]
    if round_.error:
        lines.append(f"INVALID CANDIDATE: {round_.error}")
    for value in aggregates:
        raw = value["raw_improvement_percent"]
        if raw is None:
            lines.append(
                f"- {value['operation_count']} operations: invalid; retained best improvement "
                f"{value['best_improvement_percent']:.2f}%."
            )
        else:
            statuses = value["statuses"]
            lines.append(
                f"- {value['operation_count']} operations x {value['case_count']}: raw mean "
                f"makespan improvement {raw:.2f}%; retained best "
                f"{value['best_improvement_percent']:.2f}%; statuses "
                f"{statuses['improved']} improved / {statuses['matched-best']} matched / "
                f"{statuses['regressed']} regressed."
            )
    lines.append(
        "Use these held-out measurements and the existing scheduler.py for one concrete "
        "algorithm revision. Keep the output feasible and general."
    )
    return "\n".join(lines)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def create_verifier(config: dict[str, Any]) -> JobShopFeedbackVerifier:
    """Build one fresh stateful Verifier from a registered custom resource."""

    settings = FeedbackVerifierConfig.from_mapping(config)
    suite = load_suite(settings.suite)
    initialize_agent_workspace(suite, settings.workspace)
    return JobShopFeedbackVerifier(
        suite,
        workspace=settings.workspace,
        algorithm_versions=settings.algorithm_versions,
        round_budget=settings.round_budget,
        timeout_s=settings.timeout_s,
        evidence_path=settings.evidence_path,
    )
