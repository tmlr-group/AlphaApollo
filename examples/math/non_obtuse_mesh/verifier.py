"""Persistent agent workspace and deterministic feedback for mesh repair."""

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
from examples.math.non_obtuse_mesh.problem import (
    MeshCase,
    MeshCaseResult,
    MeshDataError,
    MeshRound,
    MeshSuite,
    ScoredMesh,
    baseline_meshes,
    candidate_status,
    demo_payload,
    generate_geometry,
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
EXPERIMENT_HISTORY_FILENAME = "experiment_history.json"
EXPERIMENT_HISTORY_SCHEMA_VERSION = 1
OBJECTIVE = "first minimize obtuse triangles; at zero, minimize added points"

STARTER_OPTIMIZER = '''#!/usr/bin/env python3
"""Empty scaffold: the first Apollo agent call must implement the solver."""


def main() -> None:
    raise NotImplementedError("no initial solution; implement optimizer.py")


if __name__ == "__main__":
    main()
'''

WORKSPACE_README = """# Non-obtuse mesh optimization workspace

AlphaApollo calls Codex twelve times in this same directory. The first call starts
from an empty scaffold. Later calls revise the same `optimizer.py`. Before every
revision, the host injects the complete trusted record of all earlier attempts,
not only the latest score.

The task is simple to state: add as few points as possible to each damaged mesh
so its Delaunay triangulation has no angle above 90 degrees. `problem.json` has
one public case at each scale. The host evaluates three unseen cases per scale,
rebuilds every triangulation with SciPy, measures every angle, and retains the
best result. A result with fewer obtuse triangles wins; once there are none,
fewer added points wins.

There is no candidate set or coordinate answer in the public problem. Choose every
new point's coordinates inside the original convex hull. Each instance comes from a
differently warped and locally irregular triangular mesh with randomly selected
interior nodes removed, including adjacent nodes that form larger damaged patches.
The removed coordinates are not present in the public problem. The host
keeps a private feasibility certificate solely to reject unsolvable instances.
The `output_point_limit` is only a runtime safeguard; it is not a point budget or
target. Build one general geometric algorithm and use later rounds to change it
from held-out measurements.

Keep the optimizer scalable: target roughly ten seconds for one 1000-point case.
Use bounded, vectorized passes rather than exhaustive one-point-at-a-time search.

`optimizer.py` must read the problem object from stdin (falling back to
`problem.json` for local work) and print exactly one JSON object:

```json
{"algorithm":"description","cases":[{"id":"case-id","added_points":[[0.2,0.3]]}]}
```

Return every requested id once. Added points may use any finite coordinates
inside `domain_polygon` and must stay under the runtime safeguard. SciPy and
NumPy are available. Keep stdout reserved for JSON. Improve the general
placement algorithm; do not cache answers for the visible cases.

`experiment_history.json` is the Verifier-owned experiment ledger. It records
every attempted algorithm, its summary, held-out scores, and trusted feedback.
Read the whole ledger before changing `optimizer.py`: identify the best approach,
the latest result, and strategies that already failed or repeated. Never edit the
ledger. `last_evaluation.json` is only a convenient view of its newest record.
"""


def _problem_payload(
    suite: MeshSuite, cases: tuple[MeshCase, ...], *, split: str
) -> dict[str, Any]:
    return {
        "task_id": suite.task_id,
        "split": split,
        "objective": OBJECTIVE,
        "cases": [
            {
                "id": case.id,
                "point_count": case.point_count,
                "output_point_limit": case.output_point_limit,
                "fixed_points": [list(point) for point in generate_geometry(case).fixed_points],
                "domain_polygon": [list(point) for point in generate_geometry(case).domain_polygon],
            }
            for case in cases
        ],
    }


def initialize_agent_workspace(suite: MeshSuite, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / OPTIMIZER_FILENAME).write_text(STARTER_OPTIMIZER, encoding="utf-8")
    (workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
    _write_json(
        workspace / PROBLEM_FILENAME,
        _problem_payload(suite, suite.training_cases, split="public training"),
    )
    _write_json(
        workspace / EXPERIMENT_HISTORY_FILENAME,
        _initial_experiment_history(suite),
    )


def _initial_experiment_history(suite: MeshSuite) -> dict[str, Any]:
    return {
        "schema_version": EXPERIMENT_HISTORY_SCHEMA_VERSION,
        "task_id": suite.task_id,
        "objective": OBJECTIVE,
        "rounds": [],
    }


def _assert_experiment_history_unchanged(path: Path, expected: dict[str, Any]) -> None:
    try:
        actual = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise MeshDataError(f"{EXPERIMENT_HISTORY_FILENAME} was deleted") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MeshDataError(f"{EXPERIMENT_HISTORY_FILENAME} is unreadable: {exc}") from exc
    if actual != expected:
        raise MeshDataError(f"{EXPERIMENT_HISTORY_FILENAME} was modified; it is Verifier-owned")


class MeshFeedbackVerifier(Verifier):
    """Execute the current point-placement algorithm and return trusted feedback."""

    def __init__(
        self,
        suite: MeshSuite,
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
        self._baselines = baseline_meshes(suite.evaluation_cases)
        self._best: dict[str, ScoredMesh] = dict(self._baselines)
        self._rounds: list[MeshRound] = []
        self._experiment_history = _initial_experiment_history(suite)
        _assert_experiment_history_unchanged(
            self._workspace / EXPERIMENT_HISTORY_FILENAME,
            self._experiment_history,
        )
        self._previous_digest = hashlib.sha256(STARTER_OPTIMIZER.encode()).hexdigest()
        (self._algorithm_versions / "round-00-scaffold.py").write_text(
            STARTER_OPTIMIZER, encoding="utf-8"
        )

    @property
    def rounds(self) -> tuple[MeshRound, ...]:
        return tuple(self._rounds)

    @property
    def experiment_history_rounds(self) -> int:
        return len(self._experiment_history["rounds"])

    def verify_batch(
        self, requests: list[VerificationRequest] | tuple[VerificationRequest, ...]
    ) -> list[VerificationResult]:
        if len(requests) > 1:
            raise ValueError("mesh feedback requires concurrency one")
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "finish":
            if len(self._rounds) != self._round_budget:
                raise RuntimeError("mesh finalizer received the wrong round count")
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
                feedback=f"Completed {len(self._rounds)} trusted mesh evaluations.",
                details={"optimization_rounds": len(self._rounds)},
                trust_level=2,
                false_positive_risk=0.0,
            )
        if step_id != "evaluate" or len(self._rounds) >= self._round_budget:
            raise RuntimeError(f"unexpected mesh verifier step {step_id!r}")
        round_ = self._evaluate_round(request, len(self._rounds) + 1)
        self._rounds.append(round_)
        aggregates = _aggregate(round_, self._suite, self._baselines)
        repeated_from_round = _repeated_algorithm_origin(round_, self._rounds[:-1])
        strategy_family = _strategy_family(round_)
        strategy_exit_required = _strategy_exit_required(self._rounds)
        round_feedback = _feedback(
            round_,
            aggregates,
            history=self._rounds,
            repeated_from_round=repeated_from_round,
        )
        self._experiment_history["rounds"].append(
            _experiment_record(
                round_,
                aggregates,
                feedback=round_feedback,
                repeated_from_round=repeated_from_round,
                strategy_family=strategy_family,
                strategy_exit_required=strategy_exit_required,
            )
        )
        _write_json(
            self._workspace / EXPERIMENT_HISTORY_FILENAME,
            self._experiment_history,
        )
        feedback = _feedback_with_experiment_memory(
            round_feedback,
            self._experiment_history,
        )
        _write_json(
            self._workspace / LAST_EVALUATION_FILENAME,
            {
                "iteration": round_.iteration,
                "valid": round_.error is None,
                "error": round_.error,
                "feedback": feedback,
                "scales": aggregates,
                "experiment_history_file": EXPERIMENT_HISTORY_FILENAME,
                "history_rounds": self.experiment_history_rounds,
                "strategy_family": strategy_family,
                "strategy_exit_required": strategy_exit_required,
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

    def _evaluate_round(self, request: VerificationRequest, iteration: int) -> MeshRound:
        started = time.perf_counter()
        digest = ""
        changed = False
        algorithm = "invalid optimizer output"
        error: str | None = None
        scored: dict[str, ScoredMesh] | None = None
        try:
            _assert_experiment_history_unchanged(
                self._workspace / EXPERIMENT_HISTORY_FILENAME,
                self._experiment_history,
            )
            source = (self._workspace / OPTIMIZER_FILENAME).read_text(encoding="utf-8")
            if not source.strip():
                raise MeshDataError("optimizer.py is empty")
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
            with tempfile.TemporaryDirectory(prefix="apollo-mesh-evaluation-") as directory:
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
                raise MeshDataError(
                    f"optimizer exited with code {completed.returncode}: "
                    f"{completed.stderr.strip()[-1200:] or 'no stderr'}"
                )
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError as exc:
                raise MeshDataError(f"stdout is not one JSON object: {exc}") from exc
            algorithm, scored = parse_and_score_candidate(
                self._suite.evaluation_cases, payload, iteration=iteration
            )
        except subprocess.TimeoutExpired:
            error = f"optimizer exceeded the {self._timeout_s:.1f}s host timeout"
        except (OSError, UnicodeError, MeshDataError) as exc:
            error = str(exc)

        results: list[MeshCaseResult] = []
        for case in self._suite.evaluation_cases:
            candidate = None if scored is None else scored[case.id]
            if candidate is None:
                status = "invalid"
            else:
                status = candidate_status(candidate, self._best[case.id])
                if status == "improved":
                    self._best[case.id] = candidate
            results.append(MeshCaseResult(case.id, status, candidate, self._best[case.id]))
        return MeshRound(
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
    round_: MeshRound, suite: MeshSuite, baselines: dict[str, ScoredMesh]
) -> list[dict[str, Any]]:
    by_id = {result.case_id: result for result in round_.cases}
    values: list[dict[str, Any]] = []
    for count in sorted({case.point_count for case in suite.evaluation_cases}):
        cases = tuple(case for case in suite.evaluation_cases if case.point_count == count)
        results = tuple(by_id[case.id] for case in cases)
        candidates = tuple(result.candidate for result in results if result.candidate is not None)
        values.append(
            {
                "point_count": count,
                "case_count": len(cases),
                "raw_mean_obtuse": (
                    math.fsum(candidate.obtuse_count for candidate in candidates) / len(candidates)
                    if len(candidates) == len(results)
                    else None
                ),
                "best_mean_obtuse": math.fsum(result.best.obtuse_count for result in results)
                / len(results),
                "baseline_mean_obtuse": math.fsum(baselines[case.id].obtuse_count for case in cases)
                / len(cases),
                "raw_mean_added": (
                    math.fsum(len(candidate.added_points) for candidate in candidates)
                    / len(candidates)
                    if len(candidates) == len(results)
                    else None
                ),
                "raw_mean_angle_excess": (
                    math.fsum(candidate.angle_excess for candidate in candidates) / len(candidates)
                    if len(candidates) == len(results)
                    else None
                ),
                "best_mean_added": math.fsum(len(result.best.added_points) for result in results)
                / len(results),
                "feasible_count": sum(
                    candidate is not None and candidate.obtuse_count == 0
                    for candidate in (result.candidate for result in results)
                ),
                "best_max_angle": max(result.best.max_angle for result in results),
                "statuses": {
                    status: sum(result.status == status for result in results)
                    for status in ("improved", "matched-best", "regressed", "invalid")
                },
            }
        )
    return values


def _feedback(
    round_: MeshRound,
    aggregates: list[dict[str, Any]],
    *,
    history: list[MeshRound],
    repeated_from_round: int | None = None,
) -> str:
    lines = [
        f"Verifier feedback for optimization round {round_.iteration}:",
        f"optimizer.py changed: {'yes' if round_.code_changed else 'no'}.",
    ]
    if round_.error:
        lines.append(f"INVALID CANDIDATE: {round_.error}")
    if repeated_from_round is not None:
        lines.append(
            "EXACT REPEAT: optimizer.py is byte-for-byte identical to round "
            f"{repeated_from_round}. Choose a materially different experiment."
        )
    for value in aggregates:
        raw = value["raw_mean_obtuse"]
        if raw is None:
            lines.append(
                f"- {value['point_count']} fixed points: invalid; retained best mean "
                f"{value['best_mean_obtuse']:.2f} obtuse triangles."
            )
        else:
            statuses = value["statuses"]
            lines.append(
                f"- {value['point_count']} fixed points x {value['case_count']}: raw mean "
                f"{raw:.2f} obtuse triangles using {value['raw_mean_added']:.1f} added points; "
                f"angle excess {value['raw_mean_angle_excess']:.2f}; feasible on "
                f"{value['feasible_count']}/{value['case_count']} cases; retained best "
                f"{value['best_mean_obtuse']:.2f} obtuse with "
                f"{value['best_mean_added']:.1f} added points; worst retained max angle "
                f"{value['best_max_angle']:.2f} degrees; statuses "
                f"{statuses['improved']} improved / {statuses['matched-best']} matched / "
                f"{statuses['regressed']} regressed."
            )
    if _needs_structure_hint(history):
        lines.append(
            "PLATEAU DIAGNOSIS: retained progress is below 5% over two evaluations. "
            "The damaged inputs are subsets of warped triangular "
            "scaffolds, and adjacent removals create patches that local obtuse-triangle "
            "refinement cannot recover. Switch strategy: estimate global lattice rows "
            "and local spacing from the fixed points, infer missing scaffold sites "
            "including multi-node gaps, then validate the reconstructed additions with "
            "Delaunay geometry. This hint contains no held-out coordinates."
        )
    if _strategy_exit_required(history):
        lines.append(
            f"MANDATORY STRATEGY EXIT: the {_strategy_family(round_)!r} family has "
            "used three consecutive experiments without 5% retained improvement. "
            "The next revision must not tune, extend, combine, partition, or roll back "
            "this family. Replace it with whole-row reconstruction independent of "
            "existing Delaunay cavity edges: cluster fixed points into complete warped "
            "scaffold rows, sort each row, infer integer missing sites from row-local "
            "horizontal pitch, and validate the reconstructed rows geometrically."
        )
    lines.append(
        "Use the measurements and existing optimizer.py for one concrete algorithm change. "
        "Improve held-out behavior; do not cache public coordinates."
    )
    return "\n".join(lines)


def _repeated_algorithm_origin(round_: MeshRound, history: list[MeshRound]) -> int | None:
    if not round_.algorithm_sha256:
        return None
    for previous in reversed(history):
        if previous.algorithm_sha256 == round_.algorithm_sha256:
            return previous.iteration
    return None


def _strategy_family(round_: MeshRound) -> str:
    description = round_.algorithm.casefold()
    if "row" in description and any(
        word in description for word in ("cluster", "reconstruct", "fitting")
    ):
        return "global-row-reconstruction"
    if any(word in description for word in ("lattice", "gap", "parallelogram")):
        return "local-lattice-gap-repair"
    if any(word in description for word in ("midpoint", "bisection", "longest-edge")):
        return "local-edge-refinement"
    return "other"


def _strategy_exit_required(history: list[MeshRound]) -> bool:
    if len(history) < 3:
        return False
    recent = history[-3:]
    if len({_strategy_family(round_) for round_ in recent}) != 1:
        return False
    earlier = math.fsum(result.best.obtuse_count for result in recent[0].cases)
    current = math.fsum(result.best.obtuse_count for result in recent[-1].cases)
    if current == 0:
        return False
    return earlier <= 0 or (earlier - current) / earlier < 0.05


def _experiment_record(
    round_: MeshRound,
    aggregates: list[dict[str, Any]],
    *,
    feedback: str,
    repeated_from_round: int | None,
    strategy_family: str | None = None,
    strategy_exit_required: bool = False,
) -> dict[str, Any]:
    statuses = {
        status: sum(result.status == status for result in round_.cases)
        for status in ("improved", "matched-best", "regressed", "invalid")
    }
    if round_.error is not None:
        outcome = "invalid"
    elif statuses["improved"] and statuses["regressed"]:
        outcome = "mixed"
    elif statuses["improved"]:
        outcome = "improved"
    elif statuses["regressed"]:
        outcome = "regressed"
    else:
        outcome = "matched-best"
    return {
        "iteration": round_.iteration,
        "agent_summary": round_.agent_summary,
        "algorithm": round_.algorithm,
        "algorithm_sha256": round_.algorithm_sha256,
        "code_changed_from_previous_round": round_.code_changed,
        "repeated_algorithm_from_round": repeated_from_round,
        "strategy_family": strategy_family or _strategy_family(round_),
        "strategy_exit_required_next_round": strategy_exit_required,
        "outcome": outcome,
        "valid": round_.error is None,
        "error": round_.error,
        "case_status_counts": statuses,
        "scales": aggregates,
        "trusted_feedback": feedback,
    }


def _feedback_with_experiment_memory(
    round_feedback: str,
    experiment_history: dict[str, Any],
) -> str:
    encoded_history = json.dumps(
        experiment_history,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return (
        f"{round_feedback}\n\n"
        "COMPLETE EXPERIMENT MEMORY (trusted, all completed rounds):\n"
        f"{encoded_history}\n\n"
        "Before editing, compare this full history: preserve what produced the best "
        "held-out result, avoid already failed or repeated strategies, and state the "
        "evidence-backed hypothesis for this one new revision. A MANDATORY STRATEGY "
        "EXIT in the latest trusted feedback is a constraint, not a suggestion."
    )


def _needs_structure_hint(history: list[MeshRound]) -> bool:
    """Escalate after a hard plateau or less than 5% gain over two rounds."""

    if len(history) < 2:
        return False
    current = math.fsum(result.best.obtuse_count for result in history[-1].cases)
    if current == 0:
        return False
    if all(
        not any(result.status == "improved" for result in round_.cases) for round_ in history[-2:]
    ):
        return True
    if len(history) < 3:
        return False
    earlier = math.fsum(result.best.obtuse_count for result in history[-3].cases)
    return earlier > 0 and (earlier - current) / earlier < 0.05


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def create_verifier(config: dict[str, Any]) -> MeshFeedbackVerifier:
    """Build one fresh stateful Verifier from a registered custom resource."""

    settings = FeedbackVerifierConfig.from_mapping(config)
    suite = load_suite(settings.suite)
    initialize_agent_workspace(suite, settings.workspace)
    return MeshFeedbackVerifier(
        suite,
        workspace=settings.workspace,
        algorithm_versions=settings.algorithm_versions,
        round_budget=settings.round_budget,
        timeout_s=settings.timeout_s,
        evidence_path=settings.evidence_path,
    )
