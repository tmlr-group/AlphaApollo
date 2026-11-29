"""Task-owned scoring and retention for Agent-generated MATLAB candidates."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.domains.math.verification.support import (
    FeedbackVerifierConfig,
    candidate_runtime_seconds,
)
from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from examples.math.matlab_topology.engine import MATLAB_RESOURCE_ROOT, MatlabTopologyEvaluator
from examples.math.matlab_topology.problem import (
    MatlabTopologyDataError,
    MatlabTopologySuite,
    baseline_state,
    load_suite,
    parse_strategy,
    public_problem,
    validate_candidate_state,
)

STRATEGY_FILENAME = "strategy.json"
CANDIDATE_FILENAME = "candidate.json"
INCUMBENT_FILENAME = "incumbent.json"
PROBLEM_FILENAME = "problem.json"
EXPERIMENT_HISTORY_FILENAME = "experiment_history.json"
LAST_EVALUATION_FILENAME = "last_evaluation.json"

STARTER_STRATEGY = "{}\n"
EMPTY_CANDIDATE = {"status": "not_generated"}

WORKSPACE_README = """# MATLAB topology-optimization workspace

AlphaApollo calls the Agent eight times in this same directory. This task grants
the generic `matlab_execute(code, timeout?)` tool. MATLAB is not called by the
Verifier to generate a candidate: you must use that tool yourself each round.

For each invocation:

1. Read `problem.json`, `incumbent.json`, and `experiment_history.json`.
2. Replace `strategy.json` with exactly one bounded strategy object.
3. Call `matlab_execute` with this MATLAB code (a timeout up to 300 seconds is allowed):

   ```matlab
   addpath('matlab');
   alphaapollo_topology_propose( ...
       'incumbent.json', 'strategy.json', 'candidate.json');
   ```

4. Confirm MATLAB reports that it wrote the complete candidate, then summarize
   the hypothesis. Do not fabricate or hand-write `candidate.json`.

`strategy.json` must contain exactly:

```json
{
  "algorithm": "short evidence-backed hypothesis",
  "strategy": "redistribute",
  "penalization": 3.0,
  "filter_radius": 1.8,
  "move_limit": 0.2,
  "projection_beta": 0.0
}
```

Allowed values and bounds are in `problem.json`. The task-owned MATLAB files
under `matlab/` may be inspected, but the trusted Verifier independently
recomputes every candidate's metrics with its packaged copy before retention.
Do not edit `problem.json`, `incumbent.json`, `experiment_history.json`, or
`last_evaluation.json`.
"""


class TopologyEvaluator(Protocol):
    def evaluate(self, candidate: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]: ...

    def close(self) -> None: ...


def initialize_agent_workspace(
    suite: MatlabTopologySuite,
    workspace: Path,
    *,
    baseline: Mapping[str, Any],
) -> None:
    """Create the public task workspace and copy task-owned MATLAB functions."""

    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / "matlab").mkdir()
    for source in sorted(MATLAB_RESOURCE_ROOT.glob("*.m")):
        shutil.copy2(source, workspace / "matlab" / source.name)
    (workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
    (workspace / STRATEGY_FILENAME).write_text(STARTER_STRATEGY, encoding="utf-8")
    _write_json(workspace / CANDIDATE_FILENAME, EMPTY_CANDIDATE)
    _write_json(workspace / INCUMBENT_FILENAME, baseline)
    _write_json(workspace / PROBLEM_FILENAME, public_problem(suite))
    _write_json(workspace / EXPERIMENT_HISTORY_FILENAME, {"rounds": []})


class MatlabTopologyVerifier(Verifier):
    """Score complete Agent-produced density fields and retain the trusted best."""

    def __init__(
        self,
        suite: MatlabTopologySuite,
        *,
        workspace: Path,
        algorithm_versions: Path,
        round_budget: int,
        evaluator: TopologyEvaluator,
        baseline: Mapping[str, Any],
        evidence_path: Path | None = None,
    ) -> None:
        self._suite = suite
        self._workspace = workspace
        self._algorithm_versions = algorithm_versions
        self._algorithm_versions.mkdir(parents=True, exist_ok=False)
        self._round_budget = round_budget
        self._evaluator = evaluator
        self._evidence_path = evidence_path
        self._baseline = deepcopy(dict(baseline))
        self._incumbent = deepcopy(dict(baseline))
        self._engine = dict(self._baseline["engine"])
        self._rounds: list[dict[str, Any]] = []
        self._history_payload: dict[str, Any] = {"rounds": []}
        self._previous_strategy_digest = hashlib.sha256(STARTER_STRATEGY.encode()).hexdigest()
        self._closed = False
        _write_json(self._algorithm_versions / "round-00-baseline.json", self._baseline)
        (self._algorithm_versions / "round-00-scaffold.json").write_text(
            STARTER_STRATEGY, encoding="utf-8"
        )

    @property
    def rounds(self) -> tuple[dict[str, Any], ...]:
        return tuple(deepcopy(self._rounds))

    def verify_batch(
        self, requests: list[VerificationRequest] | tuple[VerificationRequest, ...]
    ) -> list[VerificationResult]:
        if len(requests) > 1:
            raise ValueError("MATLAB topology feedback requires concurrency one")
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "finish":
            return self._finish(request)
        if step_id != "evaluate" or len(self._rounds) >= self._round_budget:
            raise RuntimeError(f"unexpected MATLAB topology verifier step {step_id!r}")
        record = self._evaluate_round(request, len(self._rounds) + 1)
        self._rounds.append(record)
        feedback = self._feedback(record)
        history_record = {
            key: deepcopy(value)
            for key, value in record.items()
            if key
            not in {
                "agent_summary",
                "agent_seconds",
                "evaluation_seconds",
                "candidate_snapshot",
                "retained_snapshot",
            }
        }
        history_record["trusted_feedback"] = feedback
        self._history_payload["rounds"].append(history_record)
        _write_json(self._workspace / EXPERIMENT_HISTORY_FILENAME, self._history_payload)
        _write_json(self._workspace / LAST_EVALUATION_FILENAME, history_record)
        _write_json(self._workspace / INCUMBENT_FILENAME, self._incumbent)
        _write_json(self._workspace / CANDIDATE_FILENAME, EMPTY_CANDIDATE)
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass" if record["error"] is None else "fail",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details={"iteration": record["iteration"], "status": record["status"]},
            trust_level=2,
            false_positive_risk=0.0,
        )

    def _evaluate_round(self, request: VerificationRequest, iteration: int) -> dict[str, Any]:
        started = time.perf_counter()
        strategy_digest = ""
        candidate_digest = ""
        changed = False
        strategy: dict[str, Any] | None = None
        candidate_metrics: dict[str, Any] | None = None
        candidate_snapshot: dict[str, Any] | None = None
        status = "invalid"
        error: str | None = None
        try:
            self._assert_trusted_workspace()
            strategy_source = (self._workspace / STRATEGY_FILENAME).read_text(encoding="utf-8")
            strategy_digest = hashlib.sha256(strategy_source.encode()).hexdigest()
            changed = strategy_digest != self._previous_strategy_digest
            self._previous_strategy_digest = strategy_digest
            (self._algorithm_versions / f"round-{iteration:02d}-strategy.json").write_text(
                strategy_source, encoding="utf-8"
            )
            try:
                strategy = parse_strategy(json.loads(strategy_source))
            except json.JSONDecodeError as exc:
                raise MatlabTopologyDataError(
                    f"strategy.json is not one JSON object: {exc}"
                ) from exc

            candidate_path = self._workspace / CANDIDATE_FILENAME
            candidate_source = candidate_path.read_text(encoding="utf-8")
            candidate_digest = hashlib.sha256(candidate_source.encode()).hexdigest()
            try:
                raw_candidate = json.loads(candidate_source)
            except json.JSONDecodeError as exc:
                raise MatlabTopologyDataError(
                    f"candidate.json is not one JSON object: {exc}"
                ) from exc
            action = {key: value for key, value in strategy.items() if key != "algorithm"}
            candidate_snapshot = validate_candidate_state(
                raw_candidate,
                self._suite,
                expected_iteration=iteration,
                expected_action=action,
            )
            metrics, engine = self._evaluator.evaluate(candidate_snapshot)
            if engine != self._engine:
                raise MatlabTopologyDataError("MATLAB scorer identity changed during the run")
            candidate_snapshot["metrics"] = metrics
            candidate_snapshot["engine"] = dict(engine)
            candidate_metrics = dict(metrics)
            _write_json(
                self._algorithm_versions / f"round-{iteration:02d}-candidate.json",
                candidate_snapshot,
            )
            if metrics["compliance"] < self._incumbent["metrics"]["compliance"]:
                self._incumbent = deepcopy(candidate_snapshot)
                status = "improved"
            else:
                status = "regressed"
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            error = str(exc)
        return {
            "iteration": iteration,
            "agent_summary": request.candidate.strip()[:2000],
            "strategy_sha256": strategy_digest,
            "candidate_sha256": candidate_digest,
            "code_changed": changed,
            "strategy": strategy,
            "status": status,
            "candidate_metrics": candidate_metrics,
            "candidate_snapshot": candidate_snapshot,
            "retained_metrics": dict(self._incumbent["metrics"]),
            "retained_snapshot": deepcopy(self._incumbent),
            "agent_seconds": candidate_runtime_seconds(request),
            "evaluation_seconds": time.perf_counter() - started,
            "error": error,
        }

    def _assert_trusted_workspace(self) -> None:
        expected = {
            PROBLEM_FILENAME: public_problem(self._suite),
            INCUMBENT_FILENAME: self._incumbent,
            EXPERIMENT_HISTORY_FILENAME: self._history_payload,
        }
        for filename, value in expected.items():
            try:
                actual = json.loads((self._workspace / filename).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise MatlabTopologyDataError(f"trusted {filename} is unreadable: {exc}") from exc
            if actual != value:
                raise MatlabTopologyDataError(f"trusted {filename} was modified")

    @staticmethod
    def _feedback(record: Mapping[str, Any]) -> str:
        if record["error"]:
            return (
                f"MATLAB round {record['iteration']} failed: {record['error']}. The retained "
                "incumbent was restored. Revise strategy.json and call matlab_execute again."
            )
        return (
            f"MATLAB round {record['iteration']} status {record['status']}. Trusted candidate "
            f"metrics: {json.dumps(record['candidate_metrics'], sort_keys=True)}. Retained "
            f"metrics: {json.dumps(record['retained_metrics'], sort_keys=True)}. Use the full "
            "history for a different bounded strategy and call matlab_execute for the next "
            "complete candidate."
        )

    def _finish(self, request: VerificationRequest) -> VerificationResult:
        if len(self._rounds) != self._round_budget:
            raise RuntimeError("MATLAB finalizer received the wrong round count")
        if self._evidence_path is not None:
            _write_json(
                self._evidence_path,
                {
                    "schema_version": 2,
                    "source": "alphaapollo_math_workflow",
                    "task_id": self._suite.task_id,
                    "tool": "MATLAB Engine",
                    "problem": self._suite.problem,
                    "engine": self._engine,
                    "baseline": self._baseline,
                    "retained_best": self._incumbent,
                    "rounds": self._rounds,
                    "run": {},
                },
            )
        self.close()
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=f"Completed {len(self._rounds)} trusted MATLAB candidate evaluations.",
            details={"optimization_rounds": len(self._rounds)},
            trust_level=2,
            false_positive_risk=0.0,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._evaluator.close()
        self._closed = True


def create_verifier(config: dict[str, Any]) -> MatlabTopologyVerifier:
    """Build a fresh task Verifier and a trusted uniform MATLAB baseline."""

    settings = FeedbackVerifierConfig.from_mapping(config)
    suite = load_suite(settings.suite)
    artifact_root = (
        settings.evidence_path.parent
        if settings.evidence_path is not None
        else settings.algorithm_versions.parent
    ) / "matlab-verifier"
    evaluator = MatlabTopologyEvaluator(artifact_root, timeout_s=settings.timeout_s)
    try:
        baseline = validate_candidate_state(
            baseline_state(suite), suite, expected_iteration=0, expected_action={}
        )
        metrics, engine = evaluator.evaluate(baseline)
        baseline["metrics"] = metrics
        baseline["engine"] = engine
        initialize_agent_workspace(suite, settings.workspace, baseline=baseline)
        return MatlabTopologyVerifier(
            suite,
            workspace=settings.workspace,
            algorithm_versions=settings.algorithm_versions,
            round_budget=settings.round_budget,
            evaluator=evaluator,
            baseline=baseline,
            evidence_path=settings.evidence_path,
        )
    except BaseException:
        evaluator.close()
        raise


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


__all__ = [
    "CANDIDATE_FILENAME",
    "INCUMBENT_FILENAME",
    "MatlabTopologyVerifier",
    "STARTER_STRATEGY",
    "STRATEGY_FILENAME",
    "WORKSPACE_README",
    "create_verifier",
    "initialize_agent_workspace",
]
