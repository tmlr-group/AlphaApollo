"""Trusted replay, scoring, and best-so-far retention for knot simplification."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.tools.math import KnotState, ReginaProcessClient
from alphaapollo.common.execution.tools.math.regina import ReginaProcessError
from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from examples.math.knot_simplification.problem import (
    KnotSubmissionError,
    KnotTask,
    ReginaReplayClient,
    inspect_state,
    load_task,
    parse_submission,
    replay_submission,
    submission_template,
    task_payload,
    write_json,
)
from alphaapollo.reasoning.verification.math.support import (
    FeedbackVerifierConfig,
    candidate_runtime_seconds,
)

CANDIDATE_FILENAME = "candidate.json"
INCUMBENT_FILENAME = "incumbent.json"
LAST_EVALUATION_FILENAME = "last_evaluation.json"
TASK_FILENAME = "task.json"

WORKSPACE_README = """# Regina knot-simplification verifier workspace

The trusted current state is in `incumbent.json`; task bounds are in `task.json`.
`candidate.json` is a normalized audit copy of the latest submission template,
and `last_evaluation.json` records the trusted decision. The Agent receives state
through the Workflow prompt and returns submission JSON as its final response;
it cannot directly edit these Verifier-owned files. The trusted Verifier replays
the certificate and alone decides whether to retain the candidate.
"""


class KnotFeedbackVerifier(Verifier):
    """Replay Agent submissions and retain only trusted crossing-count improvements."""

    def __init__(
        self,
        task: KnotTask,
        *,
        workspace: Path,
        submission_versions: Path,
        round_budget: int,
        timeout_s: float,
        evidence_path: Path | None = None,
        client: ReginaReplayClient | None = None,
    ) -> None:
        self._task = task
        self._workspace = workspace
        self._submission_versions = submission_versions
        self._round_budget = round_budget
        self._timeout_s = timeout_s
        self._evidence_path = evidence_path
        self._client = client or ReginaProcessClient()
        self._best = task.initial_state
        best_diagnostics, regina_version = inspect_state(
            self._best,
            client=self._client,
            timeout_s=self._timeout_s,
        )
        self._best_solution = _state_solution(
            self._best,
            diagnostics=best_diagnostics,
            moves=(),
            trace=(_trace_item(self._best, best_diagnostics, move=None),),
            peak_crossings=self._best.crossing_count,
            regina_version=regina_version,
        )
        self._initial_solution = self._best_solution
        self._rounds: list[dict[str, Any]] = []
        self._previous_submission_sha256: str | None = None
        self._submission_versions.mkdir(parents=True, exist_ok=False)
        initialize_agent_workspace(task, workspace)
        write_json(
            self._submission_versions / "round-00-scaffold.json",
            submission_template(task, self._best),
        )

    @property
    def best(self) -> KnotState:
        return self._best

    @property
    def rounds(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._rounds)

    def verify_batch(
        self, requests: list[VerificationRequest] | tuple[VerificationRequest, ...]
    ) -> list[VerificationResult]:
        if len(requests) > 1:
            raise ValueError("knot feedback requires concurrency one")
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "finish":
            if len(self._rounds) != self._round_budget:
                raise RuntimeError("knot finalizer received the wrong round count")
            summary = self._round_summary()
            if self._evidence_path is not None:
                write_json(self._evidence_path, self._evidence())
            valid = summary["valid_replays"]
            invalid = summary["invalid_rounds"]
            return self._result(
                request,
                verdict="pass" if valid > 0 else "fail",
                feedback=(
                    f"Completed {summary['optimization_rounds']} optimization rounds: "
                    f"{valid} trusted certificate replay{'s' if valid != 1 else ''}, "
                    f"{invalid} invalid round{'s' if invalid != 1 else ''}; "
                    f"retained {self._best.crossing_count} crossings."
                ),
                details={
                    **summary,
                    "best_crossing_count": self._best.crossing_count,
                },
            )
        if step_id != "evaluate" or len(self._rounds) >= self._round_budget:
            raise RuntimeError(f"unexpected knot verifier step {step_id!r}")
        return self._evaluate(request, len(self._rounds) + 1)

    def _evaluate(self, request: VerificationRequest, iteration: int) -> VerificationResult:
        started = time.perf_counter()
        snapshot = self._submission_versions / f"round-{iteration:02d}-submission.json"
        verdict = "fail"
        error: str | None = None
        status = "invalid"
        candidate_crossings: int | None = None
        peak_crossings: int | None = None
        regina_version: str | None = None
        states: list[dict[str, Any]] = []
        strategy = "unreadable submission"
        candidate_solution: dict[str, Any] | None = None
        submission_sha256 = hashlib.sha256(request.candidate.encode("utf-8")).hexdigest()
        candidate_changed = submission_sha256 != self._previous_submission_sha256
        self._previous_submission_sha256 = submission_sha256
        try:
            submission = parse_submission(request.candidate, self._task)
            snapshot.write_text(request.candidate, encoding="utf-8")
            strategy = submission.strategy
            replay = replay_submission(
                submission,
                task=self._task,
                incumbent=self._best,
                client=self._client,
                timeout_s=self._timeout_s,
            )
            candidate_crossings = replay.submission.final_state.crossing_count
            peak_crossings = replay.peak_crossings
            regina_version = replay.regina_version
            states = [state.to_dict() for state in replay.states]
            trace = tuple(
                _trace_item(
                    state,
                    diagnostics,
                    move=None if index == 0 else replay.submission.certificate[index - 1].move,
                )
                for index, (state, diagnostics) in enumerate(
                    zip(replay.states, replay.diagnostics, strict=True)
                )
            )
            candidate_solution = _state_solution(
                replay.submission.final_state,
                diagnostics=replay.diagnostics[-1],
                moves=tuple(step.move for step in replay.submission.certificate),
                trace=trace,
                peak_crossings=replay.peak_crossings,
                regina_version=replay.regina_version,
            )
            verdict = "pass"
            if candidate_crossings < self._best.crossing_count:
                self._best = replay.submission.final_state
                self._best_solution = candidate_solution
                status = "improved"
            elif candidate_crossings == self._best.crossing_count:
                status = "matched-best"
            else:
                status = "regressed"
        except (KnotSubmissionError, ReginaProcessError, OSError) as exc:
            error = str(exc)

        round_record = {
            "iteration": iteration,
            "status": status,
            "valid": error is None,
            "error": error,
            "strategy": strategy,
            "candidate_crossing_count": candidate_crossings,
            "best_crossing_count": self._best.crossing_count,
            "peak_crossing_count": peak_crossings,
            "regina_version": regina_version,
            "states": states,
            "candidate": candidate_solution,
            "best": self._best_solution,
            "agent_summary": strategy,
            "algorithm": strategy,
            "candidate_changed": candidate_changed,
            "agent_seconds": candidate_runtime_seconds(request),
            "evaluation_seconds": time.perf_counter() - started,
        }
        feedback = self._feedback(round_record)
        round_record["verifier_feedback"] = feedback
        self._rounds.append(round_record)
        write_json(self._workspace / INCUMBENT_FILENAME, self._best.to_dict())
        write_json(
            self._workspace / LAST_EVALUATION_FILENAME, {**round_record, "feedback": feedback}
        )
        write_json(
            self._workspace / CANDIDATE_FILENAME,
            submission_template(self._task, self._best),
        )
        return self._result(
            request,
            verdict=verdict,
            feedback=feedback,
            details={
                "iteration": iteration,
                "status": status,
                "error": error,
                "candidate_crossing_count": candidate_crossings,
                "best_crossing_count": self._best.crossing_count,
            },
        )

    def _round_summary(self) -> dict[str, int]:
        valid_replays = sum(round_["valid"] is True for round_ in self._rounds)
        return {
            "round_budget": self._round_budget,
            "optimization_rounds": len(self._rounds),
            "valid_replays": valid_replays,
            "invalid_rounds": len(self._rounds) - valid_replays,
            "retained_improvements": sum(round_["status"] == "improved" for round_ in self._rounds),
        }

    def _feedback(self, record: dict[str, Any]) -> str:
        schema_reminder = (
            "Return exactly the six top-level fields schema_version, instance_id, "
            "base_digest, final_state, certificate, strategy; every certificate item "
            "must contain move, before_digest, after_digest, after_state."
        )
        if record["error"] is not None:
            return (
                f"Round {record['iteration']} rejected: {record['error']}. "
                f"Retained {self._best.crossing_count} crossings; rebuild the certificate "
                "from this retained state and trusted Regina results: "
                f"{json.dumps(self._best.to_dict(), separators=(',', ':'))}. "
                f"{schema_reminder}"
            )
        return (
            f"Round {record['iteration']} replayed successfully: {record['status']}; "
            f"candidate {record['candidate_crossing_count']}, peak "
            f"{record['peak_crossing_count']}, retained {self._best.crossing_count} crossings. "
            f"The next submission must start from this retained state: "
            f"{json.dumps(self._best.to_dict(), separators=(',', ':'))}. "
            f"{schema_reminder}"
        )

    def _evidence(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "source": "alphaapollo_feedback_loop_native_model",
            "suite": {
                "task_id": self._task.instance_id,
                "generator_version": "regina-example-link-monster-v1",
                "objective": "crossing_count",
                "case_split": "public_demo",
                "public_demo_case_count": 1,
            },
            "run": {
                "algorithm": self._rounds[-1]["algorithm"] if self._rounds else "no submission",
                **self._round_summary(),
                "iterations": [
                    {
                        key: round_[key]
                        for key in (
                            "iteration",
                            "agent_summary",
                            "algorithm",
                            "candidate_changed",
                            "agent_seconds",
                            "evaluation_seconds",
                            "valid",
                            "error",
                            "verifier_feedback",
                        )
                    }
                    for round_ in self._rounds
                ],
            },
            "cases": [
                {
                    "id": self._task.instance_id,
                    "initial_crossing_count": self._task.initial_state.crossing_count,
                    "max_certificate_length": self._task.max_certificate_length,
                    "max_temporary_crossing_increase": (self._task.max_temporary_crossing_increase),
                    "solutions": [
                        {
                            "iteration": 0,
                            "status": "unanswered",
                            "candidate": None,
                            "best": self._initial_solution,
                        },
                        *[
                            {
                                "iteration": round_["iteration"],
                                "status": round_["status"],
                                "candidate": round_["candidate"],
                                "best": round_["best"],
                            }
                            for round_ in self._rounds
                        ],
                    ],
                }
            ],
        }

    @staticmethod
    def _result(
        request: VerificationRequest,
        *,
        verdict: str,
        feedback: str,
        details: dict[str, Any],
    ) -> VerificationResult:
        return VerificationResult(
            request_id=request.request_id,
            verdict=verdict,
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details=details,
            trust_level=2,
            false_positive_risk=0.0,
        )


def initialize_agent_workspace(task: KnotTask, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
    write_json(workspace / TASK_FILENAME, task_payload(task))
    write_json(workspace / INCUMBENT_FILENAME, task.initial_state.to_dict())
    write_json(workspace / CANDIDATE_FILENAME, submission_template(task, task.initial_state))


def create_verifier(config: dict[str, Any]) -> KnotFeedbackVerifier:
    settings = FeedbackVerifierConfig.from_mapping(config)
    return KnotFeedbackVerifier(
        load_task(settings.suite),
        workspace=settings.workspace,
        submission_versions=settings.algorithm_versions,
        round_budget=settings.round_budget,
        timeout_s=settings.timeout_s,
        evidence_path=settings.evidence_path,
    )


def _trace_item(
    state: KnotState,
    diagnostics: Any,
    *,
    move: Any,
) -> dict[str, Any]:
    return {
        "state": state.to_dict(),
        "oriented_gauss": diagnostics["oriented_gauss"],
        "pd_ambiguous": diagnostics["pd_ambiguous"],
        "move": move,
    }


def _state_solution(
    state: KnotState,
    *,
    diagnostics: Any,
    moves: tuple[Any, ...],
    trace: tuple[dict[str, Any], ...],
    peak_crossings: int,
    regina_version: str,
) -> dict[str, Any]:
    return {
        "state": state.to_dict(),
        "crossing_count": state.crossing_count,
        "component_count": state.component_count,
        "oriented_gauss": diagnostics["oriented_gauss"],
        "pd_ambiguous": diagnostics["pd_ambiguous"],
        "moves": list(moves),
        "trace": list(trace),
        "peak_crossing_count": peak_crossings,
        "regina_version": regina_version,
    }
