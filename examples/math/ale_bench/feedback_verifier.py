"""Stateful public-feedback loop for ALE-Bench algorithm engineering.

The official toolkit remains the only judge.  This adapter adds the experiment
state AlphaApollo needs: bounded public evaluations, champion retention, a
shared source file, and one optional final private evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from examples.math.ale_bench.verifier import _candidate_source, create_verifier

SOLUTION_FILENAME = "solution.cpp"
BEST_SOLUTION_FILENAME = "best_solution.cpp"
LAST_EVALUATION_FILENAME = "last_evaluation.json"
EVALUATION_HISTORY_FILENAME = "evaluation_history.json"
HISTORY_DIRECTORY = "history"

WORKSPACE_README = """# ALE-Bench iterative workspace

AlphaApollo repeatedly calls one coding agent in this directory.  Implement a
complete self-contained C++20 solution in `solution.cpp`.  Each response must
also contain the complete current source, preferably in one `cpp` code block;
the Verifier checks that the response and file are identical.

After every public evaluation, `last_evaluation.json` records judge validity,
score statistics, and whether the candidate became the retained champion.
`solution.cpp` remains the latest working program so a multi-step experiment can
continue across rounds.  The Verifier stores the best public program separately
in `best_solution.cpp`; inspect `history/` and `evaluation_history.json` and
choose explicitly when to continue, revise, or roll back.

Only public cases are used during revision.  Private evaluation is host-owned
and occurs at most once after the bounded revision loop; private inputs and
seeds never enter this workspace.
"""


class AleBenchFeedbackVerifier(Verifier):
    """Retain the best public candidate and privately score it only at the end."""

    def __init__(
        self,
        *,
        public_verifier: Verifier,
        private_verifier: Verifier | None,
        workspace: Path,
        algorithm_versions: Path,
        round_budget: int,
        evidence_path: Path | None = None,
    ) -> None:
        if not isinstance(public_verifier, Verifier):
            raise TypeError("public_verifier must implement Verifier")
        if private_verifier is not None and not isinstance(private_verifier, Verifier):
            raise TypeError("private_verifier must implement Verifier when provided")
        if isinstance(round_budget, bool) or not isinstance(round_budget, int) or round_budget < 1:
            raise ValueError("round_budget must be a positive integer")
        self._public_verifier = public_verifier
        self._private_verifier = private_verifier
        self._workspace = Path(workspace)
        self._algorithm_versions = Path(algorithm_versions)
        self._round_budget = round_budget
        self._evidence_path = None if evidence_path is None else Path(evidence_path)
        self._rounds: list[dict[str, Any]] = []
        self._task_id: str | None = None
        self._best_source: str | None = None
        self._best_score: int | float | None = None
        self._best_raw_score: int | float | None = None
        self._best_round: int | None = None
        self._best_candidate_ref: str | None = None
        self._best_public_details: dict[str, Any] | None = None
        self._best_trust_level: int | None = None
        self._best_false_positive_risk: float | None = None
        self._previous_digest = _source_digest("")
        self._closed = False
        self._initialize_workspace()

    @property
    def rounds(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self._rounds)

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        if len(requests) != 1:
            raise ValueError("ALE-Bench feedback workflow requires concurrency one")
        request = requests[0]
        if not isinstance(request, VerificationRequest):
            raise TypeError("requests must contain VerificationRequest objects")
        return [self._verify(request)]

    def select_candidate_ref(self, request: VerificationRequest) -> str | None:
        """Select the retained public champion only for the terminal judgment."""

        selected = super().select_candidate_ref(request)
        if request.metadata.get("workflow_step_id") == "finish":
            return self._best_candidate_ref if self._best_candidate_ref is not None else selected
        return selected

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error: BaseException | None = None
        for verifier in (self._private_verifier, self._public_verifier):
            if verifier is None:
                continue
            close = getattr(verifier, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException as exc:  # noqa: BLE001 - close both resources
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error

    def _initialize_workspace(self) -> None:
        self._workspace.mkdir(parents=True, exist_ok=False)
        self._algorithm_versions.mkdir(parents=True, exist_ok=False)
        (self._workspace / SOLUTION_FILENAME).write_text("", encoding="utf-8")
        (self._workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
        (self._workspace / HISTORY_DIRECTORY).mkdir()

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "evaluate":
            return self._evaluate_public_round(request)
        if step_id == "finish":
            return self._final_evaluation(request)
        raise RuntimeError(f"unexpected ALE-Bench feedback verifier step {step_id!r}")

    def _bind_task(self, request: VerificationRequest) -> str:
        task_id = request.metadata.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("ALE-Bench feedback request needs task_id metadata")
        task_id = task_id.strip()
        if self._task_id is None:
            self._task_id = task_id
        elif task_id != self._task_id:
            raise ValueError(
                "one ALE-Bench feedback Verifier cannot mix tasks: "
                f"expected {self._task_id!r}, got {task_id!r}"
            )
        return task_id

    def _evaluate_public_round(self, request: VerificationRequest) -> VerificationResult:
        task_id = self._bind_task(request)
        if len(self._rounds) >= self._round_budget:
            raise RuntimeError("ALE-Bench public evaluation budget is exhausted")
        iteration = len(self._rounds) + 1
        source = (self._workspace / SOLUTION_FILENAME).read_text(encoding="utf-8").strip()
        response_source, response_error = _response_source(request.candidate)
        binding_error = None
        if not source:
            binding_error = f"{SOLUTION_FILENAME} is empty"
        elif response_error is not None:
            binding_error = response_error
        elif response_source != source:
            binding_error = (
                f"response source does not match {SOLUTION_FILENAME}; return the complete "
                "file after editing it"
            )

        digest = _source_digest(source)
        changed = digest != self._previous_digest
        self._previous_digest = digest
        (self._algorithm_versions / f"round-{iteration:02d}.cpp").write_text(
            source + ("\n" if source else ""), encoding="utf-8"
        )
        (self._workspace / HISTORY_DIRECTORY / f"round-{iteration:02d}.cpp").write_text(
            source + ("\n" if source else ""), encoding="utf-8"
        )

        official: VerificationResult | None = None
        if binding_error is None:
            official_request = replace(request, candidate=source)
            official = self._public_verifier.verify(official_request)

        valid = False
        score: int | float | None = None
        raw_score: int | float | None = None
        improved = False
        if official is not None:
            valid = official.verdict == "pass" and official.details.get("valid") is True
            score = _optional_finite_score(official.details.get("score")) if valid else None
            raw_score = _optional_finite_score(official.details.get("raw_score")) if valid else None
            valid = valid and score is not None
        if valid and score is not None and (self._best_score is None or score > self._best_score):
            improved = True
            self._best_source = source
            self._best_score = score
            self._best_raw_score = raw_score
            self._best_round = iteration
            self._best_candidate_ref = request.candidate_ref
            assert official is not None
            self._best_public_details = _thaw_json(official.details)
            self._best_trust_level = official.trust_level
            self._best_false_positive_risk = official.false_positive_risk
            (self._workspace / BEST_SOLUTION_FILENAME).write_text(source + "\n", encoding="utf-8")

        public_details = None if official is None else _thaw_json(official.details)
        record: dict[str, Any] = {
            "iteration": iteration,
            "task_id": task_id,
            "candidate_sha256": digest,
            "response_matches_file": binding_error is None,
            "code_changed": changed,
            "valid": valid,
            "verdict": "fail" if official is None else official.verdict,
            "improved": improved,
            "binding_error": binding_error,
            "raw_score": raw_score,
            "score": score,
            "best_round": self._best_round,
            "best_raw_score": self._best_raw_score,
            "best_score": self._best_score,
            "best_candidate_ref": self._best_candidate_ref,
            "public": public_details,
            "trust_level": 2 if official is None else official.trust_level,
            "false_positive_risk": 0.0 if official is None else official.false_positive_risk,
        }
        self._rounds.append(record)
        feedback = _public_feedback(record)
        _write_json(
            self._workspace / LAST_EVALUATION_FILENAME,
            _compact_round_record(record, feedback=feedback),
        )
        _write_json(
            self._workspace / EVALUATION_HISTORY_FILENAME,
            {
                "schema_version": 1,
                "task_id": task_id,
                "best_round": self._best_round,
                "best_candidate_ref": self._best_candidate_ref,
                "rounds": [
                    _compact_round_record(item, feedback=_public_feedback(item))
                    for item in self._rounds
                ],
            },
        )

        details = {
            **({} if public_details is None else public_details),
            "optimization_round": iteration,
            "round_budget": self._round_budget,
            "candidate_sha256": digest,
            "response_matches_file": binding_error is None,
            "improved": improved,
            "best_round": self._best_round,
            "best_raw_score": self._best_raw_score,
            "best_score": self._best_score,
            "best_candidate_ref": self._best_candidate_ref,
        }
        if official is not None and official.verdict == "inconclusive":
            verdict = "inconclusive"
        else:
            verdict = "pass" if valid else "fail"
        trust_level = 2 if official is None else official.trust_level
        false_positive_risk = 0.0 if official is None else official.false_positive_risk
        return VerificationResult(
            request_id=request.request_id,
            verdict=verdict,
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details=details,
            trust_level=trust_level,
            false_positive_risk=false_positive_risk,
        )

    def _final_evaluation(self, request: VerificationRequest) -> VerificationResult:
        task_id = self._bind_task(request)
        if len(self._rounds) != self._round_budget:
            raise RuntimeError(
                "ALE-Bench finalizer received the wrong public round count: "
                f"expected {self._round_budget}, got {len(self._rounds)}"
            )
        if self._best_source is None or self._best_public_details is None:
            all_inconclusive = bool(self._rounds) and all(
                item.get("verdict") == "inconclusive" for item in self._rounds
            )
            latest = self._rounds[-1] if all_inconclusive else None
            diagnosis = None
            if latest is not None:
                public = latest.get("public")
                diagnosis = dict(public) if isinstance(public, Mapping) else {}
                diagnosis.update(
                    verdict="inconclusive",
                    evaluation_mode="public_inconclusive_no_champion",
                    optimization_round=latest["iteration"],
                )
            details = self._final_details(task_id, final=diagnosis)
            self._write_evidence(details)
            if latest is not None:
                return VerificationResult(
                    request_id=request.request_id,
                    verdict="inconclusive",
                    candidate=request.candidate,
                    candidate_ref=request.candidate_ref,
                    feedback=(
                        "No public champion was established because every official public "
                        "evaluation was inconclusive; private evaluation was not run. "
                        + _public_feedback(latest)
                    ),
                    details=details,
                    trust_level=int(latest["trust_level"]),
                    false_positive_risk=float(latest["false_positive_risk"]),
                )
            return VerificationResult(
                request_id=request.request_id,
                verdict="fail",
                candidate=request.candidate,
                candidate_ref=request.candidate_ref,
                feedback="No valid public candidate was found; private evaluation was not run.",
                details=details,
                trust_level=2,
                false_positive_risk=0.0,
            )

        source, response_error = _response_source(request.candidate)
        if (
            response_error is not None
            or source != self._best_source
            or request.candidate_ref != self._best_candidate_ref
        ):
            details = self._final_details(task_id, final=None)
            details.update(
                valid=False,
                benchmark_success=False,
                raw_score=None,
                score=None,
            )
            details["finalization_error"] = (
                "finish request must identify the Verifier-retained champion source and "
                "its producing Agent result"
            )
            self._write_evidence(details)
            return VerificationResult(
                request_id=request.request_id,
                verdict="fail",
                candidate=request.candidate,
                candidate_ref=request.candidate_ref,
                feedback=details["finalization_error"],
                details=details,
                trust_level=2,
                false_positive_risk=0.0,
            )

        if self._private_verifier is None:
            final_details = dict(self._best_public_details)
            final_details["evaluation_mode"] = "retained_public_only"
            assert self._best_trust_level is not None
            assert self._best_false_positive_risk is not None
            trust_level = self._best_trust_level
            false_positive_risk = self._best_false_positive_risk
            feedback = (
                f"Retained public champion from round {self._best_round}; "
                "private evaluation is disabled for this run."
            )
            final_verdict = "pass"
        else:
            private_result = self._private_verifier.verify(request)
            final_details = _thaw_json(private_result.details)
            assert self._best_trust_level is not None
            assert self._best_false_positive_risk is not None
            trust_level = min(self._best_trust_level, private_result.trust_level)
            false_positive_risk = max(
                self._best_false_positive_risk,
                private_result.false_positive_risk,
            )
            feedback = (
                f"Private evaluation of retained round {self._best_round}: "
                f"{private_result.feedback}"
            )
            final_verdict = private_result.verdict
        details = self._final_details(task_id, final=final_details)
        self._write_evidence(details)
        return VerificationResult(
            request_id=request.request_id,
            verdict=final_verdict,
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details=details,
            trust_level=trust_level,
            false_positive_risk=false_positive_risk,
        )

    def _final_details(self, task_id: str, *, final: dict[str, Any] | None) -> dict[str, Any]:
        selected = self._best_public_details if final is None else final
        return {
            "benchmark": "ale_bench",
            "task_id": task_id,
            "valid": False if selected is None else selected.get("valid") is True,
            "benchmark_success": (
                False if selected is None else selected.get("benchmark_success") is True
            ),
            "raw_score": None if selected is None else selected.get("raw_score"),
            "score": None if selected is None else selected.get("score"),
            "score_direction": "maximize",
            "optimization_rounds": len(self._rounds),
            "best_round": self._best_round,
            "best_candidate_ref": self._best_candidate_ref,
            "best_candidate_sha256": (
                None if self._best_source is None else _source_digest(self._best_source)
            ),
            "best_public": self._best_public_details,
            "final_evaluation": final,
        }

    def _write_evidence(self, final_details: Mapping[str, Any]) -> None:
        if self._evidence_path is None:
            return
        _write_json(
            self._evidence_path,
            {
                "schema_version": 1,
                "benchmark": "ale_bench",
                "task_id": self._task_id,
                "round_budget": self._round_budget,
                "rounds": self._rounds,
                "best_round": self._best_round,
                "best_candidate_ref": self._best_candidate_ref,
                "best_candidate_sha256": (
                    None if self._best_source is None else _source_digest(self._best_source)
                ),
                "final": final_details,
            },
        )


def create_feedback_verifier(config: Mapping[str, Any]) -> AleBenchFeedbackVerifier:
    """Build a stateful feedback Verifier around the official one-shot adapter."""

    if not isinstance(config, Mapping):
        raise TypeError("ALE-Bench feedback verifier config must be a mapping")
    raw = dict(config)
    required = {
        "source_revision",
        "upstream_root",
        "data_dir",
        "workspace",
        "algorithm_versions",
        "round_budget",
    }
    optional = {
        "evidence_path",
        "lite_version",
        "judge_version",
        "num_workers",
        "reuse_containers",
        "n_public_cases",
        "private_final",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"ALE-Bench feedback verifier config is missing keys: {missing}")
    unknown = sorted(set(raw) - required - optional)
    if unknown:
        raise ValueError(f"ALE-Bench feedback verifier config has unknown keys: {unknown}")

    round_budget = raw["round_budget"]
    if isinstance(round_budget, bool) or not isinstance(round_budget, int) or round_budget < 1:
        raise ValueError("round_budget must be a positive integer")
    private_final = raw.get("private_final", True)
    if not isinstance(private_final, bool):
        raise TypeError("private_final must be a bool")
    workspace = _output_path(raw["workspace"], where="workspace")
    algorithm_versions = _output_path(raw["algorithm_versions"], where="algorithm_versions")
    evidence_value = raw.get("evidence_path")
    evidence_path = (
        None if evidence_value is None else _output_path(evidence_value, where="evidence_path")
    )

    common = {
        key: raw[key]
        for key in (
            "source_revision",
            "upstream_root",
            "data_dir",
            "lite_version",
            "judge_version",
            "num_workers",
            "reuse_containers",
        )
        if key in raw
    }
    public_config = {
        **common,
        "evaluation_split": "public",
        **({} if "n_public_cases" not in raw else {"n_public_cases": raw["n_public_cases"]}),
    }
    private_config = {**common, "evaluation_split": "private"}
    public_verifier = create_verifier(public_config)
    private_verifier: Verifier | None = None
    try:
        if private_final:
            private_verifier = create_verifier(private_config)
        return AleBenchFeedbackVerifier(
            public_verifier=public_verifier,
            private_verifier=private_verifier,
            workspace=workspace,
            algorithm_versions=algorithm_versions,
            round_budget=round_budget,
            evidence_path=evidence_path,
        )
    except BaseException:
        for verifier in (private_verifier, public_verifier):
            if verifier is not None:
                close = getattr(verifier, "close", None)
                if callable(close):
                    close()
        raise


def _response_source(candidate: str) -> tuple[str, str | None]:
    try:
        return _candidate_source(candidate), None
    except (TypeError, ValueError) as exc:
        return "", f"response has no complete C++ source: {exc}"


def _public_feedback(record: Mapping[str, Any]) -> str:
    iteration = record["iteration"]
    lines = [f"ALE-Bench public evaluation round {iteration}:"]
    binding_error = record.get("binding_error")
    if binding_error:
        lines.append(f"INVALID SUBMISSION BINDING: {binding_error}.")
    public = record.get("public")
    if isinstance(public, Mapping):
        metrics = public.get("metrics")
        if isinstance(metrics, Mapping):
            lines.append(
                f"Judge: {metrics.get('judge_result')}; accepted "
                f"{metrics.get('accepted_case_count')}/{metrics.get('case_count')} cases."
            )
            cases = metrics.get("cases")
            if isinstance(cases, Sequence) and not isinstance(cases, (str, bytes)):
                case_lines = _case_score_feedback(cases, metrics.get("absolute_score_direction"))
                lines.extend(case_lines)
                lines.extend(_case_failure_feedback(cases))
    if record.get("verdict") == "inconclusive":
        lines.append(
            "The official judge was inconclusive, so this round did not update the champion."
        )
        if record.get("best_round") is not None:
            lines.append(
                f"Retained round {record.get('best_round')} remains available in "
                f"{BEST_SOLUTION_FILENAME}."
            )
    elif record.get("valid"):
        lines.append(f"Current official raw score: {record.get('raw_score')}.")
        if record.get("improved"):
            lines.append("This candidate is the new retained champion.")
        else:
            lines.append(
                f"This candidate did not beat retained round {record.get('best_round')} "
                f"with raw score {record.get('best_raw_score')}. The champion remains in "
                f"{BEST_SOLUTION_FILENAME}; solution.cpp keeps this latest candidate."
            )
    elif record.get("best_round") is not None:
        lines.append(
            f"The candidate was invalid. Retained round {record.get('best_round')} remains in "
            f"{BEST_SOLUTION_FILENAME}; solution.cpp keeps this latest candidate."
        )
    else:
        lines.append("No valid champion exists yet; fix validity before optimizing score.")
    lines.append(
        "Inspect last_evaluation.json, evaluation_history.json, solution.cpp, "
        "best_solution.cpp, and history/. Choose whether to continue the current experiment "
        "or roll back, make one concrete general improvement, then return the complete "
        "updated C++20 source."
    )
    return "\n".join(lines)


def _case_score_feedback(cases: Sequence[object], direction: object) -> list[str]:
    values: list[tuple[int, float]] = []
    for index, case in enumerate(cases, start=1):
        if not isinstance(case, Mapping):
            continue
        value = case.get("raw_score")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value):
            continue
        values.append((index, float(value)))
    if not values:
        return []
    scores = [value for _, value in values]
    reverse = direction == "minimize"
    worst = sorted(values, key=lambda item: item[1], reverse=reverse)[:5]
    rendered = ", ".join(f"#{index}={value:g}" for index, value in worst)
    return [
        f"Per-case raw score min/median/max: {min(scores):g}/"
        f"{statistics.median(scores):g}/{max(scores):g}.",
        f"Worst public cases for the {direction} objective: {rendered}.",
    ]


def _case_failure_feedback(cases: Sequence[object]) -> list[str]:
    failures: list[str] = []
    for index, case in enumerate(cases, start=1):
        if not isinstance(case, Mapping) or case.get("judge_result") == "ACCEPTED":
            continue
        diagnostic = case.get("error") or case.get("message") or "no diagnostic text"
        failures.append(f"#{index} {case.get('judge_result')}: {diagnostic}")
        if len(failures) == 3:
            break
    return [] if not failures else ["First failing public cases: " + " | ".join(failures)]


def _compact_round_record(record: Mapping[str, Any], *, feedback: str) -> dict[str, Any]:
    public = record.get("public")
    metrics = public.get("metrics") if isinstance(public, Mapping) else None
    judge_counts: dict[str, int] = {}
    if isinstance(metrics, Mapping):
        cases = metrics.get("cases")
        if isinstance(cases, Sequence) and not isinstance(cases, (str, bytes)):
            judge_counts = dict(
                Counter(
                    str(case.get("judge_result")) for case in cases if isinstance(case, Mapping)
                )
            )
    return {
        key: record.get(key)
        for key in (
            "iteration",
            "task_id",
            "candidate_sha256",
            "response_matches_file",
            "code_changed",
            "valid",
            "verdict",
            "improved",
            "binding_error",
            "raw_score",
            "score",
            "best_round",
            "best_raw_score",
            "best_score",
            "best_candidate_ref",
        )
    } | {"judge_counts": judge_counts, "feedback": feedback}


def _source_digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _optional_finite_score(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _output_path(value: object, *, where: str) -> Path:
    if isinstance(value, Path):
        path = value.expanduser().resolve()
    elif isinstance(value, str) and value.strip():
        path = Path(value).expanduser().resolve()
    else:
        raise ValueError(f"{where} must be a non-empty path")
    if path.exists():
        raise ValueError(f"{where} already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _thaw_json(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_thaw_json(item) for item in value]
    return value


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


__all__ = ["AleBenchFeedbackVerifier", "create_feedback_verifier"]
