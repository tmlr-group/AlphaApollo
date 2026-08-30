"""Correctness-gated speedup verification through the official AlgoTune evaluator."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from alphaapollo.workflows import WorkflowInput
from examples.math.algotune.problem import (
    BENCHMARK_NAME,
    SOURCE_REVISION,
    load_tasks,
    validate_task_id,
)
from examples.math.verifier_support import audit_git_checkout, candidate_process_environment

_MODEL_NAME = "alphaapollo"
_FENCED_CODE = re.compile(r"```(?:python|py)?[^\n]*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_PROVENANCE_FIELDS = (
    "source_revision",
    "source_path",
    "description_sha256",
    "implementation_sha256",
    "score_direction",
)


class AlgoTuneEvaluator(Protocol):
    """Narrow boundary implemented by the official runner and deterministic tests."""

    def evaluate(self, task_id: str, solver_source: str) -> tuple[bool, float | None, str]:
        """Return correctness, speedup over the reference, and diagnostic feedback."""


class AlgoTuneVerifier(Verifier):
    """Map AlgoTune correctness and speedup onto the canonical Verifier contract."""

    def __init__(
        self,
        evaluator: AlgoTuneEvaluator,
        *,
        task_inputs: Mapping[str, WorkflowInput],
        source_revision: str = SOURCE_REVISION,
        evaluation_settings: Mapping[str, Any] | None = None,
    ) -> None:
        if source_revision != SOURCE_REVISION:
            raise ValueError(f"AlgoTune adapter supports source revision {SOURCE_REVISION} only")
        if not isinstance(task_inputs, Mapping) or not task_inputs:
            raise ValueError("task_inputs must contain at least one AlgoTune task")
        checked_inputs: dict[str, WorkflowInput] = {}
        for task_id, task in task_inputs.items():
            validated_id = validate_task_id(task_id)
            if not isinstance(task, WorkflowInput) or task.input_id != validated_id:
                raise ValueError(f"task_inputs contains an invalid task for {validated_id!r}")
            if task.metadata.get("source_revision") != source_revision:
                raise ValueError(f"task_inputs contains mismatched provenance for {validated_id!r}")
            checked_inputs[validated_id] = task
        self._task_inputs = checked_inputs
        self._evaluator = evaluator
        self._source_revision = source_revision
        self._evaluation_settings = dict(evaluation_settings or {})

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        task_id = validate_task_id(request.metadata.get("task_id"))
        try:
            task = self._task_inputs[task_id]
        except KeyError as exc:
            raise ValueError(f"unknown AlgoTune task_id {task_id!r}") from exc
        if request.metadata.get("benchmark") != BENCHMARK_NAME:
            raise ValueError("AlgoTune request metadata has the wrong benchmark")
        if request.problem != task.problem:
            raise ValueError(f"AlgoTune request problem does not match task {task_id!r}")
        for field in _PROVENANCE_FIELDS:
            if request.metadata.get(field) != task.metadata.get(field):
                raise ValueError(f"AlgoTune request metadata has mismatched {field}")
        solver_source = _candidate_source(request.candidate)
        try:
            correct, speedup, feedback = self._evaluator.evaluate(task_id, solver_source)
            correct, speedup, feedback = _validated_evaluation(correct, speedup, feedback)
        except Exception as exc:
            message = f"AlgoTune evaluation could not complete: {exc}"
            return self._result(
                request,
                task_id=task_id,
                verdict="inconclusive",
                correct=False,
                speedup=None,
                feedback=message,
                error=message,
            )

        if correct:
            message = (
                f"Correct on AlgoTune task {task_id!r}; measured {speedup:.4f}x "
                "speedup over the reference solver."
            )
            if feedback:
                message = f"{message} {feedback}"
            return self._result(
                request,
                task_id=task_id,
                verdict="pass",
                correct=True,
                speedup=speedup,
                feedback=message,
                error=None,
            )

        return self._result(
            request,
            task_id=task_id,
            verdict="fail",
            correct=False,
            speedup=None,
            feedback=feedback or "The candidate did not pass AlgoTune's correctness checks.",
            error=None,
        )

    def _result(
        self,
        request: VerificationRequest,
        *,
        task_id: str,
        verdict: str,
        correct: bool,
        speedup: float | None,
        feedback: str,
        error: str | None,
    ) -> VerificationResult:
        beats_reference = bool(correct and speedup is not None and speedup > 1.0)
        metrics: dict[str, Any] = {
            "correct": correct,
            "speedup": speedup,
            "beats_reference": beats_reference,
        }
        if error is not None:
            metrics["evaluation_error"] = error
        return VerificationResult(
            request_id=request.request_id,
            verdict=verdict,
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details={
                "benchmark": BENCHMARK_NAME,
                "task_id": task_id,
                "valid": correct,
                "benchmark_success": beats_reference,
                "raw_score": speedup,
                "score": speedup,
                "score_direction": "maximize",
                "metrics": metrics,
                "source_revision": self._source_revision,
                "evaluation_settings": self._evaluation_settings,
            },
            trust_level=2,
            false_positive_risk=0.0,
        )


class _OfficialAlgoTuneEvaluator:
    """Stage one solver and invoke AlgoTune's official evaluation command."""

    def __init__(
        self,
        *,
        upstream_root: Path,
        data_dir: Path,
        generation_file: Path,
        timeout_s: float,
        python_executable: str,
    ) -> None:
        self._upstream_root = upstream_root
        self._data_dir = data_dir
        self._generation_file = generation_file
        self._timeout_s = timeout_s
        self._python_executable = python_executable
        self._evaluation_script = upstream_root / "scripts" / "evaluate_results.py"
        if not self._evaluation_script.is_file():
            raise ValueError(
                f"AlgoTune checkout has no official evaluator: {self._evaluation_script}"
            )
        if not data_dir.is_dir():
            raise ValueError(f"AlgoTune data directory does not exist: {data_dir}")
        if not generation_file.is_file():
            raise ValueError(f"AlgoTune generation file does not exist: {generation_file}")

    def evaluate(self, task_id: str, solver_source: str) -> tuple[bool, float | None, str]:
        task_root = self._upstream_root / "AlgoTuneTasks" / task_id
        if not task_root.is_dir():
            raise ValueError(f"unknown AlgoTune task {task_id!r}")
        with tempfile.TemporaryDirectory(prefix="alphaapollo-algotune-") as temporary:
            run_root = Path(temporary)
            solver_root = run_root / "results" / _MODEL_NAME / task_id
            solver_root.mkdir(parents=True)
            (solver_root / "solver.py").write_text(solver_source, encoding="utf-8")
            output_path = run_root / "evaluation.json"
            command = [
                self._python_executable,
                str(self._evaluation_script),
                "--results-dir",
                str(run_root / "results"),
                "--generation-file",
                str(self._generation_file),
                "--data-dir",
                str(self._data_dir),
                "--output",
                str(output_path),
                "--max-workers",
                "1",
                "--models",
                _MODEL_NAME,
                "--tasks",
                task_id,
            ]
            completed = subprocess.run(
                command,
                cwd=self._upstream_root,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
                env=candidate_process_environment(run_root),
            )
            if completed.returncode != 0:
                diagnostic = _diagnostic(completed.stderr, completed.stdout)
                raise RuntimeError(
                    f"official evaluator exited with code {completed.returncode}: {diagnostic}"
                )
            return _read_official_result(output_path, task_id)


def create_verifier(config: Mapping[str, Any]) -> Verifier:
    """Create an AlgoTune Verifier backed by a pinned official checkout."""

    if not isinstance(config, Mapping):
        raise TypeError("AlgoTune verifier config must be a mapping")
    allowed = {
        "upstream_root",
        "data_dir",
        "generation_file",
        "timeout_s",
        "python_executable",
        "source_revision",
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"unknown AlgoTune verifier config fields: {sorted(unknown)}")
    upstream_root = _configured_path(config, "upstream_root")
    data_dir = _configured_path(config, "data_dir")
    generation_file = _configured_path(
        config,
        "generation_file",
        default=upstream_root / "reports" / "generation.json",
    )
    timeout_s = _positive_number(config.get("timeout_s", 3600.0), field="timeout_s")
    python_executable = _non_empty_text(
        config.get("python_executable", sys.executable),
        field="python_executable",
    )
    source_revision = config.get("source_revision", SOURCE_REVISION)
    if source_revision != SOURCE_REVISION:
        raise ValueError(f"AlgoTune adapter supports source revision {SOURCE_REVISION} only")
    source_revision_verified = audit_git_checkout(
        upstream_root,
        expected_revision=SOURCE_REVISION,
        relevant_paths=("AlgoTuneTasks", "AlgoTuner", "scripts/evaluate_results.py"),
    )
    evaluator = _OfficialAlgoTuneEvaluator(
        upstream_root=upstream_root,
        data_dir=data_dir,
        generation_file=generation_file,
        timeout_s=timeout_s,
        python_executable=python_executable,
    )
    task_inputs = {task.input_id: task for task in load_tasks(upstream_root)}
    return AlgoTuneVerifier(
        evaluator,
        task_inputs=task_inputs,
        source_revision=SOURCE_REVISION,
        evaluation_settings={
            "evaluator": "scripts/evaluate_results.py",
            "timeout_s": timeout_s,
            "python_executable": python_executable,
            "source_revision_verified": source_revision_verified,
        },
    )


def _read_official_result(path: Path, task_id: str) -> tuple[bool, float | None, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_speedup = payload[task_id][_MODEL_NAME]["final_speedup"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(f"could not read official AlgoTune result: {exc}") from exc
    if raw_speedup == "N/A":
        return False, None, "The official evaluator rejected the candidate."
    try:
        speedup = float(raw_speedup)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"official AlgoTune speedup is not numeric: {raw_speedup!r}") from exc
    if not math.isfinite(speedup) or speedup <= 0:
        raise RuntimeError(f"official AlgoTune speedup must be finite and positive: {speedup!r}")
    return True, speedup, ""


def _validated_evaluation(
    correct: object,
    speedup: object,
    feedback: object,
) -> tuple[bool, float | None, str]:
    if not isinstance(correct, bool):
        raise TypeError("AlgoTune evaluator correctness must be a bool")
    if not isinstance(feedback, str):
        raise TypeError("AlgoTune evaluator feedback must be a string")
    if not correct:
        if speedup is not None:
            raise ValueError("an incorrect AlgoTune candidate cannot have a speedup")
        return False, None, feedback
    if isinstance(speedup, bool) or not isinstance(speedup, (int, float)):
        raise TypeError("a correct AlgoTune candidate requires a numeric speedup")
    normalized = float(speedup)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError("AlgoTune speedup must be finite and positive")
    return True, normalized, feedback


def _candidate_source(candidate: str) -> str:
    blocks = _FENCED_CODE.findall(candidate)
    source = blocks[-1] if blocks else candidate
    if not source.strip():
        raise ValueError("AlgoTune candidate must contain non-empty Python source")
    return source.strip()


def _configured_path(
    config: Mapping[str, Any],
    field: str,
    *,
    default: Path | None = None,
) -> Path:
    raw = config.get(field, default)
    if isinstance(raw, Path):
        return raw.expanduser().resolve()
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"AlgoTune verifier config requires non-empty {field}")
    return Path(raw).expanduser().resolve()


def _positive_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return normalized


def _non_empty_text(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _diagnostic(stderr: str, stdout: str) -> str:
    text = stderr.strip() or stdout.strip() or "no diagnostic output"
    return text[-1000:]
