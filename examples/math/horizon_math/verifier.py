"""Thin verifier adapter over the pinned HorizonMath evaluator."""

from __future__ import annotations

import json
import math
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from examples.math.horizon_math.problem import (
    UPSTREAM_REVISION,
    HorizonMathDataError,
    _load_problem_records,
    _required_file_sha256,
)
from examples.math.verifier_support import (
    audit_git_checkout,
    candidate_process_environment,
    run_candidate_process,
)

_Evaluator = Callable[..., Mapping[str, Any]]
_AUDITED_EVALUATOR_PATHS = (
    "data/problems_full.json",
    "data/baselines.json",
    "scripts/evaluate.py",
    "scripts/evaluator",
    "scripts/validator_registry.py",
    "scripts/baseline_comparator.py",
    "validators",
    "conjectures",
)


class HorizonMathEvaluationError(RuntimeError):
    """The official HorizonMath evaluator could not produce a trustworthy result."""


@dataclass(frozen=True, slots=True)
class _VerifierConfig:
    upstream_root: Path
    source_revision: str
    required_digits: int
    timeout_s: float
    python_executable: str
    sage_command: str | None
    allow_unsafe_host_execution: bool

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> _VerifierConfig:
        if not isinstance(value, Mapping):
            raise TypeError("HorizonMath Verifier config must be a mapping")
        raw = dict(value)
        allowed = {
            "upstream_root",
            "source_revision",
            "required_digits",
            "timeout_s",
            "python_executable",
            "sage_command",
            "allow_unsafe_host_execution",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"HorizonMath Verifier config contains unknown keys: {unknown}")
        if "upstream_root" not in raw:
            raise ValueError("HorizonMath Verifier config is missing required key: upstream_root")

        upstream_root = raw["upstream_root"]
        if not isinstance(upstream_root, str) or not upstream_root.strip():
            raise ValueError("HorizonMath upstream_root must be a non-empty path string")
        source_revision = raw.get("source_revision", UPSTREAM_REVISION)
        if not isinstance(source_revision, str) or not source_revision.strip():
            raise ValueError("HorizonMath source_revision must be a non-empty string")
        if source_revision.strip() != UPSTREAM_REVISION:
            raise ValueError(
                "HorizonMath source_revision must match the adapter's audited revision "
                f"{UPSTREAM_REVISION}"
            )
        required_digits = raw.get("required_digits", 20)
        if (
            isinstance(required_digits, bool)
            or not isinstance(required_digits, int)
            or required_digits < 1
        ):
            raise ValueError("HorizonMath required_digits must be a positive integer")
        timeout_s = raw.get("timeout_s", 900.0)
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("HorizonMath timeout_s must be finite and positive")
        python_executable = raw.get("python_executable", sys.executable)
        if not isinstance(python_executable, str) or not python_executable.strip():
            raise ValueError("HorizonMath python_executable must be a non-empty string")
        sage_command = _validated_sage_command(raw.get("sage_command"))
        allow_unsafe_host_execution = raw.get("allow_unsafe_host_execution", False)
        if not isinstance(allow_unsafe_host_execution, bool):
            raise TypeError("HorizonMath allow_unsafe_host_execution must be boolean")
        return cls(
            upstream_root=Path(upstream_root).resolve(),
            source_revision=source_revision.strip(),
            required_digits=required_digits,
            timeout_s=float(timeout_s),
            python_executable=python_executable.strip(),
            sage_command=sage_command,
            allow_unsafe_host_execution=allow_unsafe_host_execution,
        )


class _OfficialEvaluator:
    """Invoke HorizonMath's own single-problem CLI in its installed environment."""

    def __init__(
        self,
        upstream_root: Path,
        *,
        required_digits: int,
        timeout_s: float,
        python_executable: str,
        sage_command: str | None,
    ) -> None:
        self._upstream_root = upstream_root
        self._required_digits = required_digits
        self._timeout_s = timeout_s
        self._python_executable = python_executable
        self._sage_command = sage_command
        self._entrypoint = upstream_root / "scripts" / "evaluate.py"
        self._catalog = upstream_root / "data" / "problems_full.json"
        self._baselines = upstream_root / "data" / "baselines.json"
        for path in (self._entrypoint, self._catalog, self._baselines):
            if not path.is_file():
                raise HorizonMathDataError(f"required HorizonMath upstream file is missing: {path}")

    def __call__(
        self,
        *,
        task_id: str,
        candidate: str,
        evaluation_mode: str,
    ) -> Mapping[str, Any]:
        del evaluation_mode  # The official CLI resolves this from problems_full.json.
        with tempfile.TemporaryDirectory(prefix="alphaapollo-horizon-math-") as directory:
            workspace = Path(directory)
            candidate_path = workspace / "candidate.txt"
            candidate_path.write_text(candidate, encoding="utf-8")
            environment = candidate_process_environment(workspace)
            if self._sage_command is not None:
                environment["SAGE_CMD"] = self._sage_command
            command = [
                self._python_executable,
                str(self._entrypoint),
                "--llm-output",
                str(candidate_path),
                "--problem-id",
                task_id,
                "--mode",
                "auto",
                "--required-digits",
                str(self._required_digits),
                "--data-file",
                str(self._catalog),
                "--baselines-file",
                str(self._baselines),
                "--json",
            ]
            try:
                completed = run_candidate_process(
                    command,
                    cwd=workspace,
                    timeout_s=self._timeout_s,
                    env=environment,
                )
            except subprocess.TimeoutExpired as exc:
                raise HorizonMathEvaluationError(
                    f"HorizonMath evaluator exceeded the {self._timeout_s:.1f}s timeout"
                ) from exc
            except OSError as exc:
                raise HorizonMathEvaluationError(
                    f"could not start HorizonMath evaluator: {exc}"
                ) from exc

        output = completed.stdout.strip()
        if not output:
            stderr = completed.stderr.strip()[-2000:]
            raise HorizonMathEvaluationError(
                "HorizonMath evaluator returned no JSON "
                f"(exit {completed.returncode}): {stderr or 'no stderr'}"
            )
        try:
            result = json.loads(output)
        except json.JSONDecodeError as exc:
            raise HorizonMathEvaluationError(
                "HorizonMath evaluator stdout was not exactly one JSON object"
            ) from exc
        if not isinstance(result, Mapping):
            raise HorizonMathEvaluationError("HorizonMath evaluator result must be a JSON object")
        return dict(result)


class HorizonMathVerifier(Verifier):
    """Evaluate one model response with HorizonMath's mode-specific scorer."""

    def __init__(
        self,
        upstream_root: Path,
        *,
        source_revision: str = UPSTREAM_REVISION,
        required_digits: int = 20,
        timeout_s: float = 900.0,
        python_executable: str = sys.executable,
        sage_command: str | None = None,
        evaluator: _Evaluator | None = None,
        allow_unsafe_host_execution: bool = False,
    ) -> None:
        if source_revision != UPSTREAM_REVISION:
            raise ValueError(
                "HorizonMath source_revision must match the adapter's audited revision "
                f"{UPSTREAM_REVISION}"
            )
        if (
            isinstance(required_digits, bool)
            or not isinstance(required_digits, int)
            or required_digits < 1
        ):
            raise ValueError("required_digits must be a positive integer")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        if not isinstance(python_executable, str) or not python_executable.strip():
            raise ValueError("python_executable must be a non-empty string")
        if not isinstance(allow_unsafe_host_execution, bool):
            raise TypeError("allow_unsafe_host_execution must be boolean")
        if evaluator is None and not allow_unsafe_host_execution:
            raise ValueError(
                "HorizonMath official evaluation executes candidate Python on the host; "
                "set allow_unsafe_host_execution=true only inside a disposable external sandbox"
            )
        resolved_sage_command = _validated_sage_command(sage_command)
        resolved_root = upstream_root.resolve()
        source_revision_verified = audit_git_checkout(
            resolved_root,
            expected_revision=UPSTREAM_REVISION,
            relevant_paths=_AUDITED_EVALUATOR_PATHS,
        )
        if evaluator is None and not source_revision_verified:
            raise ValueError(
                "HorizonMath official evaluation requires an attested Git checkout at the "
                "pinned source revision"
            )
        records, catalog_sha256 = _load_problem_records(resolved_root)
        self._problems = {record["id"]: record for record in records}
        self._catalog_sha256 = catalog_sha256
        self._baselines_sha256 = _required_file_sha256(resolved_root / "data" / "baselines.json")
        self._upstream_root = resolved_root
        self._source_revision = source_revision
        self._source_revision_verified = source_revision_verified
        self._required_digits = required_digits
        self._timeout_s = timeout_s
        self._sage_command = resolved_sage_command
        self._candidate_execution = (
            "official_evaluator_on_host" if evaluator is None else "injected_evaluator"
        )
        self._allow_unsafe_host_execution = allow_unsafe_host_execution
        if evaluator is None:
            self._evaluator = _OfficialEvaluator(
                resolved_root,
                required_digits=required_digits,
                timeout_s=timeout_s,
                python_executable=python_executable.strip(),
                sage_command=resolved_sage_command,
            )
        else:
            self._evaluator = evaluator

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        task_id = _request_task_id(request.metadata)
        try:
            problem = self._problems[task_id]
        except KeyError as exc:
            raise ValueError(f"unknown HorizonMath task_id {task_id!r}") from exc
        if request.problem != problem["prompt"]:
            raise ValueError(f"HorizonMath request problem does not match catalog task {task_id!r}")

        mode = problem["evaluation_mode"]
        self._assert_upstream_unchanged()
        try:
            raw_result = self._evaluator(
                task_id=task_id,
                candidate=request.candidate,
                evaluation_mode=mode,
            )
        finally:
            self._assert_upstream_unchanged()
        result = _json_mapping(raw_result, where="HorizonMath evaluator result")
        reported_task_id = result.get("problem_id")
        if reported_task_id is not None and reported_task_id != task_id:
            raise HorizonMathEvaluationError(
                f"HorizonMath evaluator changed task identity to {reported_task_id!r}"
            )
        details = _project_result(
            task_id=task_id,
            mode=mode,
            result=result,
            source_revision=self._source_revision,
            required_digits=self._required_digits,
            timeout_s=self._timeout_s,
            catalog_sha256=self._catalog_sha256,
            baselines_sha256=self._baselines_sha256,
            source_revision_verified=self._source_revision_verified,
            sage_command=self._sage_command,
            candidate_execution=self._candidate_execution,
            allow_unsafe_host_execution=self._allow_unsafe_host_execution,
        )
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass" if details["valid"] else "fail",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=_feedback(task_id, mode, details),
            details=details,
            trust_level=0,
            false_positive_risk=1.0,
        )

    def _assert_upstream_unchanged(self) -> None:
        catalog = _required_file_sha256(self._upstream_root / "data" / "problems_full.json")
        baselines = _required_file_sha256(self._upstream_root / "data" / "baselines.json")
        if catalog != self._catalog_sha256 or baselines != self._baselines_sha256:
            raise HorizonMathEvaluationError(
                "HorizonMath catalog or baselines changed after verifier creation"
            )
        if self._source_revision_verified:
            try:
                source_revision_verified = audit_git_checkout(
                    self._upstream_root,
                    expected_revision=UPSTREAM_REVISION,
                    relevant_paths=_AUDITED_EVALUATOR_PATHS,
                )
            except (RuntimeError, ValueError) as exc:
                raise HorizonMathEvaluationError(
                    "HorizonMath evaluator checkout changed after verifier creation"
                ) from exc
            if not source_revision_verified:
                raise HorizonMathEvaluationError(
                    "HorizonMath evaluator checkout is no longer attestable"
                )


def create_verifier(config: Mapping[str, Any]) -> Verifier:
    """Create a HorizonMath verifier for the custom-verifier registry."""

    resolved = _VerifierConfig.from_mapping(config)
    return HorizonMathVerifier(
        resolved.upstream_root,
        source_revision=resolved.source_revision,
        required_digits=resolved.required_digits,
        timeout_s=resolved.timeout_s,
        python_executable=resolved.python_executable,
        sage_command=resolved.sage_command,
        allow_unsafe_host_execution=resolved.allow_unsafe_host_execution,
    )


def _project_result(
    *,
    task_id: str,
    mode: str,
    result: dict[str, Any],
    source_revision: str,
    required_digits: int,
    timeout_s: float,
    catalog_sha256: str,
    baselines_sha256: str,
    source_revision_verified: bool,
    sage_command: str | None,
    candidate_execution: str,
    allow_unsafe_host_execution: bool,
) -> dict[str, Any]:
    metrics = dict(result)
    baseline = metrics.pop("baseline_comparison", None)
    if baseline is not None:
        baseline = _json_mapping(baseline, where="HorizonMath baseline_comparison")

    if mode == "ground_truth_computable":
        benchmark_success = _required_bool(result, "success")
        matching_digits = _optional_number(result.get("matching_digits"), "matching_digits")
        valid = matching_digits is not None or benchmark_success
        raw_score: int | float | None = (
            matching_digits if matching_digits is not None else float(benchmark_success)
        )
        score = float(raw_score) if valid else None
    elif mode == "benchmark_best_known":
        valid = _required_bool(result, "valid")
        comparison_result = baseline.get("result") if baseline is not None else None
        benchmark_success = valid and comparison_result == "beats_baseline"
        achieved = None if baseline is None else baseline.get("achieved_value")
        raw_score = _optional_number(achieved, "baseline_comparison.achieved_value")
        direction = None if baseline is None else baseline.get("direction")
        if not valid or raw_score is None:
            score = None
        elif direction == "minimize":
            score = -float(raw_score)
        elif direction == "maximize":
            score = float(raw_score)
        else:
            score = None
    elif mode == "new_construction":
        valid = _required_bool(result, "valid")
        benchmark_success = valid
        raw_score = float(valid)
        score = float(valid) if valid else None
    else:  # Catalog validation makes this unreachable, but keep failures local.
        raise HorizonMathEvaluationError(f"unsupported HorizonMath mode {mode!r}")

    details = {
        "benchmark": "horizon_math",
        "task_id": task_id,
        "valid": valid,
        "benchmark_success": benchmark_success,
        "raw_score": raw_score,
        "score": score,
        "score_direction": "maximize",
        "metrics": metrics,
        "baseline": baseline,
        "source_revision": source_revision,
        "dataset_provenance": {
            "catalog_sha256": catalog_sha256,
            "baselines_sha256": baselines_sha256,
        },
        "evaluation_settings": {
            "evaluation_mode": mode,
            "required_digits": required_digits,
            "timeout_s": timeout_s,
            "source_revision_verified": source_revision_verified,
            "sage_command": sage_command,
            "candidate_execution": candidate_execution,
            "allow_unsafe_host_execution": allow_unsafe_host_execution,
        },
    }
    return details


def _feedback(task_id: str, mode: str, details: Mapping[str, Any]) -> str:
    validity = "VALID" if details["valid"] else "INVALID"
    benchmark_status = "PASS" if details["benchmark_success"] else "FAIL"
    parts = [
        f"HorizonMath {task_id} ({mode}): {validity}",
        f"benchmark_success={benchmark_status}",
    ]
    raw_score = details.get("raw_score")
    if raw_score is not None:
        parts.append(f"raw_score={raw_score}")
    baseline = details.get("baseline")
    if isinstance(baseline, Mapping):
        comparison = baseline.get("result")
        baseline_value = baseline.get("baseline_value")
        direction = baseline.get("direction")
        parts.append(f"baseline={comparison} ({baseline_value}, {direction})")
    metrics = details.get("metrics")
    if isinstance(metrics, Mapping):
        message = metrics.get("error_message") or metrics.get("validator_message")
        if isinstance(message, str) and message.strip():
            parts.append(message.strip())
    return "; ".join(parts)


def _json_mapping(value: object, *, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise HorizonMathEvaluationError(f"{where} must be an object")
    try:
        encoded = json.dumps(dict(value), allow_nan=False)
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise HorizonMathEvaluationError(f"{where} must contain finite JSON values") from exc
    if not isinstance(decoded, dict):
        raise HorizonMathEvaluationError(f"{where} must be an object")
    return decoded


def _request_task_id(metadata: Mapping[str, Any]) -> str:
    task_id = metadata.get("task_id")
    workflow_input_id = metadata.get("workflow_input_id")
    for name, value in (("task_id", task_id), ("workflow_input_id", workflow_input_id)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"HorizonMath {name} must be a non-empty string")
    if isinstance(task_id, str) and isinstance(workflow_input_id, str):
        if task_id.strip() != workflow_input_id.strip():
            raise ValueError("HorizonMath task_id does not match workflow_input_id")
    resolved = task_id if isinstance(task_id, str) else workflow_input_id
    if not isinstance(resolved, str):
        raise ValueError(
            "HorizonMath VerificationRequest metadata needs task_id or workflow_input_id"
        )
    return resolved.strip()


def _required_bool(result: Mapping[str, Any], name: str) -> bool:
    value = result.get(name)
    if not isinstance(value, bool):
        raise HorizonMathEvaluationError(f"HorizonMath evaluator field {name!r} must be boolean")
    return value


def _optional_number(value: object, name: str) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise HorizonMathEvaluationError(f"HorizonMath evaluator field {name!r} must be finite")
    return value


def _validated_sage_command(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("HorizonMath sage_command must be a non-empty command string")
    try:
        arguments = shlex.split(value)
    except ValueError as exc:
        raise ValueError("HorizonMath sage_command must be a valid command string") from exc
    if not arguments or any("\0" in argument for argument in arguments):
        raise ValueError("HorizonMath sage_command must be a valid command string")
    executable = shutil.which(arguments[0])
    if executable is None:
        raise ValueError(f"HorizonMath sage_command executable was not found: {arguments[0]!r}")
    return shlex.join((str(Path(executable).absolute()), *arguments[1:]))


__all__ = [
    "HorizonMathEvaluationError",
    "HorizonMathVerifier",
    "create_verifier",
]
