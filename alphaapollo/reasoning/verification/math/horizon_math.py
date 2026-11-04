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

from alphadiana.data_preprocess.math.horizon_math.problem import (
    UPSTREAM_REVISION,
    HorizonMathDataError,
    _load_problem_records,
    _required_file_sha256,
)

from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from alphaapollo.reasoning.verification.math.horizon_diagnostics import result_diagnostics
from alphaapollo.reasoning.verification.math.support import (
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
_SAGE_TASK_INDICES = {
    "elliptic_curve_rank_30": 35,
    "elliptic_curve_rank_torsion_z7z": 36,
    "inverse_galois_m23": 96,
    "inverse_galois_suzuki": 97,
}
_SAGE_PREFLIGHT_TIMEOUT_S = 5.0
_SAGE_PREFLIGHT_MARKER = "alphaapollo-horizon-math-sage-ready"
# The official entry point imports provider SDKs and scientific libraries.
# Allow cold startup inside an external sandbox while still bounding readiness.
_EVALUATOR_PREFLIGHT_TIMEOUT_S = 30.0
_EVALUATOR_PREFLIGHT_MARKER = "alphaapollo-horizon-math-evaluator-ready"
_EVALUATOR_MINIMUM_PYTHON = (3, 12)
_PYTHON_MODULE_TASKS = {
    "lattice_packing_dim12": (65, ("cysignals", "fpylll", "fpylll.fplll.gso")),
}
_PYTHON_MODULE_PREFLIGHT_TIMEOUT_S = 5.0
_PYTHON_MODULE_PREFLIGHT_MARKER = "alphaapollo-horizon-math-python-modules-ready"
_SAGE_INFRASTRUCTURE_MESSAGE_PREFIXES = (
    "computation timed out",
    "execution error:",
    "sagemath error:",
    "unexpected output:",
)
_CANDIDATE_ERROR_TYPES = frozenset({"comparison", "execution", "extraction"})
_INFRASTRUCTURE_ERROR_TYPES = frozenset({"no_ground_truth", "no_validator", "validation"})


class HorizonMathEvaluationError(RuntimeError):
    """The official HorizonMath evaluator could not produce a trustworthy result."""


class HorizonMathSetupError(HorizonMathEvaluationError):
    """A selected task cannot be evaluated in the configured environment."""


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

    def preflight(self, *, task_id: str, task_index: int, mechanism: str) -> None:
        """Prove that the configured Python can start this evaluator path."""

        validator_path = (
            self._upstream_root / "validators" / f"{task_id}.py"
            if mechanism in {"objective", "binary"}
            else None
        )
        _probe_official_evaluator(
            self._python_executable,
            self._entrypoint,
            upstream_root=self._upstream_root,
            validator_path=validator_path,
            task_id=task_id,
            task_index=task_index,
            modules=_mandatory_evaluator_modules(mechanism),
        )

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
        self._task_indices = {record["id"]: index for index, record in enumerate(records)}
        self._catalog_sha256 = catalog_sha256
        self._baselines_sha256 = _required_file_sha256(resolved_root / "data" / "baselines.json")
        self._upstream_root = resolved_root
        self._source_revision = source_revision
        self._source_revision_verified = source_revision_verified
        self._required_digits = required_digits
        self._timeout_s = timeout_s
        self._python_executable = python_executable.strip()
        self._sage_command = resolved_sage_command
        self._candidate_execution = (
            "official_evaluator_on_host" if evaluator is None else "injected_evaluator"
        )
        self._allow_unsafe_host_execution = allow_unsafe_host_execution
        if evaluator is None:
            official_evaluator = _OfficialEvaluator(
                resolved_root,
                required_digits=required_digits,
                timeout_s=timeout_s,
                python_executable=python_executable.strip(),
                sage_command=resolved_sage_command,
            )
            self._official_evaluator: _OfficialEvaluator | None = official_evaluator
            self._evaluator = official_evaluator
        else:
            self._official_evaluator = None
            self._evaluator = evaluator

    def preflight(self, task_id: str) -> None:
        """Validate one exact task and its evaluator dependencies without scoring it.

        Callers that select a task dynamically must call this method before starting
        the Solver. ``verify_batch`` repeats the check as defense in depth, but by
        then a Solver may already have run.
        """

        resolved_task_id = _validated_task_id(task_id)
        if resolved_task_id not in self._problems:
            raise ValueError(f"unknown HorizonMath task_id {resolved_task_id!r}")
        mechanism = _verification_mechanism(self._problems[resolved_task_id])
        self._assert_upstream_unchanged()
        if self._official_evaluator is not None:
            self._official_evaluator.preflight(
                task_id=resolved_task_id,
                task_index=self._task_indices[resolved_task_id],
                mechanism=mechanism,
            )
        sage_task_index = _SAGE_TASK_INDICES.get(resolved_task_id)
        if sage_task_index is not None:
            if self._sage_command is None:
                raise _sage_setup_error(
                    resolved_task_id,
                    sage_task_index,
                    "no explicit sage_command was configured",
                )
            _probe_sage_command(
                self._sage_command,
                task_id=resolved_task_id,
                task_index=sage_task_index,
            )
        python_requirement = _PYTHON_MODULE_TASKS.get(resolved_task_id)
        if self._official_evaluator is None and python_requirement is not None:
            task_index, modules = python_requirement
            _probe_python_modules(
                self._python_executable,
                modules,
                task_id=resolved_task_id,
                task_index=task_index,
            )

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        task_id = _request_task_id(request.metadata)
        self.preflight(task_id)
        problem = self._problems[task_id]
        if request.problem != problem["prompt"]:
            raise ValueError(f"HorizonMath request problem does not match catalog task {task_id!r}")

        mode = problem["evaluation_mode"]
        mechanism = _verification_mechanism(problem)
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
        _raise_evaluator_infrastructure_failure(task_id, result)
        details = _project_result(
            task_id=task_id,
            mode=mode,
            mechanism=mechanism,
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
    mechanism: str,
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
        "diagnostics": result_diagnostics(
            task_id=task_id, mechanism=mechanism, metrics=metrics, baseline=baseline
        ),
        "source_revision": source_revision,
        "dataset_provenance": {
            "catalog_sha256": catalog_sha256,
            "baselines_sha256": baselines_sha256,
        },
        "evaluation_settings": {
            "evaluation_mode": mode,
            "verification_mechanism": mechanism,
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
    metrics = details.get("metrics")
    error_type = metrics.get("error_type") if isinstance(metrics, Mapping) else None
    normalized_error = error_type.strip().lower() if isinstance(error_type, str) else None
    if not details["valid"] and normalized_error in {"execution", "extraction"}:
        validity = f"CANDIDATE_ERROR[{normalized_error}]"
    else:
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
    if isinstance(metrics, Mapping):
        message = metrics.get("error_message") or metrics.get("validator_message")
        if isinstance(message, str) and message.strip():
            parts.append(message.strip())
    diagnostics = details.get("diagnostics")
    if isinstance(diagnostics, Mapping):
        parts.extend(f"INTERPRETATION: {warning}" for warning in diagnostics["warnings"])
        scope = diagnostics.get("reported_scope")
        if isinstance(scope, Mapping):
            parts.append(f"diagnostic_scope={scope['value']} (minimize; not an official score)")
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


def _validated_task_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("HorizonMath task_id must be a non-empty string")
    return value.strip()


def _verification_mechanism(problem: Mapping[str, Any]) -> str:
    mode = problem.get("evaluation_mode")
    output_type = problem.get("output_type")
    if mode == "ground_truth_computable":
        if output_type == "constant":
            return "numeric_constant"
        if output_type == "function":
            return "numeric_function"
        raise HorizonMathEvaluationError(
            "HorizonMath ground_truth_computable tasks must have constant or function output"
        )
    if mode == "benchmark_best_known":
        return "objective"
    if mode == "new_construction":
        return "binary"
    raise HorizonMathEvaluationError(f"unsupported HorizonMath mode {mode!r}")


def _mandatory_evaluator_modules(mechanism: str) -> tuple[str, ...]:
    """Return imports performed independently of the selected validator."""

    modules = ["mpmath"]
    if mechanism in {"objective", "binary"}:
        # The official JSON construction transport imports these before it calls
        # proposed_solution(), independently of the candidate's own imports.
        modules.extend(("networkx", "sympy"))
    return tuple(modules)


def _raise_evaluator_infrastructure_failure(
    task_id: str,
    result: Mapping[str, Any],
) -> None:
    error_type = result.get("error_type")
    if error_type is not None and not isinstance(error_type, str):
        raise HorizonMathEvaluationError(
            "HorizonMath evaluator field 'error_type' must be a string or null"
        )
    normalized_error = error_type.strip().lower() if isinstance(error_type, str) else None
    if normalized_error in _INFRASTRUCTURE_ERROR_TYPES:
        message = result.get("error_message")
        description = (
            message.strip() if isinstance(message, str) and message.strip() else error_type
        )
        raise HorizonMathEvaluationError(
            f"HorizonMath evaluator infrastructure failure for task {task_id!r}: {description}; "
            "no candidate validity judgment or score was produced"
        )
    if normalized_error is not None and normalized_error not in _CANDIDATE_ERROR_TYPES:
        raise HorizonMathEvaluationError(
            f"HorizonMath evaluator returned unsupported error_type {error_type!r} for task "
            f"{task_id!r}; no candidate validity judgment or score was produced"
        )

    validator_message = result.get("validator_message")
    if not isinstance(validator_message, str):
        return
    normalized_message = validator_message.strip().lower()
    if "sagemath not found" in normalized_message:
        task_index = _SAGE_TASK_INDICES.get(task_id)
        if task_index is not None:
            raise _sage_setup_error(
                task_id,
                task_index,
                "the official validator could not start SageMath",
            )
        raise HorizonMathSetupError(
            f"HorizonMath task {task_id!r} evaluator setup failure at pinned revision "
            f"{UPSTREAM_REVISION}: the official validator could not start SageMath; "
            "configure verifier option sage_command with an explicit Sage executable; "
            "no candidate was evaluated"
        )
    if task_id in _SAGE_TASK_INDICES and normalized_message.startswith(
        _SAGE_INFRASTRUCTURE_MESSAGE_PREFIXES
    ):
        raise HorizonMathEvaluationError(
            f"HorizonMath Sage validator infrastructure failure for task {task_id!r}: "
            f"{validator_message.strip()}; no candidate validity judgment or score was produced"
        )
    if normalized_message.startswith(("validator timed out", "validator subprocess error")):
        raise HorizonMathEvaluationError(
            f"HorizonMath evaluator infrastructure failure for task {task_id!r}: "
            f"{validator_message.strip()}; no candidate validity judgment or score was produced"
        )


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


def _probe_official_evaluator(
    python_executable: str,
    entrypoint: Path,
    *,
    upstream_root: Path,
    validator_path: Path | None,
    task_id: str,
    task_index: int,
    modules: Sequence[str],
) -> None:
    probe = "\n".join(
        (
            "import importlib",
            "import sys",
            "from pathlib import Path",
            "scripts = Path(sys.argv[1]).resolve()",
            "expected = Path(sys.argv[2]).resolve()",
            "upstream_root = Path(sys.argv[3]).resolve()",
            "validator_path = sys.argv[4]",
            "sys.path.insert(0, str(upstream_root))",
            "sys.path.insert(0, str(scripts))",
            "module = importlib.import_module('evaluate')",
            "if Path(module.__file__).resolve() != expected:",
            "    raise RuntimeError('imported an unexpected evaluator module')",
            f"mandatory_modules = {tuple(modules)!r}",
            "for module_name in mandatory_modules:",
            "    importlib.import_module(module_name)",
            "if validator_path:",
            "    expected_validator = Path(validator_path).resolve()",
            "    validator = importlib.import_module(f'validators.{expected_validator.stem}')",
            "    imported_path = getattr(validator, '__file__', None)",
            "    if imported_path is None or Path(imported_path).resolve() != expected_validator:",
            "        raise RuntimeError('imported an unexpected validator module')",
            "    if not callable(getattr(validator, 'validate', None)):",
            "        raise RuntimeError('selected validator does not expose callable validate')",
            f"minimum_python = {_EVALUATOR_MINIMUM_PYTHON!r}",
            "if sys.version_info[:2] < minimum_python:",
            "    required = '.'.join(str(part) for part in minimum_python)",
            "    actual = '.'.join(str(part) for part in sys.version_info[:2])",
            "    raise RuntimeError(f'HorizonMath requires Python >= {required}; got {actual}')",
            f"print({_EVALUATOR_PREFLIGHT_MARKER!r})",
        )
    )
    with tempfile.TemporaryDirectory(
        prefix="alphaapollo-horizon-math-evaluator-preflight-"
    ) as directory:
        workspace = Path(directory)
        try:
            completed = run_candidate_process(
                [
                    python_executable,
                    "-c",
                    probe,
                    str(entrypoint.parent),
                    str(entrypoint),
                    str(upstream_root),
                    "" if validator_path is None else str(validator_path),
                ],
                cwd=workspace,
                timeout_s=_EVALUATOR_PREFLIGHT_TIMEOUT_S,
                env=candidate_process_environment(workspace),
            )
        except subprocess.TimeoutExpired as exc:
            raise _evaluator_python_setup_error(
                task_id,
                task_index,
                "the configured evaluator Python did not finish the startup probe within "
                f"{_EVALUATOR_PREFLIGHT_TIMEOUT_S:.1f}s",
            ) from exc
        except OSError as exc:
            raise _evaluator_python_setup_error(
                task_id,
                task_index,
                f"the configured evaluator Python could not be started: {exc}",
            ) from exc
    if completed.returncode != 0:
        stderr = completed.stderr.strip()[-500:]
        raise _evaluator_python_setup_error(
            task_id,
            task_index,
            f"the official evaluator startup probe exited {completed.returncode}: "
            f"{stderr or 'no stderr'}",
        )
    if _EVALUATOR_PREFLIGHT_MARKER not in completed.stdout.splitlines():
        raise _evaluator_python_setup_error(
            task_id,
            task_index,
            "the configured evaluator Python did not execute the startup probe",
        )


def _probe_sage_command(command: str, *, task_id: str, task_index: int) -> None:
    arguments = shlex.split(command)
    probe = (
        f"from sage.all import ZZ; assert ZZ(2) + ZZ(2) == ZZ(4); print({_SAGE_PREFLIGHT_MARKER!r})"
    )
    with tempfile.TemporaryDirectory(
        prefix="alphaapollo-horizon-math-sage-preflight-"
    ) as directory:
        workspace = Path(directory)
        try:
            completed = run_candidate_process(
                [*arguments, "-c", probe],
                cwd=workspace,
                timeout_s=_SAGE_PREFLIGHT_TIMEOUT_S,
                env=candidate_process_environment(workspace),
            )
        except subprocess.TimeoutExpired as exc:
            raise _sage_setup_error(
                task_id,
                task_index,
                f"sage_command did not finish a trivial probe within "
                f"{_SAGE_PREFLIGHT_TIMEOUT_S:.1f}s",
            ) from exc
        except OSError as exc:
            raise _sage_setup_error(
                task_id,
                task_index,
                f"sage_command could not be started: {exc}",
            ) from exc
    if completed.returncode != 0:
        stderr = completed.stderr.strip()[-500:]
        raise _sage_setup_error(
            task_id,
            task_index,
            f"sage_command failed a trivial probe with exit {completed.returncode}: "
            f"{stderr or 'no stderr'}",
        )
    if _SAGE_PREFLIGHT_MARKER not in completed.stdout.splitlines():
        raise _sage_setup_error(
            task_id,
            task_index,
            "sage_command did not execute the configured trivial probe",
        )


def _probe_python_modules(
    python_executable: str,
    modules: Sequence[str],
    *,
    task_id: str,
    task_index: int,
) -> None:
    imports = "; ".join(f"import {module}" for module in modules)
    probe = f"{imports}; print({_PYTHON_MODULE_PREFLIGHT_MARKER!r})"
    with tempfile.TemporaryDirectory(
        prefix="alphaapollo-horizon-math-module-preflight-"
    ) as directory:
        workspace = Path(directory)
        try:
            completed = run_candidate_process(
                [python_executable, "-c", probe],
                cwd=workspace,
                timeout_s=_PYTHON_MODULE_PREFLIGHT_TIMEOUT_S,
                env=candidate_process_environment(workspace),
            )
        except subprocess.TimeoutExpired as exc:
            raise _python_module_setup_error(
                task_id,
                task_index,
                modules,
                f"the configured evaluator Python did not finish the import probe within "
                f"{_PYTHON_MODULE_PREFLIGHT_TIMEOUT_S:.1f}s",
            ) from exc
        except OSError as exc:
            raise _python_module_setup_error(
                task_id,
                task_index,
                modules,
                f"the configured evaluator Python could not be started: {exc}",
            ) from exc
    if completed.returncode != 0:
        stderr = completed.stderr.strip()[-500:]
        raise _python_module_setup_error(
            task_id,
            task_index,
            modules,
            f"the dependency import probe exited {completed.returncode}: {stderr or 'no stderr'}",
        )
    if _PYTHON_MODULE_PREFLIGHT_MARKER not in completed.stdout.splitlines():
        raise _python_module_setup_error(
            task_id,
            task_index,
            modules,
            "the configured evaluator Python did not execute the dependency import probe",
        )


def _sage_setup_error(task_id: str, task_index: int, reason: str) -> HorizonMathSetupError:
    return HorizonMathSetupError(
        f"HorizonMath task {task_index} ({task_id!r}) setup failure at pinned revision "
        f"{UPSTREAM_REVISION}: SageMath is required but {reason}; configure verifier option "
        "sage_command with an explicit Sage executable (for example, /path/to/sage); "
        "no candidate was evaluated"
    )


def _evaluator_python_setup_error(
    task_id: str,
    task_index: int,
    reason: str,
) -> HorizonMathSetupError:
    return HorizonMathSetupError(
        f"HorizonMath task {task_index} ({task_id!r}) setup failure at pinned revision "
        f"{UPSTREAM_REVISION}: {reason}; install the pinned HorizonMath dependencies and "
        "configure python_executable to that environment or its external sandbox wrapper; "
        "no candidate was evaluated"
    )


def _python_module_setup_error(
    task_id: str,
    task_index: int,
    modules: Sequence[str],
    reason: str,
) -> HorizonMathSetupError:
    dependencies = ", ".join(modules)
    return HorizonMathSetupError(
        f"HorizonMath task {task_index} ({task_id!r}) setup failure at pinned revision "
        f"{UPSTREAM_REVISION}: evaluator dependencies {dependencies} are required but {reason}; "
        "install the pinned HorizonMath dependencies in python_executable; "
        "no candidate was evaluated"
    )


__all__ = [
    "HorizonMathEvaluationError",
    "HorizonMathSetupError",
    "HorizonMathVerifier",
    "create_verifier",
]
