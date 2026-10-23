"""Correctness-gated speedup verification through the official AlgoTune evaluator."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.data_preprocess.math.algotune import (
    BENCHMARK_NAME,
    SOURCE_REVISION,
    load_tasks,
    validate_task_id,
)
from alphaapollo.data_preprocess.math.task import MathTask, bind_math_task
from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from alphaapollo.reasoning.verification.math.support import (
    audit_git_checkout,
    candidate_process_environment,
    run_candidate_process,
)

_MODEL_NAME = "alphaapollo"
_FENCED_CODE = re.compile(r"```(?:python|py)?[^\n]*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_DATASET_FILENAME = re.compile(
    r"^(?P<task>.+)_T(?P<time>\d+)ms_n(?P<n>\d+)_size(?P<size>\d+)_"
    r"(?P<subset>train|test)\.jsonl$"
)
_AUDITED_SOURCE_PATHS = ("AlgoTuneTasks", "AlgoTuner", "scripts/evaluate_results.py")
_PROVENANCE_FIELDS = (
    "source_revision",
    "source_path",
    "description_sha256",
    "implementation_sha256",
    "score_direction",
)

DatasetProvenanceResolver = Callable[[str], Mapping[str, Any]]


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
        task_inputs: Mapping[str, MathTask],
        source_revision: str = SOURCE_REVISION,
        evaluation_settings: Mapping[str, Any] | None = None,
        dataset_provenance: DatasetProvenanceResolver | None = None,
    ) -> None:
        if source_revision != SOURCE_REVISION:
            raise ValueError(f"AlgoTune adapter supports source revision {SOURCE_REVISION} only")
        if not isinstance(task_inputs, Mapping) or not task_inputs:
            raise ValueError("task_inputs must contain at least one AlgoTune task")
        checked_inputs: dict[str, MathTask] = {}
        for task_id, task_input in task_inputs.items():
            validated_id = validate_task_id(task_id)
            try:
                task = bind_math_task(task_input)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"task_inputs contains an invalid task for {validated_id!r}"
                ) from exc
            if task.input_id != validated_id:
                raise ValueError(f"task_inputs contains an invalid task for {validated_id!r}")
            if task.metadata.get("source_revision") != source_revision:
                raise ValueError(f"task_inputs contains mismatched provenance for {validated_id!r}")
            checked_inputs[validated_id] = task
        self._task_inputs = checked_inputs
        self._evaluator = evaluator
        self._source_revision = source_revision
        self._evaluation_settings = dict(evaluation_settings or {})
        if dataset_provenance is not None and not callable(dataset_provenance):
            raise TypeError("dataset_provenance must be callable when provided")
        self._dataset_provenance = dataset_provenance

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        return [self._verify(request) for request in requests]

    def preflight(self, task_id: str) -> Mapping[str, Any]:
        """Bind one selected task and its official data without scoring it.

        This check deliberately does not import the task implementation or probe
        its task-specific interpreter dependencies. The official evaluator remains
        the authority for those dependencies when the candidate is scored.
        """

        selected = validate_task_id(task_id)
        try:
            task = self._task_inputs[selected]
        except KeyError as exc:
            raise ValueError(f"unknown AlgoTune task_id {selected!r}") from exc
        return {
            "benchmark": BENCHMARK_NAME,
            "task_id": selected,
            "score_direction": task.metadata["score_direction"],
            "source_revision": self._source_revision,
            "dataset_provenance": self._resolve_dataset_provenance(selected),
            "task_interpreter_dependencies_checked": False,
            "status": "ready",
        }

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        task_id = _request_task_id(request.metadata)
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
        provenance: dict[str, Any] = {}
        try:
            provenance = self._resolve_dataset_provenance(task_id)
            try:
                correct, speedup, feedback = self._evaluator.evaluate(task_id, solver_source)
                correct, speedup, feedback = _validated_evaluation(correct, speedup, feedback)
            finally:
                confirmed = self._resolve_dataset_provenance(task_id)
                if confirmed != provenance:
                    raise RuntimeError("AlgoTune dataset provenance changed during evaluation")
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
                dataset_provenance=provenance,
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
                dataset_provenance=provenance,
            )

        return self._result(
            request,
            task_id=task_id,
            verdict="fail",
            correct=False,
            speedup=None,
            feedback=feedback or "The candidate did not pass AlgoTune's correctness checks.",
            error=None,
            dataset_provenance=provenance,
        )

    def _resolve_dataset_provenance(self, task_id: str) -> dict[str, Any]:
        if self._dataset_provenance is None:
            return {}
        value = self._dataset_provenance(task_id)
        if not isinstance(value, Mapping):
            raise TypeError("AlgoTune dataset_provenance must return a mapping")
        try:
            encoded = json.dumps(dict(value), allow_nan=False)
            decoded = json.loads(encoded)
        except (TypeError, ValueError) as exc:
            raise ValueError("AlgoTune dataset provenance must contain finite JSON values") from exc
        if not isinstance(decoded, dict):
            raise TypeError("AlgoTune dataset_provenance must return an object")
        return decoded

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
        dataset_provenance: Mapping[str, Any],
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
                "dataset_provenance": dict(dataset_provenance),
                "evaluation_settings": self._evaluation_settings,
            },
            trust_level=0,
            false_positive_risk=1.0,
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
        self._assert_source_unchanged()
        try:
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
                completed = run_candidate_process(
                    command,
                    cwd=self._upstream_root,
                    timeout_s=self._timeout_s,
                    env={
                        **candidate_process_environment(run_root),
                        # Evaluation must use the configured, provenance-bound data
                        # rather than a moving Hugging Face cache or network fetch.
                        "ALGOTUNE_HF_DISABLE": "1",
                        "DATA_DIR": str(self._data_dir),
                    },
                )
                if completed.returncode != 0:
                    diagnostic = _diagnostic(completed.stderr, completed.stdout)
                    raise RuntimeError(
                        f"official evaluator exited with code {completed.returncode}: {diagnostic}"
                    )
                return _read_official_result(output_path, task_id)
        finally:
            self._assert_source_unchanged()

    def _assert_source_unchanged(self) -> None:
        try:
            source_revision_verified = audit_git_checkout(
                self._upstream_root,
                expected_revision=SOURCE_REVISION,
                relevant_paths=_AUDITED_SOURCE_PATHS,
            )
        except ValueError as exc:
            raise RuntimeError("AlgoTune evaluator checkout changed after setup") from exc
        if not source_revision_verified:
            raise RuntimeError("AlgoTune evaluator checkout is no longer attestable")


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
        "allow_unsafe_host_execution",
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"unknown AlgoTune verifier config fields: {sorted(unknown)}")
    allow_unsafe_host_execution = config.get("allow_unsafe_host_execution", False)
    if not isinstance(allow_unsafe_host_execution, bool):
        raise TypeError("AlgoTune allow_unsafe_host_execution must be boolean")
    if not allow_unsafe_host_execution:
        raise ValueError(
            "AlgoTune official evaluation executes candidate Python on the host; set "
            "allow_unsafe_host_execution=true only inside a disposable external sandbox"
        )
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
        relevant_paths=_AUDITED_SOURCE_PATHS,
    )
    if not source_revision_verified:
        raise ValueError(
            "AlgoTune official evaluation requires an attested Git checkout at the pinned "
            "source revision"
        )
    evaluator = _OfficialAlgoTuneEvaluator(
        upstream_root=upstream_root,
        data_dir=data_dir,
        generation_file=generation_file,
        timeout_s=timeout_s,
        python_executable=python_executable,
    )
    dataset_provenance = _OfficialDatasetProvenance(
        data_dir=data_dir,
        generation_file=generation_file,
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
            "candidate_execution": "official_evaluator_on_host",
            "allow_unsafe_host_execution": allow_unsafe_host_execution,
        },
        dataset_provenance=dataset_provenance.bind,
    )


class _OfficialDatasetProvenance:
    """Bind one manifest and each lazily selected task dataset by content."""

    def __init__(self, *, data_dir: Path, generation_file: Path) -> None:
        self._data_dir = data_dir.resolve()
        self._generation_file = generation_file.resolve()
        self._generation_sha256, _ = _generation_snapshot(self._generation_file)
        self._task_snapshots: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def bind(self, task_id: str) -> Mapping[str, Any]:
        validated_id = validate_task_id(task_id)
        with self._lock:
            generation_sha256, generation_payload = _generation_snapshot(self._generation_file)
            if generation_sha256 != self._generation_sha256:
                raise RuntimeError("AlgoTune generation manifest changed after verifier creation")
            try:
                task_generation = generation_payload[validated_id]
            except KeyError as exc:
                raise RuntimeError(
                    f"AlgoTune generation manifest has no entry for {validated_id!r}"
                ) from exc
            task_generation_sha256 = hashlib.sha256(
                json.dumps(
                    task_generation,
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            current = _task_data_snapshot(self._data_dir, validated_id)
            bound = self._task_snapshots.setdefault(validated_id, current)
            if current != bound:
                raise RuntimeError(
                    f"AlgoTune data for task {validated_id!r} changed after it was bound"
                )
            return {
                "generation_file_sha256": generation_sha256,
                "generation_task_sha256": task_generation_sha256,
                **bound,
            }


def _generation_snapshot(path: Path) -> tuple[str, dict[str, Any]]:
    data, _ = _stable_file_bytes(path)
    try:
        payload = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"AlgoTune generation manifest is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(payload, dict) or not payload:
        raise ValueError("AlgoTune generation manifest must be a non-empty object")
    return hashlib.sha256(data).hexdigest(), payload


def _task_data_snapshot(data_dir: Path, task_id: str) -> dict[str, Any]:
    jsonl_paths = _evaluator_visible_dataset_files(data_dir, task_id)
    _selected_dataset_files(data_dir, task_id)

    records: dict[str, dict[str, Any]] = {}
    references: set[Path] = set()
    jsonl_records: list[dict[str, Any]] = []
    for path in jsonl_paths:
        record, discovered = _inspect_jsonl(path, data_dir=data_dir)
        records[record["path"]] = record
        jsonl_records.append(record)
        references.update(discovered)
    for path in sorted(references, key=lambda value: _logical_path(value, data_dir)):
        record = _file_record(path, data_dir=data_dir, kind="external")
        records[record["path"]] = record

    ordered = [records[name] for name in sorted(records)]
    task_data_sha256 = hashlib.sha256(
        json.dumps(
            ordered,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return {
        "task_data_sha256": task_data_sha256,
        "task_data_file_count": len(ordered),
        "task_data_total_bytes": sum(record["size_bytes"] for record in ordered),
        "dataset_files": [
            {
                "path": record["path"],
                "sha256": record["sha256"],
                "size_bytes": record["size_bytes"],
            }
            for record in sorted(jsonl_records, key=lambda value: value["path"])
        ],
    }


def _evaluator_visible_dataset_files(data_dir: Path, task_id: str) -> tuple[Path, ...]:
    """Return every task JSONL reachable by the pinned evaluator."""

    nested = data_dir / task_id
    roots = (data_dir, nested) if nested.is_dir() else (data_dir,)
    paths: set[Path] = set()
    for root in roots:
        for path in root.glob(f"{task_id}_T*ms_n*_size*_*.jsonl"):
            match = _DATASET_FILENAME.fullmatch(path.name)
            if path.is_file() and match is not None and match.group("task") == task_id:
                paths.add(path)
    if not paths:
        raise RuntimeError(f"AlgoTune data has no JSONL inputs for task {task_id!r}")
    return tuple(sorted(paths))


def _selected_dataset_files(data_dir: Path, task_id: str) -> tuple[Path, ...]:
    """Validate the pinned evaluator's required test pair and warmup input."""

    nested = data_dir / task_id
    task_root = nested if nested.is_dir() else data_dir
    test_trains = [
        path for path in task_root.glob(f"{task_id}_T*ms_n*_size100_train.jsonl") if path.is_file()
    ]
    selected_train = _highest_n_dataset(test_trains, task_id=task_id, purpose="test split")
    selected_test = selected_train.with_name(
        selected_train.name.replace("_train.jsonl", "_test.jsonl")
    )
    if not selected_test.is_file():
        raise RuntimeError(f"AlgoTune data is missing the test pair for {selected_train.name!r}")

    warmup_candidates: list[Path] = []
    roots = (data_dir, nested) if nested.is_dir() else (data_dir,)
    for root in roots:
        for path in root.glob(f"{task_id}_T*ms_n*_size*_train.jsonl"):
            match = _DATASET_FILENAME.fullmatch(path.name)
            if path.is_file() and match is not None and match.group("task") == task_id:
                warmup_candidates.append(path)
    warmup = _highest_n_dataset(warmup_candidates, task_id=task_id, purpose="warmup")
    return tuple(sorted({selected_train, selected_test, warmup}))


def _highest_n_dataset(paths: Sequence[Path], *, task_id: str, purpose: str) -> Path:
    parsed: list[tuple[int, Path]] = []
    for path in paths:
        match = _DATASET_FILENAME.fullmatch(path.name)
        if match is not None and match.group("task") == task_id:
            parsed.append((int(match.group("n")), path))
    if not parsed:
        raise RuntimeError(f"AlgoTune data has no {purpose} input for task {task_id!r}")
    best_n = max(n for n, _ in parsed)
    best = sorted(path for n, path in parsed if n == best_n)
    if len(best) != 1:
        names = ", ".join(repr(path.name) for path in best)
        raise RuntimeError(
            f"AlgoTune data has ambiguous highest-n {purpose} inputs for {task_id!r}: {names}"
        )
    return best[0]


def _inspect_jsonl(path: Path, *, data_dir: Path) -> tuple[dict[str, Any], set[Path]]:
    before = _file_signature(path)
    digest = hashlib.sha256()
    references: set[Path] = set()
    try:
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                digest.update(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    value = json.loads(raw_line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        f"AlgoTune dataset {path} has invalid JSON on line {line_number}"
                    ) from exc
                for reference in _external_references(value):
                    references.add(
                        _resolve_external_reference(
                            path.parent,
                            reference,
                            data_dir=data_dir,
                        )
                    )
    except OSError as exc:
        raise RuntimeError(f"could not read AlgoTune dataset file {path}: {exc}") from exc
    after = _file_signature(path)
    if after != before:
        raise RuntimeError(f"AlgoTune dataset file changed while being hashed: {path}")
    record = {
        "path": _logical_path(path, data_dir),
        "kind": "jsonl",
        "sha256": digest.hexdigest(),
        "size_bytes": after[2],
    }
    return record, references


def _external_references(value: object) -> tuple[str, ...]:
    found: list[str] = []

    def visit(item: object) -> None:
        if isinstance(item, Mapping):
            kind = item.get("__type__")
            field = (
                "npy_path" if kind == "ndarray_ref" else "bin_path" if kind == "bytes_ref" else None
            )
            if field is not None:
                reference = item.get(field)
                if not isinstance(reference, str) or not reference:
                    raise RuntimeError(f"AlgoTune dataset has an invalid {field} reference")
                found.append(reference)
            for nested in item.values():
                visit(nested)
        elif isinstance(item, list):
            for nested in item:
                visit(nested)

    visit(value)
    return tuple(found)


def _resolve_external_reference(base_dir: Path, reference: str, *, data_dir: Path) -> Path:
    if "\x00" in reference:
        raise RuntimeError("AlgoTune dataset contains a NUL in an external data path")
    raw = Path(reference)
    if raw.is_absolute():
        raise RuntimeError("AlgoTune dataset external data paths must be relative")
    logical = Path(os.path.abspath(base_dir / raw))
    try:
        logical.relative_to(data_dir)
    except ValueError as exc:
        raise RuntimeError("AlgoTune dataset external data path escapes data_dir") from exc
    if logical.is_file():
        return logical
    alternate: Path | None = None
    if logical.suffix == ".bin":
        alternate = logical.with_suffix(".bytes")
    elif logical.suffix == ".bytes":
        alternate = logical.with_suffix(".bin")
    if alternate is not None and alternate.is_file():
        return alternate
    raise RuntimeError(f"AlgoTune dataset external data file is missing: {reference}")


def _file_record(path: Path, *, data_dir: Path, kind: str) -> dict[str, Any]:
    data_digest = hashlib.sha256()
    before = _file_signature(path)
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                data_digest.update(chunk)
    except OSError as exc:
        raise RuntimeError(f"could not read AlgoTune dataset file {path}: {exc}") from exc
    after = _file_signature(path)
    if after != before:
        raise RuntimeError(f"AlgoTune dataset file changed while being hashed: {path}")
    return {
        "path": _logical_path(path, data_dir),
        "kind": kind,
        "sha256": data_digest.hexdigest(),
        "size_bytes": after[2],
    }


def _stable_file_bytes(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    before = _file_signature(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"could not read provenance file {path}: {exc}") from exc
    after = _file_signature(path)
    if after != before:
        raise RuntimeError(f"provenance file changed while being hashed: {path}")
    return data, after


def _file_signature(path: Path) -> tuple[int, int, int, int]:
    try:
        stat = path.stat()
    except OSError as exc:
        raise RuntimeError(f"could not inspect AlgoTune data file {path}: {exc}") from exc
    if not path.is_file():
        raise RuntimeError(f"AlgoTune data input is not a regular file: {path}")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _logical_path(path: Path, data_dir: Path) -> str:
    try:
        return path.relative_to(data_dir).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"AlgoTune data path is outside data_dir: {path}") from exc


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


def _request_task_id(metadata: Mapping[str, Any]) -> str:
    task_id = validate_task_id(metadata.get("task_id"))
    workflow_input_id = metadata.get("workflow_input_id")
    if workflow_input_id is None:
        return task_id
    bound_id = _non_empty_text(workflow_input_id, field="workflow_input_id")
    if bound_id != task_id:
        raise ValueError("AlgoTune task_id does not match workflow_input_id")
    return task_id


def _diagnostic(stderr: str, stdout: str) -> str:
    text = stderr.strip() or stdout.strip() or "no diagnostic output"
    return text[-1000:]
