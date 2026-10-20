"""Lazy ALE-Bench judge adapter for AlphaApollo verification.

The official package owns compilation, execution, validity, and scoring. This
module only projects that result onto AlphaApollo's existing verifier contract.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import tempfile
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.data_preprocess.math.ale_bench import (
    ALE_BENCH_CODE_LANGUAGE,
    ALE_BENCH_SOURCE_REVISION,
    BENCHMARK_NAME,
    _acquire_public_asset_lease,
    load_catalog,
    release_public_asset_directory,
)
from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from alphaapollo.reasoning.verification.math.support import audit_git_checkout
from alphaapollo.workflows.records import WorkflowInput

_ACCEPTED = "ACCEPTED"
_INTERNAL_ERROR = "INTERNAL_ERROR"
_COMPILATION_FAILURES = frozenset(("CE", "COMPILE_ERROR", "COMPILATION_ERROR"))
_RUNTIME_FAILURES = frozenset(
    (
        "MLE",
        "OLE",
        "RE",
        "RUNTIME_ERROR",
        "TLE",
        "TIME_LIMIT_EXCEEDED",
        "MEMORY_LIMIT_EXCEEDED",
        "OUTPUT_LIMIT_EXCEEDED",
    )
)
_EVALUATION_SPLITS = frozenset(("public", "private"))
_SCORE_DIRECTIONS = frozenset(("minimize", "maximize"))
_FENCED_CODE = re.compile(r"```[^\n]*\n(.*?)```", flags=re.DOTALL)
_ALE_DATA_ENV_LOCK = threading.Lock()
_SUPPORTED_TOOLKIT_VERSION = "1.6.1"
_AUDITED_SOURCE_PATHS = ("pyproject.toml", "src/ale_bench")
_TOOLKIT_INSTALL_COMMAND = (
    "python -m pip install "
    '"git+https://github.com/SakanaAI/ALE-Bench.git@'
    f'{ALE_BENCH_SOURCE_REVISION}"'
)
_REQUEST_PROVENANCE_FIELDS = (
    "source_revision",
    "statement_sha256",
    "public_assets",
    "public_assets_sha256",
    "catalog_sha256",
    "archive_sha256",
    "score_direction",
    "code_language",
)

SessionFactory = Callable[[str], tuple[object, str]]
ArchiveDigestResolver = Callable[[str], str]
SourceAudit = Callable[[], None]


class _TemporaryFilesProxy:
    """Keep ALE's module-local temporary extraction inside one owned root."""

    def __init__(self, module: object, root: str) -> None:
        self._module = module
        self._root = root

    def mkdtemp(self, *args: object, **kwargs: object) -> str:
        options = dict(kwargs)
        options.setdefault("dir", self._root)
        mkdtemp = getattr(self._module, "mkdtemp", None)
        if not callable(mkdtemp):
            raise RuntimeError("ale_bench.data.tempfile has no callable mkdtemp")
        return mkdtemp(*args, **options)

    def __getattr__(self, name: str) -> object:
        return getattr(self._module, name)


class _ManagedSession:
    """Delegate to one official session and own its disposable cache root."""

    def __init__(self, session: object, cache: tempfile.TemporaryDirectory[str]) -> None:
        self._session = session
        self._cache = cache
        self._closed = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._session, name)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            close = getattr(self._session, "close", None)
            if callable(close):
                close()
        finally:
            self._cache.cleanup()


class AleBenchVerifier(Verifier):
    """Dispatch a batch of task-bound candidates to isolated official sessions."""

    def __init__(
        self,
        *,
        task_inputs: Sequence[WorkflowInput],
        source_revision: str,
        session_factory: SessionFactory,
        archive_digest: ArchiveDigestResolver | None = None,
        source_audit: SourceAudit | None = None,
        trust_level: int = 0,
        false_positive_risk: float = 1.0,
        evaluation_split: str = "public",
        lite_version: bool = False,
        judge_version: str = "202301",
        num_workers: int = 1,
        reuse_containers: bool = False,
        n_public_cases: int | None = None,
    ) -> None:
        self._source_revision = _source_revision(source_revision)
        if (
            not isinstance(task_inputs, Sequence)
            or isinstance(task_inputs, (str, bytes))
            or not task_inputs
        ):
            raise ValueError("task_inputs must contain at least one ALE-Bench WorkflowInput")
        checked_inputs: dict[str, WorkflowInput] = {}
        for task in task_inputs:
            if not isinstance(task, WorkflowInput):
                raise TypeError("task_inputs must contain WorkflowInput objects")
            task_id = _non_empty_text(task.input_id, where="task input_id")
            if task_id in checked_inputs:
                raise ValueError(f"task_inputs contains duplicate task {task_id!r}")
            if task.metadata.get("benchmark") != BENCHMARK_NAME:
                raise ValueError(f"task_inputs contains the wrong benchmark for {task_id!r}")
            if task.metadata.get("source_revision") != self._source_revision:
                raise ValueError(f"task_inputs contains mismatched provenance for {task_id!r}")
            if task.metadata.get("code_language") != ALE_BENCH_CODE_LANGUAGE:
                raise ValueError(f"task_inputs contains an unsupported language for {task_id!r}")
            for field in (
                "statement_sha256",
                "public_assets_sha256",
                "catalog_sha256",
                "archive_sha256",
            ):
                _metadata_digest(task.metadata, field, where=f"task {task_id!r}")
            score_direction = task.metadata.get("score_direction")
            if score_direction not in _SCORE_DIRECTIONS:
                raise ValueError(f"task_inputs contains an invalid score direction for {task_id!r}")
            checked_inputs[task_id] = task
        self._task_inputs = checked_inputs
        if not callable(session_factory):
            raise TypeError("session_factory must be callable")
        self._session_factory = session_factory
        if archive_digest is not None and not callable(archive_digest):
            raise TypeError("archive_digest must be callable when provided")
        self._archive_digest = archive_digest
        if source_audit is not None and not callable(source_audit):
            raise TypeError("source_audit must be callable when provided")
        self._source_audit = source_audit
        if isinstance(trust_level, bool) or not isinstance(trust_level, int):
            raise TypeError("trust_level must be an integer")
        if isinstance(false_positive_risk, bool) or not isinstance(
            false_positive_risk, (int, float)
        ):
            raise TypeError("false_positive_risk must be numeric")
        trust = (trust_level, float(false_positive_risk))
        if trust not in {(0, 1.0), (2, 0.0)}:
            raise ValueError("ALE-Bench trust must be either diagnostic (0/1) or audited (2/0)")
        if trust == (2, 0.0) and (source_audit is None or archive_digest is None):
            raise ValueError("audited ALE-Bench trust requires source and archive re-attestation")
        self._trust_level, self._false_positive_risk = trust
        if evaluation_split not in _EVALUATION_SPLITS:
            raise ValueError("evaluation_split must be 'public' or 'private'")
        self._evaluation_split = evaluation_split
        self._private_claim_lock = threading.Lock()
        self._private_claimed_task_ids: set[str] = set()
        if not isinstance(lite_version, bool):
            raise TypeError("lite_version must be a bool")
        self._lite_version = lite_version
        self._judge_version = _non_empty_text(judge_version, where="judge_version")
        if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers <= 0:
            raise ValueError("num_workers must be a positive integer")
        self._num_workers = num_workers
        if not isinstance(reuse_containers, bool):
            raise TypeError("reuse_containers must be a bool")
        self._reuse_containers = reuse_containers
        if n_public_cases is not None:
            if (
                isinstance(n_public_cases, bool)
                or not isinstance(n_public_cases, int)
                or n_public_cases < 1
            ):
                raise ValueError("n_public_cases must be a positive integer when provided")
            maximum_public_cases = 5 if lite_version else 50
            if n_public_cases > maximum_public_cases:
                raise ValueError(
                    f"n_public_cases cannot exceed {maximum_public_cases} "
                    f"when lite_version={lite_version}"
                )
        self._n_public_cases = n_public_cases
        public_asset_directories = tuple(
            task.metadata.get("public_asset_directory")
            for task in task_inputs
            if task.metadata.get("public_asset_directory") is not None
        )
        self._asset_finalizer = (
            weakref.finalize(
                self,
                _acquire_public_asset_lease(public_asset_directories),
            )
            if public_asset_directories
            else None
        )

    def verify_batch(
        self,
        requests: Sequence[VerificationRequest],
    ) -> list[VerificationResult]:
        prepared = [self._prepare_request(request) for request in requests]
        self._claim_private_evaluations(prepared)
        return [
            self._verify(request, task=task, submitted_code=submitted_code)
            for request, task, submitted_code in prepared
        ]

    def _claim_private_evaluations(
        self,
        prepared: Sequence[tuple[VerificationRequest, WorkflowInput, str]],
    ) -> None:
        """Consume the final private evaluation before any judge side effect."""

        if self._evaluation_split != "private":
            return
        task_ids = tuple(task.input_id for _, task, _ in prepared)
        duplicates = sorted(task_id for task_id in set(task_ids) if task_ids.count(task_id) > 1)
        if duplicates:
            raise RuntimeError(
                "ALE-Bench private evaluation is final-only and accepts each task once per "
                f"Verifier lifecycle; duplicate tasks in this batch: {duplicates}"
            )
        with self._private_claim_lock:
            repeated = sorted(set(task_ids).intersection(self._private_claimed_task_ids))
            if repeated:
                raise RuntimeError(
                    "ALE-Bench private evaluation is final-only and accepts each task once per "
                    f"Verifier lifecycle; already evaluated: {repeated}"
                )
            # Fail closed: a setup, compilation, or judge failure still consumes the
            # private attempt and therefore cannot become a hidden-data oracle.
            self._private_claimed_task_ids.update(task_ids)

    def close(self) -> None:
        if self._asset_finalizer is not None:
            self._asset_finalizer()

    def preflight(self, task_id: str) -> Mapping[str, Any]:
        """Validate one selected task and its official runtime without scoring it."""

        selected = _non_empty_text(task_id, where="task_id")
        try:
            task = self._task_inputs[selected]
        except KeyError as exc:
            raise ValueError(f"unknown ALE-Bench task_id {selected!r}") from exc
        self._assert_source_unchanged()
        self._assert_archive_unchanged(task)
        session: object | None = None
        try:
            started = self._session_factory(selected)
            if not isinstance(started, tuple) or len(started) != 2:
                raise RuntimeError(
                    "ALE-Bench session_factory must return (session, toolkit_version)"
                )
            session, actual_toolkit_version = started
            if session is None:
                raise RuntimeError("ALE-Bench session_factory returned None")
            toolkit_version = _toolkit_version(actual_toolkit_version)
            score_direction = self._validate_session_identity(session, task=task)
            return {
                "benchmark": BENCHMARK_NAME,
                "task_id": selected,
                "problem_type": task.metadata["problem_type"],
                "score_direction": score_direction,
                "evaluation_split": self._evaluation_split,
                "source_revision": self._source_revision,
                "toolkit_version": toolkit_version,
                "status": "ready",
            }
        finally:
            try:
                if session is not None:
                    close = getattr(session, "close", None)
                    if callable(close):
                        close()
            finally:
                try:
                    self._assert_archive_unchanged(task)
                finally:
                    self._assert_source_unchanged()

    def _prepare_request(
        self,
        request: VerificationRequest,
    ) -> tuple[VerificationRequest, WorkflowInput, str]:
        if not isinstance(request, VerificationRequest):
            raise TypeError("requests must contain VerificationRequest objects")
        task_id = _request_task_id(request.metadata)
        try:
            task = self._task_inputs[task_id]
        except KeyError as exc:
            raise ValueError(f"unknown ALE-Bench task_id {task_id!r}") from exc
        if request.metadata.get("benchmark") != BENCHMARK_NAME:
            raise ValueError("ALE-Bench request metadata has the wrong benchmark")
        if request.problem != task.problem:
            raise ValueError(f"ALE-Bench request problem does not match task {task_id!r}")
        for field in _REQUEST_PROVENANCE_FIELDS:
            if request.metadata.get(field) != task.metadata.get(field):
                raise ValueError(f"ALE-Bench request metadata has mismatched {field}")
        artifact = request.metadata.get("candidate_artifact")
        if artifact is not None:
            if not isinstance(artifact, Mapping) or artifact.get("sha256") != _text_sha256(
                request.candidate
            ):
                raise ValueError("ALE-Bench candidate file snapshot digest mismatch")
            if not request.candidate.strip():
                raise CandidateSourceError("ALE-Bench candidate file is empty")
            # A file is raw source, even if its comments contain Markdown fences.
            return request, task, request.candidate
        return request, task, _candidate_source(request.candidate)

    def _verify(
        self,
        request: VerificationRequest,
        *,
        task: WorkflowInput,
        submitted_code: str,
    ) -> VerificationResult:
        task_id = task.input_id
        self._assert_source_unchanged()
        self._assert_archive_unchanged(task)
        session: object | None = None
        try:
            started = self._session_factory(task_id)
            if not isinstance(started, tuple) or len(started) != 2:
                raise RuntimeError(
                    "ALE-Bench session_factory must return (session, toolkit_version)"
                )
            session, actual_toolkit_version = started
            if session is None:
                raise RuntimeError("ALE-Bench session_factory returned None")
            toolkit_version = _toolkit_version(actual_toolkit_version)
            return self._evaluate_request(
                request,
                task=task,
                submitted_code=submitted_code,
                session=session,
                toolkit_version=toolkit_version,
            )
        finally:
            try:
                if session is not None:
                    close = getattr(session, "close", None)
                    if callable(close):
                        close()
            finally:
                try:
                    self._assert_archive_unchanged(task)
                finally:
                    self._assert_source_unchanged()

    def _assert_source_unchanged(self) -> None:
        if self._source_audit is not None:
            self._source_audit()

    def _assert_archive_unchanged(self, task: WorkflowInput) -> None:
        if self._archive_digest is None:
            return
        actual = self._archive_digest(task.input_id)
        expected = task.metadata["archive_sha256"]
        if actual != expected:
            raise RuntimeError(
                f"ALE-Bench archive for {task.input_id!r} changed after task loading"
            )

    def _evaluate_request(
        self,
        request: VerificationRequest,
        *,
        task: WorkflowInput,
        submitted_code: str,
        session: object,
        toolkit_version: str,
    ) -> VerificationResult:
        task_id = task.input_id
        score_direction = self._validate_session_identity(session, task=task)

        judged, rank, performance = self._evaluate(session, submitted_code)
        judge_result = _enum_text(
            _field(judged, "overall_judge_result", where="ALE-Bench result"),
            where="ALE-Bench overall judge result",
        ).upper()
        absolute_score = _score(
            _field(judged, "overall_absolute_score", where="ALE-Bench result"),
            where="ALE-Bench overall absolute score",
        )
        relative_score = _optional_score(
            _field(judged, "overall_relative_score", where="ALE-Bench result"),
            where="ALE-Bench overall relative score",
        )
        cases = _case_metrics(_field(judged, "case_results", where="ALE-Bench result"))
        valid = judge_result == _ACCEPTED
        if valid:
            verdict = "pass"
        elif judge_result == _INTERNAL_ERROR:
            verdict = "inconclusive"
        else:
            verdict = "fail"
        outcome_kind = _outcome_kind(judge_result, cases)
        raw_score: int | float | None = None
        score: int | float | None = None
        if valid and performance is not None:
            raw_score = performance
            score = performance
        elif valid:
            raw_score = absolute_score
            score = absolute_score if score_direction == "maximize" else -absolute_score
        metrics: dict[str, Any] = {
            "judge_result": judge_result,
            "absolute_score": absolute_score,
            "absolute_score_direction": score_direction,
            "relative_score": relative_score,
            "rank": rank,
            "performance": performance,
            "case_count": len(cases),
            "accepted_case_count": sum(case["judge_result"] == _ACCEPTED for case in cases),
            "cases": cases,
        }
        details = {
            "benchmark": BENCHMARK_NAME,
            "task_id": task_id,
            "valid": valid,
            "benchmark_success": valid,
            "outcome_kind": outcome_kind,
            # Invalid submissions have no common score; their official zero or
            # partial score remains available in ``metrics`` for diagnosis.
            "raw_score": raw_score,
            "score": score,
            "score_direction": "maximize",
            "metrics": metrics,
            "source_revision": self._source_revision,
            "toolkit_version": toolkit_version,
            "dataset_provenance": {
                "catalog_sha256": task.metadata["catalog_sha256"],
                "archive_sha256": task.metadata["archive_sha256"],
                "public_assets_sha256": task.metadata["public_assets_sha256"],
            },
            "evaluation_settings": {
                "split": self._evaluation_split,
                "lite_version": self._lite_version,
                "code_language": ALE_BENCH_CODE_LANGUAGE,
                "judge_version": self._judge_version,
                "num_workers": self._num_workers,
                "reuse_containers": self._reuse_containers,
                "n_public_cases": self._n_public_cases,
                "skip_local_visualization": self._evaluation_split == "public",
            },
        }
        feedback = (
            f"ALE-Bench {task_id} {self._evaluation_split} judge: "
            f"{judge_result}; absolute score {absolute_score} ({score_direction})."
        )
        if rank is not None:
            feedback += f" Estimated rank {rank}, performance {performance} (maximize)."
        if self._evaluation_split == "public":
            feedback += "\n" + _public_case_feedback(cases)
        return VerificationResult(
            request_id=request.request_id,
            verdict=verdict,
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details=details,
            trust_level=self._trust_level,
            false_positive_risk=self._false_positive_risk,
        )

    def _validate_session_identity(self, session: object, *, task: WorkflowInput) -> str:
        """Bind an official session to the selected immutable task metadata."""

        task_id = task.input_id
        problem = _field(session, "problem", where="ALE-Bench session")
        metadata = _field(problem, "metadata", where="ALE-Bench problem")
        problem_id = _enum_text(
            _field(metadata, "problem_id", where="ALE-Bench problem metadata"),
            where="ALE-Bench problem id",
        )
        if problem_id != task_id:
            raise RuntimeError(
                f"ALE-Bench session problem mismatch: expected {task_id!r}, got {problem_id!r}"
            )
        official_statement = _field(problem, "statement", where="ALE-Bench problem")
        if not isinstance(official_statement, str):
            raise RuntimeError("ALE-Bench problem statement must be text")
        statement_sha256 = _text_sha256(official_statement)
        if statement_sha256 != task.metadata.get("statement_sha256"):
            raise RuntimeError("ALE-Bench judge data does not match the loaded task statement")
        score_direction = _enum_text(
            _field(metadata, "score_type", where="ALE-Bench problem metadata"),
            where="ALE-Bench score type",
        )
        if score_direction not in _SCORE_DIRECTIONS:
            raise RuntimeError(f"unsupported ALE-Bench score direction {score_direction!r}")
        if task.metadata.get("score_direction") != score_direction:
            raise RuntimeError("ALE-Bench judge data changed the task score direction")
        return score_direction

    def _evaluate(self, session: object, code: str) -> tuple[object, int | None, int | None]:
        if self._evaluation_split == "public":
            if self._n_public_cases is not None:
                generate = getattr(session, "case_gen", None)
                evaluate_cases = getattr(session, "case_eval", None)
                if not callable(generate) or not callable(evaluate_cases):
                    raise RuntimeError(
                        "ALE-Bench session needs callable case_gen and case_eval "
                        "when n_public_cases is configured"
                    )
                public_inputs = generate(list(range(self._n_public_cases)))
                judged = evaluate_cases(
                    public_inputs,
                    code,
                    ALE_BENCH_CODE_LANGUAGE,
                    judge_version=self._judge_version,
                    skip_local_visualization=True,
                    reuse_containers=self._reuse_containers,
                )
                return judged, None, None
            evaluate = getattr(session, "public_eval", None)
            if not callable(evaluate):
                raise RuntimeError("ALE-Bench session has no callable public_eval")
            judged = evaluate(
                code,
                code_language=ALE_BENCH_CODE_LANGUAGE,
                judge_version=self._judge_version,
                skip_local_visualization=True,
                reuse_containers=self._reuse_containers,
            )
            return judged, None, None
        evaluate = getattr(session, "private_eval", None)
        if not callable(evaluate):
            raise RuntimeError("ALE-Bench session has no callable private_eval")
        outcome = evaluate(
            code,
            code_language=ALE_BENCH_CODE_LANGUAGE,
            judge_version=self._judge_version,
            reuse_containers=self._reuse_containers,
        )
        if not isinstance(outcome, tuple) or len(outcome) != 3:
            raise RuntimeError("ALE-Bench private_eval must return (result, rank, performance)")
        judged, rank, performance = outcome
        return (
            judged,
            _optional_int(rank, where="ALE-Bench rank"),
            _optional_int(performance, where="ALE-Bench performance"),
        )


def create_verifier(config: Mapping[str, Any]) -> Verifier:
    """Create a lazy official verifier from a custom-verifier config mapping."""

    if not isinstance(config, Mapping):
        raise TypeError("ALE-Bench verifier config must be a mapping")
    required = {"source_revision", "upstream_root", "data_dir"}
    optional = {
        "evaluation_split",
        "lite_version",
        "judge_version",
        "num_workers",
        "reuse_containers",
        "n_public_cases",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"ALE-Bench verifier config is missing keys: {sorted(missing)}")
    unknown = set(config) - required - optional
    if unknown:
        raise ValueError(f"ALE-Bench verifier config has unknown keys: {sorted(unknown)}")

    source_revision = _non_empty_text(config["source_revision"], where="source_revision")
    source_revision = _source_revision(source_revision)
    upstream_root = _configured_path(config["upstream_root"], where="upstream_root")
    data_dir = _configured_path(config["data_dir"], where="data_dir")
    evaluation_split = config.get("evaluation_split", "public")
    lite_version = config.get("lite_version", False)
    judge_version = config.get("judge_version", "202301")
    num_workers = config.get("num_workers", 1)
    reuse_containers = config.get("reuse_containers", False)
    n_public_cases = config.get("n_public_cases")

    if not isinstance(evaluation_split, str):
        raise TypeError("evaluation_split must be a string")
    if not isinstance(lite_version, bool):
        raise TypeError("lite_version must be a bool")
    if not isinstance(judge_version, str):
        raise TypeError("judge_version must be a string")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int):
        raise TypeError("num_workers must be an integer")
    if not isinstance(reuse_containers, bool):
        raise TypeError("reuse_containers must be a bool")
    if n_public_cases is not None and (
        isinstance(n_public_cases, bool) or not isinstance(n_public_cases, int)
    ):
        raise TypeError("n_public_cases must be an integer when provided")

    source_audit = _source_auditor(upstream_root)

    catalog_name = "problem_ids_lite.txt" if lite_version else "problem_ids.txt"
    if not (data_dir / catalog_name).is_file():
        raise ValueError(f"ALE-Bench data directory is missing {catalog_name}")
    task_inputs = load_catalog(
        data_dir,
        catalog_filename=catalog_name,
        _materialize_public_assets=True,
    )
    session_factory = _official_session_factory(
        upstream_root=upstream_root,
        data_dir=data_dir,
        lite_version=lite_version,
        num_workers=num_workers,
    )
    archive_digest = _archive_digest_resolver(data_dir)
    try:
        return AleBenchVerifier(
            task_inputs=task_inputs,
            source_revision=source_revision,
            session_factory=session_factory,
            archive_digest=archive_digest,
            source_audit=source_audit,
            trust_level=2,
            false_positive_risk=0.0,
            evaluation_split=evaluation_split,
            lite_version=lite_version,
            judge_version=judge_version,
            num_workers=num_workers,
            reuse_containers=reuse_containers,
            n_public_cases=n_public_cases,
        )
    except BaseException:
        for task in task_inputs:
            release_public_asset_directory(task.metadata.get("public_asset_directory"))
        raise


def _official_session_factory(
    *,
    upstream_root: Path,
    data_dir: Path,
    lite_version: bool,
    num_workers: int,
) -> SessionFactory:
    def start_session(task_id: str) -> tuple[object, str]:
        try:
            import ale_bench
        except ImportError as exc:
            raise RuntimeError(
                "ALE-Bench verification requires the optional official 'ale_bench' package"
            ) from exc
        _assert_official_module_path(ale_bench, upstream_root)
        toolkit_version = _toolkit_version(getattr(ale_bench, "__version__", None))
        data_module = getattr(ale_bench, "data", None)
        if data_module is None or getattr(data_module, "tempfile", None) is None:
            raise RuntimeError("ALE-Bench package has no ale_bench.data.tempfile module boundary")
        cache = tempfile.TemporaryDirectory(prefix="alphaapollo-ale-bench-")
        try:
            with _ALE_DATA_ENV_LOCK:
                previous_data = os.environ.get("ALE_BENCH_DATA")
                previous_cache = os.environ.get("ALE_BENCH_CACHE")
                previous_module_tempfile = data_module.tempfile
                os.environ["ALE_BENCH_DATA"] = str(data_dir)
                os.environ["ALE_BENCH_CACHE"] = cache.name
                data_module.tempfile = _TemporaryFilesProxy(previous_module_tempfile, cache.name)
                try:
                    session = ale_bench.start(
                        problem_id=task_id,
                        lite_version=lite_version,
                        num_workers=num_workers,
                        run_visualization_server=False,
                    )
                finally:
                    data_module.tempfile = previous_module_tempfile
                    _restore_environment("ALE_BENCH_DATA", previous_data)
                    _restore_environment("ALE_BENCH_CACHE", previous_cache)
        except BaseException:
            cache.cleanup()
            raise
        return _ManagedSession(session, cache), toolkit_version

    return start_session


def _source_auditor(upstream_root: Path) -> SourceAudit:
    def audit() -> None:
        verified = audit_git_checkout(
            upstream_root,
            expected_revision=ALE_BENCH_SOURCE_REVISION,
            relevant_paths=_AUDITED_SOURCE_PATHS,
        )
        if not verified:
            raise ValueError(
                "ALE-Bench upstream_root must be a Git checkout at the audited revision"
            )
        imported = sys.modules.get("ale_bench")
        if imported is not None:
            _assert_official_module_path(imported, upstream_root)

    audit()
    return audit


def _assert_official_module_path(module: object, upstream_root: Path) -> None:
    value = getattr(module, "__file__", None)
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("imported ale_bench package has no concrete __file__")
    try:
        module_path = Path(value).expanduser().resolve(strict=True)
        package_root = (upstream_root / "src" / "ale_bench").resolve(strict=True)
        module_path.relative_to(package_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            "imported ale_bench package is not from the configured audited upstream_root"
        ) from exc


def _archive_digest_resolver(data_dir: Path) -> ArchiveDigestResolver:
    def resolve(task_id: str) -> str:
        archive = data_dir / f"{task_id}.zip"
        try:
            before = archive.stat()
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            after = archive.stat()
        except OSError as exc:
            raise RuntimeError(f"could not rehash ALE-Bench archive {archive}: {exc}") from exc
        before_signature = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        after_signature = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if before_signature != after_signature:
            raise RuntimeError(f"ALE-Bench archive changed while being rehashed: {archive}")
        return digest

    return resolve


def _restore_environment(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


def _configured_path(value: object, *, where: str) -> Path:
    if isinstance(value, Path):
        path = value.expanduser().resolve()
    elif isinstance(value, str) and value.strip():
        path = Path(value).expanduser().resolve()
    else:
        raise ValueError(f"{where} must be a non-empty path")
    if not path.is_dir():
        raise ValueError(f"{where} does not exist: {path}")
    return path


def _toolkit_version(value: object) -> str:
    if value != _SUPPORTED_TOOLKIT_VERSION:
        raise RuntimeError(
            "Unsupported ALE-Bench toolkit version: "
            f"expected {_SUPPORTED_TOOLKIT_VERSION!r}, actual {value!r}. "
            f"Install the supported release with: {_TOOLKIT_INSTALL_COMMAND}"
        )
    return _SUPPORTED_TOOLKIT_VERSION


def _request_task_id(metadata: Mapping[str, Any]) -> str:
    task_id = _non_empty_text(metadata.get("task_id"), where="task_id")
    workflow_input_id = metadata.get("workflow_input_id")
    if workflow_input_id is None:
        return task_id
    bound_id = _non_empty_text(workflow_input_id, where="workflow_input_id")
    if bound_id != task_id:
        raise ValueError("ALE-Bench task_id does not match workflow_input_id")
    return task_id


def _metadata_digest(metadata: Mapping[str, Any], name: str, *, where: str) -> str:
    value = metadata.get(name)
    if not isinstance(value, str):
        raise ValueError(f"{where} metadata needs {name}")
    digest = value.strip().lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{where} {name} must be a SHA-256 hex digest")
    return digest


class CandidateSourceError(ValueError):
    """A candidate has no usable source; provenance and setup errors are distinct."""


def _candidate_source(candidate: str) -> str:
    blocks = _FENCED_CODE.findall(candidate)
    source = blocks[-1] if blocks else candidate
    if not source.strip():
        raise CandidateSourceError("ALE-Bench candidate must contain non-empty source code")
    return source.strip()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _public_case_feedback(cases: Sequence[Mapping[str, Any]]) -> str:
    """Expose only public case metrics, never serialize the full judge result."""
    accepted = sum(case["judge_result"] == _ACCEPTED for case in cases)
    lines = [f"Accepted: {accepted}/{len(cases)} public cases (zero-based case indices)."]
    seen_diagnostics: set[str] = set()
    for index, case in enumerate(cases):
        lines.append(
            f"Public case {index}: {case['judge_result']}; "
            f"score={case['raw_score']}; "
            f"execution_time_seconds={case['execution_time_seconds']}."
        )
        for field in ("message", "error"):
            diagnostic = case.get(field)
            if isinstance(diagnostic, str) and diagnostic not in seen_diagnostics:
                seen_diagnostics.add(diagnostic)
                lines.append(diagnostic)
    # Five public cases can repeat the same compiler stderr. Deduplicate first,
    # then cap the total prompt addition to three existing 4,000-character logs.
    text = "\n".join(lines)
    limit = 12000
    marker = "\n[Public case feedback truncated]"
    return text if len(text) <= limit else text[: limit - len(marker)] + marker


def _case_metrics(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise RuntimeError("ALE-Bench case_results must be a non-empty sequence")
    metrics: list[dict[str, Any]] = []
    for index, case in enumerate(value):
        where = f"ALE-Bench case_results[{index}]"
        judge_result = _enum_text(
            _field(case, "judge_result", where=where),
            where=f"{where}.judge_result",
        ).upper()
        metric = {
            "judge_result": judge_result,
            "raw_score": _score(
                _field(case, "absolute_score", where=where),
                where=f"{where}.absolute_score",
            ),
            "relative_score": _optional_score(
                _field(case, "relative_score", where=where),
                where=f"{where}.relative_score",
            ),
            "execution_time_seconds": _non_negative_number(
                _field(case, "execution_time", where=where),
                where=f"{where}.execution_time",
            ),
            "memory_usage_bytes": _non_negative_int(
                _field(case, "memory_usage", where=where),
                where=f"{where}.memory_usage",
            ),
        }
        for source_name, target_name in (("error_str", "error"), ("message", "message")):
            text = _optional_text_field(case, source_name)
            if text:
                marker = "\n[Diagnostic truncated]"
                metric[target_name] = (
                    text if len(text) <= 4000 else text[: 4000 - len(marker)] + marker
                )
        metrics.append(metric)
    return metrics


def _optional_text_field(value: object, name: str) -> str:
    raw = value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)
    if raw is None:
        return ""
    return raw if isinstance(raw, str) else str(raw)


def _field(value: object, name: str, *, where: str) -> object:
    if isinstance(value, Mapping):
        if name not in value:
            raise RuntimeError(f"{where} is missing {name!r}")
        return value[name]
    try:
        return getattr(value, name)
    except AttributeError as exc:
        raise RuntimeError(f"{where} is missing {name!r}") from exc


def _enum_text(value: object, *, where: str) -> str:
    raw = getattr(value, "value", value)
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError(f"{where} must be a non-empty string")
    return raw.strip()


def _non_empty_text(value: object, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value.strip()


def _source_revision(value: object) -> str:
    revision = _non_empty_text(value, where="source_revision")
    if revision != ALE_BENCH_SOURCE_REVISION:
        raise ValueError(
            "source_revision must match the adapter's audited ALE-Bench revision "
            f"{ALE_BENCH_SOURCE_REVISION}"
        )
    return revision


def _outcome_kind(judge_result: str, cases: Sequence[Mapping[str, Any]]) -> str:
    """Map official judge labels onto stable diagnostic categories."""

    normalized = judge_result.upper()
    if normalized == _ACCEPTED:
        return "valid_score"
    labels = {
        normalized,
        *(str(case.get("judge_result", "")).upper() for case in cases),
    }
    if any(label == _INTERNAL_ERROR or "INTERNAL" in label for label in labels):
        return "infrastructure_failure"
    if any(label in _COMPILATION_FAILURES or "COMPIL" in label for label in labels):
        return "compilation_error"
    if any(
        label in _RUNTIME_FAILURES
        or any(marker in label for marker in ("RUNTIME", "TIME_LIMIT", "MEMORY_LIMIT"))
        for label in labels
    ):
        return "runtime_error"
    return "invalid_output"


def _score(value: object, *, where: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RuntimeError(f"{where} must be finite and numeric")
    return value


def _optional_score(value: object, *, where: str) -> int | float | None:
    if value is None:
        return None
    return _score(value, where=where)


def _optional_int(value: object, *, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{where} must be an integer or null")
    return value


def _non_negative_number(value: object, *, where: str) -> int | float:
    score = _score(value, where=where)
    if score < 0:
        raise RuntimeError(f"{where} must be non-negative")
    return score


def _non_negative_int(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError(f"{where} must be a non-negative integer")
    return value


__all__ = ["AleBenchVerifier", "ArchiveDigestResolver", "SessionFactory", "create_verifier"]
