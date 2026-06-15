"""Pure-Python runner APIs for local AlphaApollo benchmark execution."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from .cases import ALPHAAPOLLO_BENCHMARK_CASES, BenchmarkCase, get_benchmark_case
from .executors import EXECUTOR_REGISTRY
from .reporting import BenchmarkCaseResult, BenchmarkRunReport

__all__ = ["SMOKE_CASE_IDS", "run_benchmark_case", "run_benchmark_suite"]

SMOKE_CASE_IDS = ("T01", "T06", "T09", "T13", "T16", "T19")


def _error_result(case_id: str, message: str) -> BenchmarkCaseResult:
    return BenchmarkCaseResult(case_id=case_id, status="error", error=message)


def run_benchmark_case(
    case: str | BenchmarkCase,
    *,
    executor_registry: Mapping[str, Callable[[BenchmarkCase], BenchmarkCaseResult]] | None = None,
) -> BenchmarkCaseResult:
    """Execute one benchmark case by ID or case object through the operation registry."""

    if isinstance(case, str):
        try:
            resolved_case = get_benchmark_case(case)
        except KeyError:
            return _error_result(case, f"Unknown benchmark case: {case}")
    else:
        resolved_case = case

    registry = executor_registry if executor_registry is not None else EXECUTOR_REGISTRY
    executor = registry.get(resolved_case.operation)
    if executor is None:
        return _error_result(resolved_case.case_id, f"Unknown benchmark operation: {resolved_case.operation}")

    try:
        return executor(resolved_case)
    except Exception as exc:  # pragma: no cover - covered indirectly by explicit error contract tests as needed
        return _error_result(resolved_case.case_id, f"{exc.__class__.__name__}: {exc}")


def _default_case_ids(mode: str) -> tuple[str, ...]:
    if mode == "smoke":
        return SMOKE_CASE_IDS
    if mode == "local":
        return tuple(case.case_id for case in ALPHAAPOLLO_BENCHMARK_CASES)
    raise ValueError(f"Unsupported benchmark mode: {mode}")


def run_benchmark_suite(
    *,
    mode: str = "local",
    case_ids: Iterable[str] | None = None,
    run_id: str = "local-benchmark",
    executor_registry: Mapping[str, Callable[[BenchmarkCase], BenchmarkCaseResult]] | None = None,
) -> BenchmarkRunReport:
    """Execute a smoke, local, or explicit subset benchmark suite offline by default."""

    selected_case_ids = tuple(case_ids) if case_ids is not None else _default_case_ids(mode)
    if case_ids is not None and mode not in {"smoke", "local"}:
        raise ValueError(f"Unsupported benchmark mode: {mode}")
    results = tuple(run_benchmark_case(case_id, executor_registry=executor_registry) for case_id in selected_case_ids)
    return BenchmarkRunReport.from_results(run_id=run_id, mode=mode, results=results)
