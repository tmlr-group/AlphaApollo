"""Regression tests for fixture-backed AlphaApollo benchmark execution."""
from __future__ import annotations

import json

from alphaapollo.core.tools.benchmarks.cases import ALPHAAPOLLO_BENCHMARK_CASES
from alphaapollo.core.tools.benchmarks.executors import EXECUTOR_REGISTRY
from alphaapollo.core.tools.benchmarks.reporting import VALID_BENCHMARK_STATUSES, BenchmarkCaseResult


def test_executor_registry_covers_all_catalog_operations() -> None:
    missing = sorted(set(case.operation for case in ALPHAAPOLLO_BENCHMARK_CASES) - set(EXECUTOR_REGISTRY))
    assert missing == []


def test_each_benchmark_executor_returns_json_safe_result() -> None:
    for case in ALPHAAPOLLO_BENCHMARK_CASES:
        result = EXECUTOR_REGISTRY[case.operation](case)
        assert isinstance(result, BenchmarkCaseResult)
        assert result.case_id == case.case_id
        assert result.status in VALID_BENCHMARK_STATUSES
        assert result.metrics
        json.dumps(result.to_dict(), sort_keys=True)


def test_proxy_and_support_boundary_cases_emit_explicit_warnings() -> None:
    boundary_cases = {"T10", "T12", "T15", "T17", "T18", "T20"}
    for case in ALPHAAPOLLO_BENCHMARK_CASES:
        if case.case_id not in boundary_cases:
            continue
        result = EXECUTOR_REGISTRY[case.operation](case)
        assert result.status in {"graded", "passed"}
        assert any("fixture_proxy" in warning or "support_boundary" in warning for warning in result.warnings)


def test_run_benchmark_case_accepts_id_or_case_object() -> None:
    from alphaapollo.core.tools.benchmarks.runner import run_benchmark_case
    from alphaapollo.core.tools.benchmarks.cases import get_benchmark_case

    by_id = run_benchmark_case("T01")
    by_case = run_benchmark_case(get_benchmark_case("T01"))

    assert by_id.case_id == "T01"
    assert by_case.case_id == "T01"
    assert by_id.status == by_case.status == "passed"


def test_smoke_suite_runs_representative_cross_phase_cases() -> None:
    from alphaapollo.core.tools.benchmarks.runner import run_benchmark_suite

    report = run_benchmark_suite(mode="smoke", run_id="smoke-test")

    assert report.total == 6
    assert report.failed == 0
    assert [result.case_id for result in report.results] == ["T01", "T06", "T09", "T13", "T16", "T19"]


def test_local_suite_runs_all_twenty_cases_without_manual_configuration() -> None:
    from alphaapollo.core.tools.benchmarks.runner import run_benchmark_suite

    report = run_benchmark_suite(mode="local", run_id="local-test")

    assert report.total == 20
    assert report.failed == 0
    assert not report.has_blocking_failures()


def test_runner_returns_error_result_for_unknown_case_and_unknown_operation() -> None:
    from alphaapollo.core.tools.benchmarks.cases import get_benchmark_case
    from alphaapollo.core.tools.benchmarks.runner import run_benchmark_case, run_benchmark_suite

    unknown_case = run_benchmark_case("T99")
    assert unknown_case.case_id == "T99"
    assert unknown_case.status == "error"
    assert "Unknown benchmark case: T99" in unknown_case.error

    case = get_benchmark_case("T01")
    missing_executor = run_benchmark_case(case, executor_registry={})
    assert missing_executor.case_id == "T01"
    assert missing_executor.status == "error"
    assert "Unknown benchmark operation" in missing_executor.error

    suite = run_benchmark_suite(case_ids=("T01",), executor_registry={})
    assert suite.total == 1
    assert suite.failed == 1


def test_benchmark_agentic_artifacts_have_no_embedded_specialist_errors() -> None:
    for case in ALPHAAPOLLO_BENCHMARK_CASES:
        result = EXECUTOR_REGISTRY[case.operation](case)
        agentic = result.artifacts.get("agentic_answer")
        if not isinstance(agentic, dict):
            continue
        specialist_results = agentic.get("specialist_results", [])
        assert [item for item in specialist_results if item.get("status") == "error"] == []
