"""Offline smoke gates for Phase 6 benchmark execution."""
from __future__ import annotations

import json
from importlib import import_module

from alphaapollo.core.tools.benchmarks import run_benchmark_suite


def test_benchmark_smoke_runs_representative_cases_offline():
    report = run_benchmark_suite(mode="smoke", run_id="smoke-test")

    assert report.total == 6
    assert report.failed == 0
    assert not report.has_blocking_failures()
    assert {result.case_id for result in report.results} == {"T01", "T06", "T09", "T13", "T16", "T19"}


def test_benchmark_local_suite_runs_all_twenty_cases_without_manual_intervention():
    report = run_benchmark_suite(mode="local", run_id="local-test")

    assert report.total == 20
    assert report.failed == 0
    assert not report.has_blocking_failures()
    by_id = {result.case_id: result for result in report.results}
    for case_id in ("T10", "T12", "T15", "T17", "T18", "T20"):
        assert any("fixture_proxy" in warning or "support_boundary" in warning for warning in by_id[case_id].warnings)


def test_benchmark_reports_are_json_safe_for_gate_consumers():
    for mode in ("smoke", "local"):
        report = run_benchmark_suite(mode=mode, run_id=f"{mode}-json-test")
        encoded = json.dumps(report.to_dict(), default=str)
        payload = json.loads(encoded)

        assert payload["total"] == len(payload["results"])


def test_documented_benchmark_pytest_target_modules_are_importable():
    for module_name in (
        "alphaapollo.research.tests.test_benchmark_catalog",
        "alphaapollo.research.tests.test_benchmark_reporting",
        "alphaapollo.research.tests.test_benchmark_runner",
        "alphaapollo.research.tests.test_benchmark_smoke",
    ):
        assert import_module(module_name)
