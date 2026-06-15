"""Regression tests for benchmark result and run-report contracts."""
from __future__ import annotations

import json

import pytest


def test_benchmark_report_serializes_to_json_without_custom_encoder():
    from alphaapollo.core.tools.benchmarks import BenchmarkCaseResult, BenchmarkMetric, BenchmarkRunReport

    metric = BenchmarkMetric(
        name="overlap",
        value={"genes": ("TP53", "CDK2"), "score": 0.75},
        passed=True,
        threshold=0.5,
        details={"case": "T09"},
    )
    result = BenchmarkCaseResult(
        case_id="T09",
        status="graded",
        score=0.75,
        metrics=(metric,),
        artifacts={"tuple_payload": ("a", "b")},
        warnings=("fixture-reduced quality signal",),
        provenance=("fixture:omics_enrichment_fixture.json",),
    )
    report = BenchmarkRunReport.from_results(run_id="local-test", mode="local", results=[result])

    payload = report.to_dict()
    encoded = json.dumps(payload, sort_keys=True)

    assert '"run_id": "local-test"' in encoded
    assert payload["results"][0]["metrics"][0]["value"]["genes"] == ["TP53", "CDK2"]
    assert payload["results"][0]["artifacts"]["tuple_payload"] == ["a", "b"]


def test_benchmark_report_from_results_computes_status_counts():
    from alphaapollo.core.tools.benchmarks import BenchmarkCaseResult, BenchmarkRunReport

    report = BenchmarkRunReport.from_results(
        run_id="local-test",
        mode="local",
        results=[
            BenchmarkCaseResult("T01", "passed"),
            BenchmarkCaseResult("T02", "failed"),
            BenchmarkCaseResult("T03", "graded"),
            BenchmarkCaseResult("T04", "skipped"),
            BenchmarkCaseResult("T05", "error"),
        ],
    )

    assert report.total == 5
    assert report.passed == 1
    assert report.failed == 2
    assert report.graded == 1
    assert report.skipped == 1


def test_benchmark_report_has_blocking_failures_for_failed_and_error_results():
    from alphaapollo.core.tools.benchmarks import BenchmarkCaseResult, BenchmarkRunReport

    non_blocking = BenchmarkRunReport.from_results(
        run_id="non-blocking",
        mode="local",
        results=[
            BenchmarkCaseResult("T01", "passed"),
            BenchmarkCaseResult("T02", "graded"),
            BenchmarkCaseResult("T03", "skipped"),
        ],
    )
    blocking = BenchmarkRunReport.from_results(
        run_id="blocking",
        mode="local",
        results=[
            BenchmarkCaseResult("T01", "passed"),
            BenchmarkCaseResult("T02", "failed"),
            BenchmarkCaseResult("T03", "error"),
        ],
    )

    assert non_blocking.has_blocking_failures() is False
    assert blocking.has_blocking_failures() is True


def test_benchmark_case_result_rejects_unknown_status():
    from alphaapollo.core.tools.benchmarks import BenchmarkCaseResult, VALID_BENCHMARK_STATUSES

    assert VALID_BENCHMARK_STATUSES == ("passed", "failed", "graded", "skipped", "error")
    with pytest.raises(ValueError, match="Invalid benchmark status: unknown"):
        BenchmarkCaseResult("T01", "unknown")


def test_benchmark_text_formatter_includes_counts_and_result_lines():
    from alphaapollo.core.tools.benchmarks.reporting import (
        BenchmarkCaseResult,
        BenchmarkRunReport,
        format_benchmark_report_text,
    )

    report = BenchmarkRunReport.from_results(
        run_id="text-test",
        mode="smoke",
        results=[
            BenchmarkCaseResult("T01", "passed", score=1.0),
            BenchmarkCaseResult("T09", "graded", score=0.8),
        ],
    )

    rendered = format_benchmark_report_text(report)

    assert rendered.startswith("AlphaApollo Benchmark Report")
    assert "run_id: text-test" in rendered
    assert "mode: smoke" in rendered
    assert "total: 2" in rendered
    assert "passed: 1" in rendered
    assert "failed: 0" in rendered
    assert "graded: 1" in rendered
    assert "skipped: 0" in rendered
    assert "- T01 [passed] score=1.0" in rendered
    assert "- T09 [graded] score=0.8" in rendered


def test_write_benchmark_report_writes_json_and_text_only_when_called(tmp_path):
    from alphaapollo.core.tools.benchmarks.reporting import (
        BenchmarkCaseResult,
        BenchmarkRunReport,
        write_benchmark_report,
    )

    report = BenchmarkRunReport.from_results(
        run_id="write-test",
        mode="local",
        results=[BenchmarkCaseResult("T01", "passed", score=1.0)],
    )
    json_path = tmp_path / "nested" / "report.json"
    text_path = tmp_path / "report.txt"

    assert not json_path.exists()
    written_json = write_benchmark_report(report, json_path, format="json")
    written_text = write_benchmark_report(report, text_path, format="text")

    assert written_json == json_path
    assert written_text == text_path
    assert json.loads(json_path.read_text(encoding="utf-8"))["run_id"] == "write-test"
    assert text_path.read_text(encoding="utf-8").startswith("AlphaApollo Benchmark Report")
    with pytest.raises(ValueError, match="Unsupported benchmark report format: xml"):
        write_benchmark_report(report, tmp_path / "report.xml", format="xml")


def test_benchmark_cli_writes_json_smoke_report(tmp_path):
    from alphaapollo.core.tools.benchmarks.cli import main

    output_path = tmp_path / "benchmark-report.json"

    exit_code = main(["--mode", "smoke", "--format", "json", "--output", str(output_path), "--run-id", "cli-test"])

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["run_id"] == "cli-test"
    assert payload["mode"] == "smoke"
    assert payload["total"] == 6


def test_benchmark_cli_returns_nonzero_for_unknown_case(capsys):
    from alphaapollo.core.tools.benchmarks.cli import main

    exit_code = main(["--mode", "smoke", "--case", "T999", "--run-id", "unknown-case"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "T999 [error]" in captured.out
