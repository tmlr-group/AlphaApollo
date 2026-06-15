"""JSON-safe benchmark result and report contracts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

__all__ = [
    "BenchmarkCaseResult",
    "BenchmarkMetric",
    "BenchmarkRunReport",
    "VALID_BENCHMARK_STATUSES",
    "benchmark_report_to_json",
    "format_benchmark_report_text",
    "write_benchmark_report",
]

VALID_BENCHMARK_STATUSES = ("passed", "failed", "graded", "skipped", "error")


def _json_safe(value: Any) -> Any:
    """Recursively convert common Python/scientific values into JSON-safe primitives."""

    if value is None or isinstance(value, str | int | float | bool):
        return value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_safe(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted(_json_safe(item) for item in value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)


@dataclass(frozen=True, slots=True)
class BenchmarkMetric:
    """One typed benchmark quality signal."""

    name: str
    value: Any
    passed: bool | None = None
    threshold: Any | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": _json_safe(self.value),
            "passed": self.passed,
            "threshold": _json_safe(self.threshold),
            "details": _json_safe(self.details),
        }


@dataclass(frozen=True, slots=True)
class BenchmarkCaseResult:
    """Result for one benchmark case execution."""

    case_id: str
    status: str
    score: float | None = None
    metrics: tuple[BenchmarkMetric, ...] = ()
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    error: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_BENCHMARK_STATUSES:
            raise ValueError(f"Invalid benchmark status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "status": self.status,
            "score": self.score,
            "metrics": [_json_safe(metric) for metric in self.metrics],
            "artifacts": _json_safe(self.artifacts),
            "warnings": list(self.warnings),
            "provenance": list(self.provenance),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkRunReport:
    """Aggregate report for a benchmark run."""

    run_id: str
    mode: str
    total: int
    passed: int
    failed: int
    skipped: int
    graded: int
    results: tuple[BenchmarkCaseResult, ...]

    @classmethod
    def from_results(
        cls,
        run_id: str,
        mode: str,
        results: Iterable[BenchmarkCaseResult],
    ) -> BenchmarkRunReport:
        result_tuple = tuple(results)
        return cls(
            run_id=run_id,
            mode=mode,
            total=len(result_tuple),
            passed=sum(result.status == "passed" for result in result_tuple),
            failed=sum(result.status in {"failed", "error"} for result in result_tuple),
            skipped=sum(result.status == "skipped" for result in result_tuple),
            graded=sum(result.status == "graded" for result in result_tuple),
            results=result_tuple,
        )

    def has_blocking_failures(self) -> bool:
        """Return true when any case failed or errored."""

        return any(result.status in {"failed", "error"} for result in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "graded": self.graded,
            "results": [_json_safe(result) for result in self.results],
        }


def format_benchmark_report_text(report: BenchmarkRunReport) -> str:
    """Render a human-readable benchmark report with stable aggregate and case lines."""

    lines = [
        "AlphaApollo Benchmark Report",
        f"run_id: {report.run_id}",
        f"mode: {report.mode}",
        f"total: {report.total}",
        f"passed: {report.passed}",
        f"failed: {report.failed}",
        f"graded: {report.graded}",
        f"skipped: {report.skipped}",
        "results:",
    ]
    lines.extend(
        f"- {result.case_id} [{result.status}] score={result.score}"
        for result in report.results
    )
    return "\n".join(lines) + "\n"


def benchmark_report_to_json(report: BenchmarkRunReport, *, indent: int = 2) -> str:
    """Render a benchmark report as deterministic JSON."""

    return json.dumps(report.to_dict(), indent=indent, sort_keys=True)


def write_benchmark_report(
    report: BenchmarkRunReport,
    output_path: str | Path,
    *,
    format: str = "json",
) -> Path:
    """Write a benchmark report only to the explicitly supplied path."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if format == "json":
        payload = benchmark_report_to_json(report)
    elif format == "text":
        payload = format_benchmark_report_text(report)
    else:
        raise ValueError(f"Unsupported benchmark report format: {format}")
    path.write_text(payload, encoding="utf-8")
    return path
