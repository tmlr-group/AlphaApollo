"""Command-line entry point for local AlphaApollo benchmark gates."""
from __future__ import annotations

import argparse
from collections.abc import Sequence

from .reporting import benchmark_report_to_json, format_benchmark_report_text, write_benchmark_report
from .runner import run_benchmark_suite

__all__ = ["main"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run AlphaApollo benchmark suites offline.")
    parser.add_argument("--mode", choices=("local", "smoke"), default="smoke")
    parser.add_argument("--case", action="append", dest="case")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--output")
    parser.add_argument("--run-id", default="local-benchmark")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark CLI and return a process-style status code."""

    args = _parser().parse_args(argv)
    report = run_benchmark_suite(mode=args.mode, case_ids=args.case or None, run_id=args.run_id)

    if args.output:
        write_benchmark_report(report, args.output, format=args.format)
    elif args.format == "json":
        print(benchmark_report_to_json(report))
    else:
        print(format_benchmark_report_text(report), end="")

    return 1 if report.has_blocking_failures() else 0


if __name__ == "__main__":
    raise SystemExit(main())
