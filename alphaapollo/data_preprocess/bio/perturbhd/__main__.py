"""Command-line entry point for PerturbHD preparation and conformance."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .artifacts import (
    run_official_archive_conformance,
    write_conformance_report,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    conform = commands.add_parser("conform", help="compare canonical metrics to official artifacts")
    conform.add_argument("--archive", type=Path, required=True)
    conform.add_argument("--output-root", type=Path, required=True)
    conform.add_argument("--strategy", choices=("tabpfn_100pcs",), default="tabpfn_100pcs")
    args = parser.parse_args(argv)

    if args.command == "conform":
        report = run_official_archive_conformance(args.archive)
        output = write_conformance_report(
            report,
            args.output_root / "reports" / "conformance-gate-a.json",
        )
        print(
            json.dumps(
                {
                    "status": report.status,
                    "report": str(output),
                    "report_digest": report.digest,
                },
                sort_keys=True,
            )
        )
        return 0 if report.status == "passed" else 1
    raise AssertionError(f"unhandled command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
