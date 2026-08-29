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
from .reconstruct import (
    acquire_source,
    build_artifact_split_manifests,
    build_official_split_manifests,
    verify_sources,
    write_json_atomic,
)
from .reconstruction import REPRESENTATIVE_UNIT, run_representative_reconstruction


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    acquire = commands.add_parser("acquire", help="download one content-pinned source")
    acquire.add_argument("--source", required=True)
    acquire.add_argument("--cache-root", type=Path, required=True)
    verify = commands.add_parser("verify", help="verify source identities and licenses")
    verify.add_argument("--cache-root", type=Path, required=True)
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument(
        "--scope",
        choices=("gate-a", "gate-b", "representative", "all"),
        default="all",
    )
    conform = commands.add_parser("conform", help="compare canonical metrics to official artifacts")
    conform.add_argument("--archive", type=Path, required=True)
    conform.add_argument("--output-root", type=Path, required=True)
    conform.add_argument("--strategy", choices=("tabpfn_100pcs",), default="tabpfn_100pcs")
    build = commands.add_parser("build", help="build canonical PerturbHD artifacts")
    build_commands = build.add_subparsers(dest="build_command", required=True)
    splits = build_commands.add_parser("splits", help="build 12 normalized split manifests")
    split_source = splits.add_mutually_exclusive_group(required=True)
    split_source.add_argument("--archive", type=Path)
    split_source.add_argument("--split-root", type=Path)
    splits.add_argument("--source-verification-report", type=Path)
    splits.add_argument("--reference-split-build", type=Path)
    splits.add_argument("--environment-digest")
    splits.add_argument("--output-root", type=Path, required=True)
    unit = build_commands.add_parser("unit", help="reconstruct one raw evaluation unit")
    unit.add_argument("--unit", choices=(REPRESENTATIVE_UNIT,), required=True)
    unit.add_argument("--cache-root", type=Path, required=True)
    unit.add_argument("--split-build", type=Path, required=True)
    unit.add_argument("--conformance-report", type=Path, required=True)
    unit.add_argument("--archive", type=Path, required=True)
    unit.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "acquire":
        path = acquire_source(args.source, args.cache_root)
        print(json.dumps({"status": "verified", "path": str(path)}, sort_keys=True))
        return 0
    if args.command == "verify":
        report = verify_sources(args.cache_root, scope=args.scope)
        output = write_json_atomic(
            args.output_root / "reports" / "source-verification.json",
            report,
        )
        print(json.dumps({"status": report.status, "report": str(output)}, sort_keys=True))
        return {"passed": 0, "inconclusive": 2, "failed": 1}[report.status]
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
    if args.command == "build" and args.build_command == "splits":
        if args.archive is not None:
            if (
                args.source_verification_report is not None
                or args.reference_split_build is not None
                or args.environment_digest is not None
            ):
                parser.error(
                    "official split evidence options require --split-root"
                )
            report = build_artifact_split_manifests(args.archive, args.output_root)
        else:
            if (
                args.source_verification_report is None
                or args.reference_split_build is None
                or args.environment_digest is None
            ):
                parser.error(
                    "--split-root requires source, reference, and environment evidence"
                )
            report = build_official_split_manifests(
                args.split_root,
                args.source_verification_report,
                args.reference_split_build,
                args.output_root,
                environment_digest=args.environment_digest,
            )
        report_path = args.output_root / "split-build" / "reports" / "split-build.json"
        print(
            json.dumps(
                {
                    "status": report.status,
                    "manifests": len(report.manifests),
                    "report": str(report_path),
                },
                sort_keys=True,
            )
        )
        return {"passed": 0, "inconclusive": 2, "failed": 1}[report.status]
    if args.command == "build" and args.build_command == "unit":
        report = run_representative_reconstruction(
            cache_root=args.cache_root,
            split_build=args.split_build,
            conformance_report=args.conformance_report,
            archive=args.archive,
            output_root=args.output_root,
        )
        report_path = (
            args.output_root
            / "reconstruction"
            / "reports"
            / "reconstruction-gate-b.json"
        )
        print(
            json.dumps(
                {
                    "status": report.status,
                    "report": str(report_path),
                    "digest": report.digest,
                },
                sort_keys=True,
            )
        )
        return {"passed": 0, "inconclusive": 2, "failed": 1}[report.status]
    raise AssertionError(f"unhandled command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
