"""Dispatch the frozen VCC protocol stages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from examples.bio.vcc2025_compatibility import (
    CompatibilityConfig,
    check_state_compatibility,
)
from examples.bio.vcc2025_finalize import compare_reproduction, finalize_engineering_blocked
from examples.bio.vcc2025_mapping import MappingConfig, build_mapping
from examples.bio.vcc2025_protocol import ProtocolConfig, freeze_protocol

from .acquisition import (
    acquire_vcc_assets,
    acquire_vcc_assets_https,
)
from .preflight import (
    DEFAULT_RUN_DIR,
    AcquisitionConfig,
    AnonymousAcquisitionConfig,
    PreflightConfig,
    _append_jsonl,
    _utc_now,
    run_preflight,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight", help="inspect without downloading assets")
    preflight.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    preflight.add_argument("--asset-dir", type=Path, required=True)
    preflight.add_argument("--state-image")
    preflight.add_argument("--checkpoint-dir", type=Path)
    preflight.add_argument("--requester-pays-project")
    preflight.add_argument("--gcloud-bin", default="gcloud")
    acquire = subparsers.add_parser(
        "acquire-vcc", help="download only generation-pinned official VCC files"
    )
    acquire.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    acquire.add_argument("--asset-dir", type=Path, required=True)
    acquire.add_argument("--requester-pays-project", required=True)
    acquire.add_argument("--gcloud-bin", required=True)
    acquire_https = subparsers.add_parser(
        "acquire-vcc-https",
        help="download generation-pinned official VCC files over public GCS HTTPS",
    )
    acquire_https.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    acquire_https.add_argument("--asset-dir", type=Path, required=True)
    protocol = subparsers.add_parser(
        "freeze-protocol",
        help="freeze split metadata without reading validation/test response matrices",
    )
    protocol.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    protocol.add_argument("--asset-dir", type=Path, required=True)
    protocol.add_argument("--state-image", required=True)
    mapping = subparsers.add_parser(
        "build-mapping",
        help="build deterministic GO/STRING analog maps without protected outcomes",
    )
    mapping.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    mapping.add_argument("--evidence-dir", type=Path, required=True)
    compatibility = subparsers.add_parser(
        "check-state-compatibility",
        help="compare the frozen STATE output axis with the official VCC gene axis",
    )
    compatibility.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    compatibility.add_argument("--state-image", required=True)
    finalize = subparsers.add_parser(
        "finalize-blocked",
        help="generate a result package after the registered STATE axis failure",
    )
    finalize.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    reproduction = subparsers.add_parser(
        "compare-reproduction",
        help="compare deterministic artifacts from two blocked run directories",
    )
    reproduction.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    reproduction.add_argument("--reproduction-run-dir", type=Path, required=True)
    run_local = subparsers.add_parser(
        "run-local",
        help="run all allowed stages from frozen local assets and fail closed",
    )
    run_local.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    run_local.add_argument("--asset-dir", type=Path, required=True)
    run_local.add_argument("--evidence-dir", type=Path, required=True)
    run_local.add_argument("--state-image", required=True)
    run_local.add_argument("--gcloud-bin", required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "preflight":
        raise SystemExit(
            run_preflight(
                PreflightConfig(
                    run_dir=args.run_dir,
                    asset_dir=args.asset_dir,
                    state_image=args.state_image,
                    checkpoint_dir=args.checkpoint_dir,
                    requester_pays_project=args.requester_pays_project,
                    gcloud_bin=args.gcloud_bin,
                )
            )
        )
    if args.command == "acquire-vcc":
        raise SystemExit(
            acquire_vcc_assets(
                AcquisitionConfig(
                    run_dir=args.run_dir,
                    asset_dir=args.asset_dir,
                    requester_pays_project=args.requester_pays_project,
                    gcloud_bin=args.gcloud_bin,
                )
            )
        )
    if args.command == "acquire-vcc-https":
        raise SystemExit(
            acquire_vcc_assets_https(
                AnonymousAcquisitionConfig(
                    run_dir=args.run_dir,
                    asset_dir=args.asset_dir,
                )
            )
        )
    if args.command == "freeze-protocol":
        raise SystemExit(
            freeze_protocol(
                ProtocolConfig(
                    run_dir=args.run_dir,
                    asset_dir=args.asset_dir,
                    state_image=args.state_image,
                )
            )
        )
    if args.command == "build-mapping":
        raise SystemExit(
            build_mapping(
                MappingConfig(
                    run_dir=args.run_dir,
                    evidence_dir=args.evidence_dir,
                )
            )
        )
    if args.command == "check-state-compatibility":
        raise SystemExit(
            check_state_compatibility(
                CompatibilityConfig(
                    run_dir=args.run_dir,
                    state_image=args.state_image,
                )
            )
        )
    if args.command == "finalize-blocked":
        raise SystemExit(finalize_engineering_blocked(args.run_dir))
    if args.command == "compare-reproduction":
        raise SystemExit(compare_reproduction(args.run_dir, args.reproduction_run_dir))
    if args.command == "run-local":
        preflight_exit = run_preflight(
            PreflightConfig(
                run_dir=args.run_dir,
                asset_dir=args.asset_dir,
                state_image=args.state_image,
                checkpoint_dir=None,
                requester_pays_project=None,
                gcloud_bin=args.gcloud_bin,
            )
        )
        if preflight_exit != 0:
            raise SystemExit(preflight_exit)
        protocol_started_at = _utc_now()
        protocol_exit = freeze_protocol(
            ProtocolConfig(
                run_dir=args.run_dir,
                asset_dir=args.asset_dir,
                state_image=args.state_image,
            )
        )
        _append_jsonl(
            args.run_dir / "commands.jsonl",
            {
                "phase": "freeze_protocol",
                "started_at": protocol_started_at,
                "completed_at": _utc_now(),
                "argv": sys.argv,
                "exit_code": protocol_exit,
            },
        )
        if protocol_exit != 0:
            raise SystemExit(protocol_exit)
        mapping_started_at = _utc_now()
        mapping_exit = build_mapping(
            MappingConfig(run_dir=args.run_dir, evidence_dir=args.evidence_dir)
        )
        _append_jsonl(
            args.run_dir / "commands.jsonl",
            {
                "phase": "build_mapping",
                "started_at": mapping_started_at,
                "completed_at": _utc_now(),
                "argv": sys.argv,
                "exit_code": mapping_exit,
            },
        )
        if mapping_exit != 0:
            raise SystemExit(mapping_exit)
        compatibility_exit = check_state_compatibility(
            CompatibilityConfig(run_dir=args.run_dir, state_image=args.state_image)
        )
        if compatibility_exit == 2:
            raise SystemExit(finalize_engineering_blocked(args.run_dir))
        raise SystemExit(
            "STATE compatibility passed, but inference/evaluation stages are not implemented"
        )
    raise AssertionError(f"unhandled command: {args.command}")
