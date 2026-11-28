"""Auditable entry point for the VCC 2025 frozen-STATE analog experiment.

The preflight is intentionally read-only with respect to external assets: it
records local facts and an exact download plan, but never downloads or mutates
datasets, checkpoints, or container images.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from examples.bio.vcc2025_compatibility import (
    CompatibilityConfig,
    check_state_compatibility,
)
from examples.bio.vcc2025_finalize import compare_reproduction, finalize_engineering_blocked
from examples.bio.vcc2025_mapping import MappingConfig, build_mapping
from examples.bio.vcc2025_protocol import ProtocolConfig, freeze_protocol

try:
    import google_crc32c
except ImportError:  # pragma: no cover - exercised only in minimal runtimes
    google_crc32c = None

EXPERIMENT_ID = "vcc2025-frozen-vc-analog"
DEFAULT_RUN_DIR = Path("runs/bio/vcc2025-frozen-vc-analog")
CELL_EVAL_VERSION = "0.8.2"
CELL_EVAL_COMMIT = "6928cf8bd7a706040ccfd13119e4085726dee64a"
CELL_EVAL_SOURCE_ARCHIVE_SHA256 = "236dd6c67c7829790cf30eeaead17715a07967e9a87c29270473ba68b05b62b1"
CELL_EVAL_SOURCE_ARCHIVE_BYTES = 45_669
CELL_EVAL_SOURCE_ARCHIVE_NAME = f"cell-eval-{CELL_EVAL_COMMIT}.tar.gz"
CELL_EVAL_SOURCE_ARCHIVE_URL = (
    f"https://github.com/ArcInstitute/cell-eval/archive/{CELL_EVAL_COMMIT}.tar.gz"
)
GCLOUD_VERSION = "582.0.0"
GCLOUD_ARCHIVE_NAME = f"google-cloud-cli-{GCLOUD_VERSION}-linux-x86_64.tar.gz"
GCLOUD_ARCHIVE_BYTES = 86_652_458
GCLOUD_ARCHIVE_SHA256 = "e917ca3a21bc9d5ae13759d11a581a6a948a5170f257f2640a25e7c44cf6a8a5"
GCLOUD_ARCHIVE_URL = (
    "https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/" + GCLOUD_ARCHIVE_NAME
)
STATE_CHECKPOINT_SHA256 = "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41"
STATE_REQUIRED_FILES = (
    "config.yaml",
    "var_dims.pkl",
    "pert_onehot_map.pt",
    "batch_onehot_map.pkl",
    "cell_type_onehot_map.pkl",
    "data_module.torch",
    "checkpoints/best.ckpt",
)


@dataclass(frozen=True, slots=True)
class OfficialObject:
    logical_name: str
    object_name: str
    generation: str
    bytes: int

    @property
    def source_uri(self) -> str:
        return f"gs://arc-institute-virtual-cell-atlas/{self.object_name}"


# Retrieved from the official Google Storage object API on 2026-08-26. The
# generation makes an upstream replacement visible instead of silently changing
# an experiment input. FASTQ objects are deliberately outside this plan.
OFFICIAL_OBJECTS = (
    OfficialObject(
        "gene_names",
        "virtual-cell-challenge/2025/gene_names.csv",
        "1765906114880540",
        116_023,
    ),
    OfficialObject(
        "test_h5ad",
        "virtual-cell-challenge/2025/test/adata_Test.h5ad",
        "1765905295402700",
        11_950_739_168,
    ),
    OfficialObject(
        "test_counts",
        "virtual-cell-challenge/2025/test/pert_counts_Test.csv",
        "1765906557881304",
        1_894,
    ),
    OfficialObject(
        "train_h5ad",
        "virtual-cell-challenge/2025/train/adata_Training.h5ad",
        "1765904883947296",
        15_482_497_461,
    ),
    OfficialObject(
        "train_counts",
        "virtual-cell-challenge/2025/train/pert_counts_Training.csv",
        "1765906581937013",
        2_824,
    ),
    OfficialObject(
        "validation_h5ad",
        "virtual-cell-challenge/2025/validation/adata_Validation.h5ad",
        "1765905029341737",
        6_928_967_541,
    ),
    OfficialObject(
        "validation_counts",
        "virtual-cell-challenge/2025/validation/pert_counts_Validation.csv",
        "1765906468730692",
        978,
    ),
)


@dataclass(frozen=True, slots=True)
class CommandResult:
    argv: tuple[str, ...]
    available: bool
    exit_code: int | None
    stdout: str
    stderr: str


CommandRunner = Callable[[Sequence[str]], CommandResult]


@dataclass(frozen=True, slots=True)
class PreflightConfig:
    run_dir: Path
    asset_dir: Path
    state_image: str | None
    checkpoint_dir: Path | None
    requester_pays_project: str | None
    gcloud_bin: str = "gcloud"


@dataclass(frozen=True, slots=True)
class AcquisitionConfig:
    run_dir: Path
    asset_dir: Path
    requester_pays_project: str
    gcloud_bin: str


@dataclass(frozen=True, slots=True)
class AnonymousAcquisitionConfig:
    run_dir: Path
    asset_dir: Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _append_jsonl(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _run_command(argv: Sequence[str]) -> CommandResult:
    executable = shutil.which(argv[0])
    if executable is None:
        return CommandResult(tuple(argv), False, None, "", f"{argv[0]} not found")
    completed = subprocess.run(
        [executable, *argv[1:]],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return CommandResult(
        tuple(argv),
        True,
        completed.returncode,
        completed.stdout.strip(),
        completed.stderr.strip(),
    )


def _run_transfer_command(argv: Sequence[str]) -> CommandResult:
    executable = shutil.which(argv[0])
    if executable is None:
        return CommandResult(tuple(argv), False, None, "", f"{argv[0]} not found")
    completed = subprocess.run(
        [executable, *argv[1:]],
        check=False,
        capture_output=True,
        text=True,
    )
    return CommandResult(
        tuple(argv),
        True,
        completed.returncode,
        completed.stdout.strip(),
        completed.stderr.strip(),
    )


def _command_evidence(result: CommandResult) -> dict[str, object]:
    return {
        "argv": list(result.argv),
        "available": result.available,
        "exit_code": result.exit_code,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def _parsed_command_evidence(result: CommandResult) -> dict[str, object]:
    """Retain command identity and output digests after parsing bulky output."""

    return {
        "argv": list(result.argv),
        "available": result.available,
        "exit_code": result.exit_code,
        "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
        "stderr": result.stderr,
    }


def _digested_command_evidence(result: CommandResult) -> dict[str, object]:
    return {
        "argv": list(result.argv),
        "available": result.available,
        "exit_code": result.exit_code,
        "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
    }


def _asset_path(asset_dir: Path, official: OfficialObject) -> Path:
    return asset_dir / Path(official.object_name).relative_to("virtual-cell-challenge/2025")


def _inspect_assets(asset_dir: Path) -> tuple[list[dict[str, object]], list[str]]:
    records: list[dict[str, object]] = []
    blockers: list[str] = []
    for official in OFFICIAL_OBJECTS:
        path = _asset_path(asset_dir, official)
        record: dict[str, object] = {
            **asdict(official),
            "version_or_generation": official.generation,
            "source_uri": official.source_uri,
            "local_path": str(path.resolve()),
            "exists": path.is_file(),
            "sha256": None,
            "license_or_terms": {
                "status": "open_dataset_no_explicit_license_identifier",
                "source": (
                    "https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/README.md"
                ),
                "note": (
                    "Arc describes the Atlas as open datasets; no SPDX or explicit "
                    "dataset license identifier was found in the official repository "
                    "or public object metadata."
                ),
            },
            "acquired_at": None,
        }
        if path.is_file():
            stat = path.stat()
            actual_bytes = stat.st_size
            record["actual_bytes"] = actual_bytes
            record["acquired_at"] = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
            if actual_bytes == official.bytes:
                record["sha256"] = _sha256(path)
            else:
                blockers.append(
                    f"asset_size_mismatch:{official.logical_name}:"
                    f"expected={official.bytes}:actual={actual_bytes}"
                )
        else:
            blockers.append(f"asset_missing:{official.logical_name}")
        records.append(record)
    return records, blockers


def _inspect_checkpoint(checkpoint_dir: Path | None) -> tuple[dict[str, object], list[str]]:
    if checkpoint_dir is None:
        return {"configured": False}, ["checkpoint_dir_not_configured"]
    resolved = checkpoint_dir.resolve()
    missing = [name for name in STATE_REQUIRED_FILES if not (resolved / name).is_file()]
    evidence: dict[str, object] = {
        "configured": True,
        "path": str(resolved),
        "required_files": list(STATE_REQUIRED_FILES),
        "missing_files": missing,
        "expected_checkpoint_sha256": STATE_CHECKPOINT_SHA256,
        "checkpoint_sha256": None,
    }
    blockers = [f"checkpoint_file_missing:{name}" for name in missing]
    checkpoint = resolved / "checkpoints/best.ckpt"
    if checkpoint.is_file():
        actual = _sha256(checkpoint)
        evidence["checkpoint_sha256"] = actual
        if actual != STATE_CHECKPOINT_SHA256:
            blockers.append("checkpoint_digest_mismatch")
    return evidence, blockers


def _inspect_gcloud_archive(
    run_dir: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    archive = run_dir / "tools" / GCLOUD_ARCHIVE_NAME
    record: dict[str, object] = {
        "logical_name": "google_cloud_cli",
        "source_uri": GCLOUD_ARCHIVE_URL,
        "version_or_generation": GCLOUD_VERSION,
        "bytes": GCLOUD_ARCHIVE_BYTES,
        "local_path": str(archive.resolve()),
        "exists": archive.is_file(),
        "sha256": None,
        "license_or_terms": "Google Cloud SDK bundled LICENSE file",
        "acquired_at": None,
        "verified": False,
    }
    if archive.is_file():
        record["actual_bytes"] = archive.stat().st_size
        record["sha256"] = _sha256(archive)
        record["acquired_at"] = datetime.fromtimestamp(
            archive.stat().st_mtime, timezone.utc
        ).isoformat()
        record["verified"] = (
            record["actual_bytes"] == GCLOUD_ARCHIVE_BYTES
            and record["sha256"] == GCLOUD_ARCHIVE_SHA256
        )
    failed: list[dict[str, object]] = []
    for path in sorted((run_dir / "tools").glob(f"{GCLOUD_ARCHIVE_NAME}.invalid.*")):
        failed.append(
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "status": "failed_download_not_used",
                "reason": "archive integrity check reported trailing garbage",
            }
        )
    return record, failed


def _inspect_cell_eval_archive(run_dir: Path) -> dict[str, object]:
    archive = run_dir / "tools" / CELL_EVAL_SOURCE_ARCHIVE_NAME
    record: dict[str, object] = {
        "logical_name": "cell_eval_source",
        "source_uri": CELL_EVAL_SOURCE_ARCHIVE_URL,
        "version_or_generation": CELL_EVAL_COMMIT,
        "bytes": CELL_EVAL_SOURCE_ARCHIVE_BYTES,
        "local_path": str(archive.resolve()),
        "exists": archive.is_file(),
        "sha256": None,
        "license_or_terms": "cell-eval repository source terms; no LICENSE file at pinned commit",
        "acquired_at": None,
        "verified": False,
    }
    if archive.is_file():
        record["actual_bytes"] = archive.stat().st_size
        record["sha256"] = _sha256(archive)
        record["acquired_at"] = datetime.fromtimestamp(
            archive.stat().st_mtime, timezone.utc
        ).isoformat()
        record["verified"] = (
            record["actual_bytes"] == CELL_EVAL_SOURCE_ARCHIVE_BYTES
            and record["sha256"] == CELL_EVAL_SOURCE_ARCHIVE_SHA256
        )
    return record


def _inspect_image(
    state_image: str | None,
    run_command: CommandRunner,
) -> tuple[dict[str, object], list[str]]:
    if state_image is None:
        return {"configured": False}, ["state_image_not_configured"]
    if "@sha256:" not in state_image:
        return {"configured": True, "reference": state_image}, ["state_image_not_immutable"]
    inspect = run_command(("podman", "image", "inspect", state_image))
    evidence = {
        "configured": True,
        "reference": state_image,
        "inspect": _parsed_command_evidence(inspect),
    }
    if not inspect.available:
        return evidence, ["podman_not_available"]
    if inspect.exit_code != 0:
        return evidence, ["state_image_not_locally_inspectable"]
    try:
        inspected = json.loads(inspect.stdout)
        inspected = inspected[0] if isinstance(inspected, list) else inspected
        repo_digests = inspected["RepoDigests"]
        labels = inspected["Config"]["Labels"]
    except (IndexError, KeyError, TypeError, json.JSONDecodeError):
        return evidence, ["state_image_inspect_schema_unrecognized"]
    evidence["repo_digests"] = repo_digests
    evidence["labels"] = labels
    blockers: list[str] = []
    if state_image not in repo_digests:
        blockers.append("state_image_repo_digest_mismatch")
    label_digest = labels.get("org.opencontainers.image.state.checkpoint.sha256")
    evidence["checkpoint_label_sha256"] = label_digest
    if label_digest != STATE_CHECKPOINT_SHA256:
        blockers.append("state_image_checkpoint_label_mismatch")
    checkpoint_probe = run_command(
        (
            "podman",
            "run",
            "--rm",
            "--network=none",
            "--entrypoint",
            "sha256sum",
            state_image,
            "/models/fewshot/k562/checkpoints/best.ckpt",
        )
    )
    evidence["checkpoint_probe"] = _command_evidence(checkpoint_probe)
    baked_digest = checkpoint_probe.stdout.split(maxsplit=1)[0] if checkpoint_probe.stdout else None
    evidence["baked_checkpoint_sha256"] = baked_digest
    evidence["baked_checkpoint_verified"] = (
        checkpoint_probe.exit_code == 0 and baked_digest == STATE_CHECKPOINT_SHA256
    )
    if not evidence["baked_checkpoint_verified"]:
        blockers.append("state_image_baked_checkpoint_unverified")
    return evidence, blockers


def _git_evidence(run_command: CommandRunner) -> dict[str, object]:
    revision = run_command(("git", "rev-parse", "HEAD"))
    status = run_command(("git", "status", "--short"))
    return {
        "revision": _command_evidence(revision),
        "status": _command_evidence(status),
    }


def _preflight_report(audit: dict[str, object]) -> str:
    host = audit["host"]
    state = audit["state"]
    assert isinstance(host, dict)
    assert isinstance(state, dict)
    image = state["image"]
    assert isinstance(image, dict)
    blockers = audit["blockers"]
    assert isinstance(blockers, list)
    blocker_lines = "\n".join(f"- `{blocker}`" for blocker in blockers)
    return f"""# VCC 2025 frozen-VC analog experiment

## Status

Result classification: `engineering_blocked` during preflight. No biological
prediction or benchmark evaluation was run, and no metric is reported.

## Verified local facts

- STATE image: `{image.get("reference")}`
- Baked checkpoint SHA-256: `{image.get("baked_checkpoint_sha256")}`
- Baked checkpoint bytes verified: `{image.get("baked_checkpoint_verified")}`
- Host Python is STATE-compatible: `{host.get("python_state_compatible")}`
- Fixed gcloud is available: `{host["gcloud"].get("available")}`
- Planned official VCC asset bytes: `{host["disk"]["planned_asset_bytes"]}`
- Free bytes on the intended asset volume: `{host["disk"]["free_bytes"]}`

## Blocking evidence

{blocker_lines}

See `audit.json` for command evidence and the generation-pinned, non-recursive
download plan. `assets/asset_manifest.json` contains no acquired asset digest
because preflight does not download files.

The PDS/DES/MAE field mapping is source-verified in
`protocol/official_metric_mapping.json`. Its synthetic schema/direction
conformance check remains `not_run`, so scoring is not yet enabled.

## Metrics and scientific conclusion

PDS, DES, MAE, paired bootstrap intervals, method manifest, and test-once ledger
are absent by construction. Reporting any of them before these blockers are
resolved would mislabel a failed preflight as benchmark performance.
"""


def _official_metric_mapping() -> dict[str, object]:
    runner = (
        "https://github.com/ArcInstitute/cell-eval/blob/"
        f"{CELL_EVAL_COMMIT}/src/cell_eval/_pipeline/_runner.py"
    )
    registry = (
        "https://github.com/ArcInstitute/cell-eval/blob/"
        f"{CELL_EVAL_COMMIT}/src/cell_eval/metrics/_impl.py"
    )
    arc_metrics = (
        "https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/"
        "virtual-cell-challenge/README.md#metrics"
    )
    return {
        "schema_version": 1,
        "status": "source_verified_conformance_not_run",
        "cell_eval": {
            "version": CELL_EVAL_VERSION,
            "git_commit": CELL_EVAL_COMMIT,
            "profile": "vcc",
            "raw_per_perturbation_file": "results.csv",
            "raw_aggregate_file": "agg_results.csv",
            "aggregate_statistic": "mean",
        },
        "metrics": [
            {
                "display_name": "PDS",
                "cell_eval_field": "discrimination_score_l1",
                "direction": "higher_is_better",
                "source_symbol": "MetricPipeline(profile='pds')",
                "evidence": [
                    f"{runner}#L74-L77",
                    f"{registry}#L65-L73",
                    arc_metrics,
                ],
                "verification": (
                    "The dedicated pds profile selects only discrimination_score_l1; "
                    "Arc documents PDS as perturbation discrimination and the 2025 "
                    "wrap-up states that it uses L1 distance."
                ),
            },
            {
                "display_name": "DES",
                "cell_eval_field": "overlap_at_N",
                "direction": "higher_is_better",
                "source_symbol": "VCC_METRICS / de_overlap_metric",
                "evidence": [
                    f"{runner}#L21-L25",
                    f"{registry}#L84-L94",
                    arc_metrics,
                ],
                "verification": (
                    "The vcc profile has exactly one DE metric, overlap_at_N; its "
                    "registry entry computes overlap of the full significant DE-gene "
                    "set, matching Arc's DES definition."
                ),
            },
            {
                "display_name": "MAE",
                "cell_eval_field": "mae",
                "direction": "lower_is_better",
                "source_symbol": "metrics_registry['mae']",
                "evidence": [
                    f"{runner}#L21-L25",
                    f"{registry}#L41-L47",
                    arc_metrics,
                ],
                "verification": "The vcc profile and registry use the literal mae field.",
            },
        ],
        "synthetic_conformance": {
            "status": "not_run",
            "permitted_claim": "schema_and_direction_only",
            "benchmark_performance": False,
        },
    }


def run_preflight(config: PreflightConfig, *, run_command: CommandRunner = _run_command) -> int:
    """Record host and asset facts, returning nonzero when execution is blocked."""

    started_at = _utc_now()
    config.run_dir.mkdir(parents=True, exist_ok=True)
    disk_path = config.asset_dir if config.asset_dir.exists() else config.asset_dir.parent
    free = shutil.disk_usage(disk_path)
    required_asset_bytes = sum(item.bytes for item in OFFICIAL_OBJECTS)
    blockers: list[str] = []
    if free.free < required_asset_bytes:
        blockers.append("insufficient_asset_volume_space")

    gpu = run_command(
        (
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        )
    )
    if not gpu.available or gpu.exit_code != 0 or not gpu.stdout:
        blockers.append("gpu_unavailable")

    podman_version = run_command(("podman", "--version"))
    if not podman_version.available or podman_version.exit_code != 0:
        blockers.append("podman_unavailable")
    image, image_blockers = _inspect_image(config.state_image, run_command)
    blockers.extend(image_blockers)

    checkpoint, checkpoint_blockers = _inspect_checkpoint(config.checkpoint_dir)
    image_has_checkpoint = image.get("baked_checkpoint_verified") is True
    checkpoint["satisfied_by_verified_image"] = image_has_checkpoint
    if not image_has_checkpoint:
        blockers.extend(checkpoint_blockers)

    python_compatible = (3, 11) <= sys.version_info[:2] < (3, 13)
    if not python_compatible and image_blockers:
        blockers.append("no_python_311_312_or_usable_state_image")

    gcloud = run_command((config.gcloud_bin, "version", "--format=json"))
    gcloud_version: str | None = None
    if gcloud.exit_code == 0:
        try:
            gcloud_version = json.loads(gcloud.stdout).get("Google Cloud SDK")
        except (AttributeError, json.JSONDecodeError):
            pass
    gcloud_archive, failed_acquisitions = _inspect_gcloud_archive(config.run_dir)
    cell_eval_archive = _inspect_cell_eval_archive(config.run_dir)
    assets, asset_blockers = _inspect_assets(config.asset_dir)
    blockers.extend(asset_blockers)
    assets_complete = not asset_blockers
    if not assets_complete:
        if not gcloud.available or gcloud.exit_code != 0:
            blockers.append("gcloud_unavailable_for_missing_assets")
        elif gcloud_version != GCLOUD_VERSION:
            blockers.append("gcloud_version_not_pinned")
        if not config.requester_pays_project:
            blockers.append("requester_pays_project_not_configured")

    blockers = sorted(set(blockers))
    status = "ready" if not blockers else "engineering_blocked"
    audit = {
        "schema_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "phase": "preflight",
        "status": status,
        "started_at": started_at,
        "completed_at": _utc_now(),
        "blockers": blockers,
        "host": {
            "platform": platform.platform(),
            "python": sys.version,
            "python_state_compatible": python_compatible,
            "disk": {
                "path": str(config.asset_dir.resolve()),
                "total_bytes": free.total,
                "used_bytes": free.used,
                "free_bytes": free.free,
                "planned_asset_bytes": required_asset_bytes,
            },
            "gpu": _command_evidence(gpu),
            "podman": _command_evidence(podman_version),
            "gcloud": _command_evidence(gcloud),
        },
        "git": _git_evidence(run_command),
        "state": {"image": image, "checkpoint": checkpoint},
        "requester_pays_project": config.requester_pays_project,
        "official_assets": assets,
        "tool_assets": [gcloud_archive, cell_eval_archive],
        "failed_acquisitions": failed_acquisitions,
        "download_policy": {
            "bucket": "gs://arc-institute-virtual-cell-atlas/virtual-cell-challenge/2025/",
            "object_listing_source": (
                "https://storage.googleapis.com/storage/v1/b/"
                "arc-institute-virtual-cell-atlas/o?"
                "prefix=virtual-cell-challenge/2025/"
            ),
            "object_listing_retrieved_at": "2026-08-26",
            "recursive_download_forbidden": True,
            "fastq_excluded": True,
            "objects": [
                {
                    **asdict(item),
                    "source_uri": item.source_uri,
                    "generation_pinned_uri": f"{item.source_uri}#{item.generation}",
                }
                for item in OFFICIAL_OBJECTS
            ],
        },
    }
    _write_json_atomic(config.run_dir / "audit.json", audit)
    prior_experiment_path = config.run_dir / "experiment.yaml"
    prior_amendments: list[object] = []
    if prior_experiment_path.is_file():
        try:
            prior_experiment = json.loads(prior_experiment_path.read_text(encoding="utf-8"))
            candidate_amendments = prior_experiment.get("protocol_amendments", [])
            if isinstance(candidate_amendments, list):
                prior_amendments = candidate_amendments
        except (OSError, AttributeError, json.JSONDecodeError):
            prior_amendments = []
    _write_json_atomic(
        config.run_dir / "experiment.yaml",
        {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "phase": "preflight",
            "protocol_amendments": prior_amendments,
            "protected_response_policy": "evaluator_only",
            "test_evaluations_allowed": 1,
        },
    )
    _write_json_atomic(
        config.run_dir / "assets/asset_manifest.json",
        {"assets": [*assets, gcloud_archive, cell_eval_archive]},
    )
    _write_json_atomic(
        config.run_dir / "protocol/official_metric_mapping.json",
        _official_metric_mapping(),
    )
    _write_json_atomic(
        config.run_dir / "environment.lock",
        {
            "schema_version": 1,
            "host_python": sys.version,
            "state": {
                "arc_state_version": image.get("labels", {}).get(
                    "org.opencontainers.image.version"
                ),
                "image_reference": image.get("reference"),
                "image_inspect_stdout_sha256": image.get("inspect", {}).get("stdout_sha256"),
                "checkpoint_sha256": image.get("baked_checkpoint_sha256"),
            },
            "cell_eval": {
                "planned_version": CELL_EVAL_VERSION,
                "planned_git_commit": CELL_EVAL_COMMIT,
                "source_archive_url": CELL_EVAL_SOURCE_ARCHIVE_URL,
                "source_archive_sha256_observed": CELL_EVAL_SOURCE_ARCHIVE_SHA256,
                "source_archive_bytes": CELL_EVAL_SOURCE_ARCHIVE_BYTES,
                "source_archive_verified": cell_eval_archive["verified"],
                "installed_and_verified": False,
            },
            "gcloud": {
                "version": gcloud_version,
                "binary": config.gcloud_bin,
                "archive_url": GCLOUD_ARCHIVE_URL,
                "archive_bytes": GCLOUD_ARCHIVE_BYTES,
                "archive_sha256": GCLOUD_ARCHIVE_SHA256,
                "archive_verified": gcloud_archive["verified"],
            },
        },
    )
    checksums = "".join(
        f"{record['sha256']}  {record['local_path']}\n"
        for record in [*assets, gcloud_archive, cell_eval_archive]
        if record["sha256"] is not None
    )
    checksums_path = config.run_dir / "assets/checksums.sha256"
    checksums_path.write_text(checksums, encoding="utf-8")
    (config.run_dir / "report.md").write_text(_preflight_report(audit), encoding="utf-8")
    _append_jsonl(
        config.run_dir / "commands.jsonl",
        {
            "phase": "preflight",
            "started_at": started_at,
            "completed_at": audit["completed_at"],
            "argv": sys.argv,
            "exit_code": 0 if status == "ready" else 2,
        },
    )
    print(json.dumps({"status": status, "blockers": blockers}, sort_keys=True))
    return 0 if status == "ready" else 2


def _write_acquisition_audit(
    config: AcquisitionConfig,
    *,
    started_at: str,
    status: str,
    blockers: list[str],
    remote_metadata: list[dict[str, object]],
    commands: list[dict[str, object]],
    acquired_assets: list[dict[str, object]],
) -> None:
    _write_json_atomic(
        config.run_dir / "acquisition_audit.json",
        {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "phase": "acquire_vcc",
            "status": status,
            "started_at": started_at,
            "completed_at": _utc_now(),
            "requester_pays_project": config.requester_pays_project,
            "blockers": blockers,
            "remote_metadata": remote_metadata,
            "commands": commands,
            "acquired_assets": acquired_assets,
        },
    )


def acquire_vcc_assets(
    config: AcquisitionConfig,
    *,
    objects: Sequence[OfficialObject] = OFFICIAL_OBJECTS,
    metadata_command: CommandRunner = _run_command,
    transfer_command: CommandRunner = _run_transfer_command,
) -> int:
    """Acquire only the generation-pinned official files after metadata validation."""

    started_at = _utc_now()
    blockers: list[str] = []
    commands: list[dict[str, object]] = []
    remote_metadata: list[dict[str, object]] = []
    acquired_assets: list[dict[str, object]] = []
    if not config.requester_pays_project.strip():
        blockers.append("requester_pays_project_not_configured")
    version_result = metadata_command((config.gcloud_bin, "version", "--format=json"))
    commands.append(_digested_command_evidence(version_result))
    try:
        actual_version = json.loads(version_result.stdout).get("Google Cloud SDK")
    except (AttributeError, json.JSONDecodeError):
        actual_version = None
    if version_result.exit_code != 0 or actual_version != GCLOUD_VERSION:
        blockers.append("gcloud_version_not_pinned")
    if blockers:
        _write_acquisition_audit(
            config,
            started_at=started_at,
            status="engineering_blocked",
            blockers=blockers,
            remote_metadata=remote_metadata,
            commands=commands,
            acquired_assets=acquired_assets,
        )
        return 2

    for official in objects:
        describe = metadata_command(
            (
                config.gcloud_bin,
                "storage",
                "objects",
                "describe",
                official.source_uri,
                f"--billing-project={config.requester_pays_project}",
                "--format=json(name,generation,size,timeCreated,updated,md5Hash,crc32c)",
                "--quiet",
            )
        )
        commands.append(_digested_command_evidence(describe))
        if describe.exit_code != 0:
            blockers.append(f"remote_metadata_failed:{official.logical_name}")
            continue
        try:
            metadata = json.loads(describe.stdout)
        except json.JSONDecodeError:
            blockers.append(f"remote_metadata_invalid_json:{official.logical_name}")
            continue
        remote_metadata.append({"logical_name": official.logical_name, **metadata})
        if metadata.get("name") != official.object_name:
            blockers.append(f"remote_name_mismatch:{official.logical_name}")
        if str(metadata.get("generation")) != official.generation:
            blockers.append(f"remote_generation_mismatch:{official.logical_name}")
        if int(metadata.get("size", -1)) != official.bytes:
            blockers.append(f"remote_size_mismatch:{official.logical_name}")
    if blockers:
        _write_acquisition_audit(
            config,
            started_at=started_at,
            status="engineering_blocked",
            blockers=sorted(set(blockers)),
            remote_metadata=remote_metadata,
            commands=commands,
            acquired_assets=acquired_assets,
        )
        return 2

    metadata_by_name = {item["logical_name"]: item for item in remote_metadata}
    for official in objects:
        destination = _asset_path(config.asset_dir, official)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            blockers.append(f"refusing_existing_unverified_asset:{official.logical_name}")
            break
        partial = destination.with_name(
            f".{destination.name}.{official.generation}.{os.getpid()}.partial"
        )
        copy = transfer_command(
            (
                config.gcloud_bin,
                "storage",
                "cp",
                official.source_uri,
                str(partial),
                f"--billing-project={config.requester_pays_project}",
                f"--if-generation-match={official.generation}",
                "--quiet",
            )
        )
        commands.append(_digested_command_evidence(copy))
        if copy.exit_code != 0:
            blockers.append(f"download_failed:{official.logical_name}")
            break
        if not partial.is_file() or partial.stat().st_size != official.bytes:
            blockers.append(f"download_size_mismatch:{official.logical_name}")
            break
        digest = _sha256(partial)
        os.replace(partial, destination)
        acquired_assets.append(
            {
                **asdict(official),
                "source_uri": official.source_uri,
                "version_or_generation": official.generation,
                "local_path": str(destination.resolve()),
                "sha256": digest,
                "license_or_terms": {
                    "status": "open_dataset_no_explicit_license_identifier",
                    "source": (
                        "https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/README.md"
                    ),
                },
                "acquired_at": _utc_now(),
                "remote_metadata": metadata_by_name[official.logical_name],
            }
        )

    status = (
        "acquired"
        if not blockers and len(acquired_assets) == len(objects)
        else "engineering_blocked"
    )
    _write_acquisition_audit(
        config,
        started_at=started_at,
        status=status,
        blockers=sorted(set(blockers)),
        remote_metadata=remote_metadata,
        commands=commands,
        acquired_assets=acquired_assets,
    )
    for command in commands:
        _append_jsonl(
            config.run_dir / "commands.jsonl",
            {"phase": "acquire_vcc", "completed_at": _utc_now(), **command},
        )
    if status != "acquired":
        return 2
    gcloud_archive, _failed = _inspect_gcloud_archive(config.run_dir)
    cell_eval_archive = _inspect_cell_eval_archive(config.run_dir)
    _write_json_atomic(
        config.run_dir / "assets/asset_manifest.json",
        {"assets": [*acquired_assets, gcloud_archive, cell_eval_archive]},
    )
    checksums = "".join(
        f"{record['sha256']}  {record['local_path']}\n"
        for record in [*acquired_assets, gcloud_archive, cell_eval_archive]
        if record["sha256"] is not None
    )
    (config.run_dir / "assets/checksums.sha256").write_text(checksums, encoding="utf-8")
    return 0


def _public_metadata_url(official: OfficialObject) -> str:
    encoded = quote(official.object_name, safe="")
    return (
        "https://storage.googleapis.com/storage/v1/b/"
        f"arc-institute-virtual-cell-atlas/o/{encoded}"
        f"?generation={official.generation}"
        "&fields=name,generation,size,timeCreated,updated,md5Hash,crc32c"
    )


def _public_media_url(official: OfficialObject) -> str:
    encoded = quote(official.object_name, safe="")
    return (
        "https://storage.googleapis.com/download/storage/v1/b/"
        f"arc-institute-virtual-cell-atlas/o/{encoded}"
        f"?generation={official.generation}&alt=media"
    )


def _read_public_metadata(official: OfficialObject) -> dict[str, object]:
    request = Request(_public_metadata_url(official), method="GET")
    for attempt in range(5):
        try:
            with urlopen(  # noqa: S310 - pinned official host
                request, timeout=30
            ) as response:
                payload = response.read()
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    metadata = json.loads(payload)
    if not isinstance(metadata, dict):
        raise ValueError("public object metadata must be a JSON object")
    return metadata


def _download_public_object(
    official: OfficialObject,
    partial: Path,
) -> dict[str, object]:
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > official.bytes:
        raise ValueError("partial file is larger than the pinned object")
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = Request(_public_media_url(official), headers=headers, method="GET")
    with urlopen(request, timeout=60) as response:  # noqa: S310 - pinned official host
        status = response.status
        generation = response.headers.get("x-goog-generation")
        if generation != official.generation:
            raise ValueError(
                f"media generation mismatch: expected {official.generation}, got {generation}"
            )
        if offset and status != 206:
            raise ValueError("server did not honor the requested resume range")
        if not offset and status not in {200, 206}:
            raise ValueError(f"unexpected media response status: {status}")
        content_range = response.headers.get("content-range")
        if offset and (
            content_range is None
            or not content_range.startswith(f"bytes {offset}-")
            or not content_range.endswith(f"/{official.bytes}")
        ):
            raise ValueError("media response has an unexpected content range")
        mode = "ab" if offset else "xb"
        with partial.open(mode) as handle:
            while block := response.read(8 * 1024 * 1024):
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        return {
            "url": _public_media_url(official),
            "status": status,
            "resumed_from_byte": offset,
            "content_range": content_range,
            "etag": response.headers.get("etag"),
            "generation": generation,
        }


def _record_anonymous_transport_amendment(run_dir: Path) -> None:
    experiment_path = run_dir / "experiment.yaml"
    if experiment_path.is_file():
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    else:
        experiment = {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "phase": "acquisition",
            "protected_response_policy": "evaluator_only",
            "test_evaluations_allowed": 1,
            "protocol_amendments": [],
        }
    amendments = experiment.setdefault("protocol_amendments", [])
    amendment_id = "2026-08-27-generation-pinned-anonymous-gcs-transport"
    if not any(item.get("id") == amendment_id for item in amendments):
        amendments.append(
            {
                "id": amendment_id,
                "recorded_at": _utc_now(),
                "scope": "asset_transport_only",
                "change": (
                    "Allow anonymous HTTPS reads from the official GCS JSON media "
                    "endpoint when object name, generation, and size match the frozen plan."
                ),
                "reason": (
                    "A 2026-08-27 one-byte probe returned HTTP 206 and the pinned "
                    "generation, while fixed gcloud 582.0.0 required an authenticated "
                    "account despite the same object being publicly readable."
                ),
                "invariants_unchanged": [
                    "official bucket and object names",
                    "object generations and advertised sizes",
                    "local SHA-256 recording",
                    "official split and evaluator contracts",
                    "protected response isolation and test-once policy",
                ],
                "authorization": (
                    "user follow-up on 2026-08-27 (translated): Can't you download it?"
                ),
            }
        )
    _write_json_atomic(experiment_path, experiment)


def _existing_asset_digest(
    destination: Path,
    official: OfficialObject,
    metadata: dict[str, object],
    prior_sha256: str | None,
) -> str | None:
    """Return SHA-256 only when an already-published asset is independently verified."""

    if not destination.is_file() or destination.stat().st_size != official.bytes:
        return None
    digest = _sha256(destination)
    if prior_sha256 is not None:
        return digest if digest == prior_sha256 else None
    remote_md5 = metadata.get("md5Hash")
    if isinstance(remote_md5, str):
        local_md5 = hashlib.md5(usedforsecurity=False)  # noqa: S324
        with destination.open("rb") as handle:
            while block := handle.read(8 * 1024 * 1024):
                local_md5.update(block)
        if base64.b64encode(local_md5.digest()).decode("ascii") == remote_md5:
            return digest
    remote_crc32c = metadata.get("crc32c")
    if isinstance(remote_crc32c, str) and _crc32c_base64(destination) == remote_crc32c:
        return digest
    return None


def _crc32c_base64(path: Path) -> str:
    """Compute GCS CRC32C, with a dependency-free fallback for minimal runtimes."""

    if google_crc32c is not None:
        checksum = google_crc32c.Checksum()
        with path.open("rb") as handle:
            while block := handle.read(8 * 1024 * 1024):
                checksum.update(block)
        return base64.b64encode(checksum.digest()).decode("ascii")
    table = []
    for value in range(256):
        crc = value
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        table.append(crc)
    crc = 0xFFFFFFFF
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            for byte in block:
                crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    encoded = (crc ^ 0xFFFFFFFF).to_bytes(4, "big")
    return base64.b64encode(encoded).decode("ascii")


def _anonymous_asset_record(
    official: OfficialObject,
    destination: Path,
    digest: str,
    metadata: dict[str, object],
) -> dict[str, object]:
    return {
        **asdict(official),
        "source_uri": _public_media_url(official),
        "version_or_generation": official.generation,
        "local_path": str(destination.resolve()),
        "sha256": digest,
        "license_or_terms": {
            "status": "open_dataset_no_explicit_license_identifier",
            "source": (
                "https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/README.md"
            ),
        },
        "acquired_at": _utc_now(),
        "remote_metadata": metadata,
    }


def acquire_vcc_assets_https(
    config: AnonymousAcquisitionConfig,
    *,
    objects: Sequence[OfficialObject] = OFFICIAL_OBJECTS,
    metadata_reader: Callable[[OfficialObject], dict[str, object]] = _read_public_metadata,
    downloader: Callable[[OfficialObject, Path], dict[str, object]] = _download_public_object,
) -> int:
    """Acquire generation-pinned official objects through public GCS HTTPS."""

    started_at = _utc_now()
    _record_anonymous_transport_amendment(config.run_dir)
    blockers: list[str] = []
    remote_metadata: list[dict[str, object]] = []
    transfers: list[dict[str, object]] = []
    acquired_assets: list[dict[str, object]] = []
    prior_sha256: dict[str, str] = {}
    prior_audit_path = config.run_dir / "acquisition_audit.json"
    if prior_audit_path.is_file():
        try:
            prior_audit = json.loads(prior_audit_path.read_text(encoding="utf-8"))
            prior_sha256 = {
                item["logical_name"]: item["sha256"]
                for item in prior_audit.get("acquired_assets", [])
                if isinstance(item.get("logical_name"), str)
                and isinstance(item.get("sha256"), str)
                and item.get("generation")
                == next(
                    (
                        candidate.generation
                        for candidate in objects
                        if candidate.logical_name == item["logical_name"]
                    ),
                    None,
                )
            }
        except (OSError, ValueError, json.JSONDecodeError):
            prior_sha256 = {}
    for official in objects:
        try:
            metadata = metadata_reader(official)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            blockers.append(
                f"remote_metadata_failed:{official.logical_name}:{type(error).__name__}"
            )
            continue
        remote_metadata.append({"logical_name": official.logical_name, **metadata})
        if metadata.get("name") != official.object_name:
            blockers.append(f"remote_name_mismatch:{official.logical_name}")
        if str(metadata.get("generation")) != official.generation:
            blockers.append(f"remote_generation_mismatch:{official.logical_name}")
        if int(metadata.get("size", -1)) != official.bytes:
            blockers.append(f"remote_size_mismatch:{official.logical_name}")
    if not blockers:
        metadata_by_name = {item["logical_name"]: item for item in remote_metadata}
        download_order = sorted(objects, key=lambda item: (item.bytes, item.logical_name))
        for official in download_order:
            destination = _asset_path(config.asset_dir, official)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                metadata = metadata_by_name[official.logical_name]
                digest = _existing_asset_digest(
                    destination,
                    official,
                    metadata,
                    prior_sha256.get(official.logical_name),
                )
                if digest is None:
                    blockers.append(f"refusing_existing_unverified_asset:{official.logical_name}")
                    break
                transfers.append(
                    {
                        "logical_name": official.logical_name,
                        "status": "reused_verified_existing",
                    }
                )
                acquired_assets.append(
                    _anonymous_asset_record(official, destination, digest, metadata)
                )
                continue
            partial = destination.with_name(f".{destination.name}.{official.generation}.partial")
            try:
                transfer = downloader(official, partial)
            except (OSError, ValueError) as error:
                blockers.append(f"download_failed:{official.logical_name}:{type(error).__name__}")
                transfers.append(
                    {
                        "logical_name": official.logical_name,
                        "status": "failed_partial_retained",
                        "partial_path": str(partial.resolve()),
                        "partial_bytes": partial.stat().st_size if partial.exists() else 0,
                        "error": str(error),
                    }
                )
                break
            transfers.append({"logical_name": official.logical_name, **transfer})
            if not partial.is_file() or partial.stat().st_size != official.bytes:
                blockers.append(f"download_size_mismatch:{official.logical_name}")
                break
            digest = _sha256(partial)
            os.replace(partial, destination)
            acquired_assets.append(
                _anonymous_asset_record(
                    official,
                    destination,
                    digest,
                    metadata_by_name[official.logical_name],
                )
            )
    status = (
        "acquired"
        if not blockers and len(acquired_assets) == len(objects)
        else "engineering_blocked"
    )
    audit = {
        "schema_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "phase": "acquire_vcc_https",
        "status": status,
        "started_at": started_at,
        "completed_at": _utc_now(),
        "access_mode": "anonymous_generation_pinned_gcs_https",
        "blockers": blockers,
        "remote_metadata": remote_metadata,
        "transfers": transfers,
        "acquired_assets": acquired_assets,
    }
    _write_json_atomic(config.run_dir / "acquisition_audit.json", audit)
    _append_jsonl(
        config.run_dir / "commands.jsonl",
        {
            "phase": "acquire_vcc_https",
            "started_at": started_at,
            "completed_at": audit["completed_at"],
            "argv": sys.argv,
            "exit_code": 0 if status == "acquired" else 2,
        },
    )
    if status != "acquired":
        return 2
    gcloud_archive, _failed = _inspect_gcloud_archive(config.run_dir)
    cell_eval_archive = _inspect_cell_eval_archive(config.run_dir)
    all_assets = [*acquired_assets, gcloud_archive, cell_eval_archive]
    _write_json_atomic(config.run_dir / "assets/asset_manifest.json", {"assets": all_assets})
    checksums = "".join(
        f"{record['sha256']}  {record['local_path']}\n"
        for record in all_assets
        if record["sha256"] is not None
    )
    (config.run_dir / "assets/checksums.sha256").write_text(checksums, encoding="utf-8")
    return 0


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


if __name__ == "__main__":
    main()
