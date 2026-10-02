"""Acquire generation-pinned VCC assets and record transfer evidence."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

try:
    import google_crc32c
except ImportError:
    google_crc32c = None

from .preflight import (
    EXPERIMENT_ID,
    GCLOUD_VERSION,
    OFFICIAL_OBJECTS,
    AcquisitionConfig,
    AnonymousAcquisitionConfig,
    CommandRunner,
    OfficialObject,
    _append_jsonl,
    _asset_path,
    _digested_command_evidence,
    _inspect_cell_eval_archive,
    _inspect_gcloud_archive,
    _run_command,
    _run_transfer_command,
    _sha256,
    _utc_now,
    _write_json_atomic,
)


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
                "authorization": "user follow-up on 2026-08-27: 你没得下载嘛？",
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
