"""Import captured foundation inputs without rewriting their content identities."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    PathwayEnrichmentProfile,
)

from .tool_bundle_config import CapturedArtifactConfig, FoundationBundleConfig


def verify_bound_file(binding: CapturedArtifactConfig, root: Path, *, max_bytes: int) -> None:
    descriptor = os.open(root / binding.path, os.O_RDONLY | os.O_NONBLOCK)
    digest = hashlib.sha256()
    total = 0
    with os.fdopen(descriptor, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("captured artifact must be a regular file")
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("captured artifact exceeds its byte limit")
            digest.update(chunk)
    if "sha256:" + digest.hexdigest() != binding.digest:
        raise ValueError("captured artifact digest mismatch")


def read_bound_bytes(binding: CapturedArtifactConfig, root: Path, *, max_bytes: int) -> bytes:
    descriptor = os.open(root / binding.path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("captured artifact must be a regular file")
        payload = source.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("captured artifact exceeds its byte limit")
    if "sha256:" + hashlib.sha256(payload).hexdigest() != binding.digest:
        raise ValueError("captured artifact digest mismatch")
    return payload


def stage_foundation_inputs(
    binding: FoundationBundleConfig,
    *,
    root: Path,
    store: ArtifactStore,
    candidate_ids: tuple[str, ...],
):
    manifest_bytes = read_bound_bytes(binding.response_manifest, root, max_bytes=16 * 1024 * 1024)
    manifest = json.loads(manifest_bytes)
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("kind") != "state_response"
        or not isinstance(manifest.get("revision"), str)
        or not manifest["revision"].strip()
    ):
        raise ValueError("captured input must be a version-1 STATE response manifest")
    data = manifest.get("data")
    if not isinstance(data, dict) or data.get("candidate_ids") != list(candidate_ids):
        raise ValueError("manifest candidate order must match the configured task")
    if type(data.get("candidate_count")) is not int or data["candidate_count"] != len(
        candidate_ids
    ):
        raise ValueError("manifest candidate_count is inconsistent")
    if data.get("predicted_cells_media_type") != PREDICTED_CELLS_ARTIFACT_TYPE:
        raise ValueError("manifest matrix media type is not supported")
    matrix_digest = binding.response_matrix.digest.removeprefix("sha256:")
    if data.get("predicted_cells_artifact_id") != matrix_digest:
        raise ValueError("manifest must reference the bound matrix content identity")

    profile = None
    if binding.pathway_profile is not None:
        payload = read_bound_bytes(binding.pathway_profile, root, max_bytes=16 * 1024 * 1024)
        raw_profile = json.loads(payload)
        if (
            not isinstance(raw_profile, dict)
            or not isinstance(raw_profile.get("gene_sets"), dict)
            or not isinstance(raw_profile.get("universe_gene_ids"), list)
            or any(not isinstance(genes, list) for genes in raw_profile["gene_sets"].values())
        ):
            raise ValueError("pathway profile must declare arrays of genes and a gene-set mapping")
        try:
            profile = PathwayEnrichmentProfile(**raw_profile)
        except TypeError as exc:
            raise ValueError("pathway profile does not match the fixed recipe contract") from exc

    # put_file copies into the canonical content-addressed store; verify the copied
    # identity rather than trusting an earlier hash of a mutable source path.
    descriptor = os.open(root / binding.response_matrix.path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source, NamedTemporaryFile(dir=store.root) as snapshot:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("captured matrix must be a regular file")
        total = 0
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            total += len(chunk)
            if total > 16 * 1024 * 1024 * 1024:
                raise ValueError("captured matrix exceeds the sandbox input limit")
            digest.update(chunk)
            snapshot.write(chunk)
        if digest.hexdigest() != matrix_digest:
            raise ValueError("captured matrix digest mismatch")
        snapshot.flush()
        matrix = store.ref(
            store.put_file(
                Path(snapshot.name),
                type_=PREDICTED_CELLS_ARTIFACT_TYPE,
                created_by="bio-tool-bundle",
            )
        )
    if matrix.hash != matrix_digest:
        raise ValueError("captured matrix digest mismatch")
    manifest_ref = store.ref(
        store.put(
            manifest_bytes,
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="bio-tool-bundle",
        )
    )
    return manifest_ref, matrix, profile
