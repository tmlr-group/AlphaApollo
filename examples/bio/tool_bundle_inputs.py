"""Import captured foundation inputs without rewriting their content identities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    PathwayEnrichmentProfile,
)

from .tool_bundle_config import CapturedArtifactConfig, FoundationBundleConfig


def read_bound_bytes(binding: CapturedArtifactConfig, root: Path, *, max_bytes: int) -> bytes:
    with (root / binding.path).open("rb") as source:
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
        profile = PathwayEnrichmentProfile(**json.loads(payload))

    # put_file copies into the canonical content-addressed store; verify the copied
    # identity rather than trusting an earlier hash of a mutable source path.
    matrix_path = root / binding.response_matrix.path
    if matrix_path.stat().st_size > 16 * 1024 * 1024 * 1024:
        raise ValueError("captured matrix exceeds the sandbox input limit")
    matrix = store.ref(
        store.put_file(
            matrix_path, type_=PREDICTED_CELLS_ARTIFACT_TYPE, created_by="bio-tool-bundle"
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
