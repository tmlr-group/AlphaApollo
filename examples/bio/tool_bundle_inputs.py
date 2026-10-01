"""Import captured foundation inputs without rewriting their content identities."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    PathwayEnrichmentProfile,
)

from .tool_bundle_config import (
    CapturedArtifactConfig,
    FoundationBundleConfig,
    ResolvedToolBundle,
    load_tool_bundle,
)


def _bound_chunks(
    binding: CapturedArtifactConfig, root: Path, *, max_bytes: int
) -> Iterator[bytes]:
    """Read one regular file, enforcing its bound before callers publish the bytes."""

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
            yield chunk
    if "sha256:" + digest.hexdigest() != binding.digest:
        raise ValueError("captured artifact digest mismatch")


def verify_bound_file(binding: CapturedArtifactConfig, root: Path, *, max_bytes: int) -> None:
    for _ in _bound_chunks(binding, root, max_bytes=max_bytes):
        pass


def read_bound_bytes(binding: CapturedArtifactConfig, root: Path, *, max_bytes: int) -> bytes:
    return b"".join(_bound_chunks(binding, root, max_bytes=max_bytes))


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
    with NamedTemporaryFile(dir=store.root) as snapshot:
        for chunk in _bound_chunks(
            binding.response_matrix, root, max_bytes=16 * 1024 * 1024 * 1024
        ):
            snapshot.write(chunk)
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


def check_config(path: Path) -> ResolvedToolBundle:
    bundle = load_tool_bundle(path)
    bindings = []
    if bundle.config.foundation is not None:
        bindings.append((bundle.config.foundation.response_manifest, 16 * 1024 * 1024))
        bindings.append((bundle.config.foundation.response_matrix, 16 * 1024 * 1024 * 1024))
        if bundle.config.foundation.pathway_profile is not None:
            bindings.append((bundle.config.foundation.pathway_profile, 16 * 1024 * 1024))
    if bundle.config.retrieval is not None:
        bindings.append((bundle.config.retrieval.snapshot, 256 * 1024 * 1024))
    for binding, max_bytes in bindings:
        verify_bound_file(binding, path.parent, max_bytes=max_bytes)
    return bundle
