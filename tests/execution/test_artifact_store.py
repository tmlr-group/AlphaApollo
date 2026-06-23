"""Unit tests for the sha256 content-addressed ArtifactStore (02-03, EXEC-03).

The ArtifactStore is the witness-persistence backbone for VERIFY-06 (plan 02-04):
verifier evidence (Lean proof source + compile log, pytest report, RM score
record) is stored as a frozen :class:`~alphaapollo.schema.models.Artifact` with a
stable content hash and retrieved by
:class:`~alphaapollo.schema.refs.ArtifactRef`. These tests are GPU/Docker-free —
pure file-I/O against a per-test ``tmp_path`` root (the ``tmp_artifact_root``
fixture from ``tests/execution/conftest.py``).

Each assertion is enumerated so a reviewer can map a failure to the contract:

(a) put -> ref -> get round-trips byte-identically.
(b) ``Artifact.hash`` equals ``hashlib.sha256(content).hexdigest()`` (stable hash).
(c) putting identical bytes twice yields the same hash and is write-once
    (the on-disk file is not rewritten — same mtime / content-addressed).
(d) distinct bytes -> distinct hashes -> distinct files.
(e) the on-disk path is digest-derived (``root/digest[:2]/digest``) — never built
    from a caller-supplied filename (no path traversal, threat T-02-09).
(f) provenance + created_by are recorded on the returned Artifact.
(g) ``get`` on a ref whose content is missing raises a clear ``ValueError``.
(h) empty bytes round-trip (boundary).
(i) malformed hashes are rejected before path derivation.
(j) tampered on-disk content is rejected by sha256 re-check.
(k) refs resolve across store instances sharing the same root.
"""

from __future__ import annotations

import hashlib
import pathlib

import pytest

from alphaapollo.execution import ArtifactStore
from alphaapollo.schema.models import Artifact
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef


# (a) round-trip put -> ref -> get
def test_put_ref_get_round_trips(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    artifact = store.put(b"x", type_="witness", created_by="test")
    ref = store.ref(artifact)
    assert isinstance(ref, ArtifactRef)
    assert store.get(ref) == b"x"


# (b) stable sha256 hash
def test_hash_is_stable_sha256(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    artifact = store.put(b"x", type_="witness", created_by="test")
    assert isinstance(artifact, Artifact)
    assert artifact.hash == hashlib.sha256(b"x").hexdigest()
    assert artifact.id == artifact.hash


# (c) write-once / content-addressed idempotency
def test_put_is_write_once(tmp_artifact_root: pathlib.Path) -> None:
    """The second put of identical content must NOT rewrite the file (#29-A2).

    Regression for #29-A2: the previous version asserted ``st_mtime_ns`` was
    unchanged, but on coarse-granularity tmp filesystems the mtime does not move
    between two fast writes, so it stayed green even when the write-once guard
    was removed. This version tampers the on-disk bytes between the two puts:
    a real write-once leaves the tampered bytes in place; "always rewrite"
    restores the correct content and fails the assertion.
    """
    store = ArtifactStore(tmp_artifact_root)
    first = store.put(b"payload", type_="witness", created_by="a")
    on_disk = pathlib.Path(first.content_ref)
    assert on_disk.exists()

    # Tamper the stored file with different bytes.
    on_disk.write_bytes(b"TAMPERED")

    second = store.put(b"payload", type_="witness", created_by="b")
    # Same content -> same hash regardless of who/what metadata.
    assert second.hash == first.hash
    # Write-once: the second put must NOT have overwritten the tampered bytes.
    assert on_disk.read_bytes() == b"TAMPERED"


# (d) distinct bytes -> distinct hashes / files
def test_distinct_bytes_distinct_hashes(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    a = store.put(b"alpha", type_="witness", created_by="t")
    b = store.put(b"beta", type_="witness", created_by="t")
    assert a.hash != b.hash
    assert a.content_ref != b.content_ref


# (e) digest-derived path (no path traversal)
def test_path_is_digest_derived(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    artifact = store.put(b"some-bytes", type_="witness", created_by="t")
    digest = hashlib.sha256(b"some-bytes").hexdigest()
    expected = tmp_artifact_root / digest[:2] / digest
    assert pathlib.Path(artifact.content_ref) == expected
    # The stored path stays inside the root (no escape).
    assert tmp_artifact_root in pathlib.Path(artifact.content_ref).resolve().parents


# (f) provenance + created_by recorded
def test_provenance_recorded(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    prov = ProvenanceRef(id="prov-1")
    artifact = store.put(b"x", type_="proof", created_by="formal", provenance=prov)
    assert artifact.created_by == "formal"
    assert artifact.type == "proof"
    assert artifact.provenance == prov


# (g) missing content raises a clear error
def test_get_missing_raises_value_error(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    missing = ArtifactRef(id="missing", hash="0" * 64)
    with pytest.raises(ValueError):
        store.get(missing)


# (h) empty bytes boundary
def test_empty_bytes_round_trip(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    artifact = store.put(b"", type_="witness", created_by="t")
    assert artifact.hash == hashlib.sha256(b"").hexdigest()
    assert store.get(store.ref(artifact)) == b""


# (i) #29-C: get() on a hash-less ref fails loud (never a silent empty result)
def test_get_ref_without_hash_raises(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    with pytest.raises(ValueError):
        store.get(ArtifactRef(id="no-hash"))  # hash defaults to None


# (j) malformed hashes rejected before path derivation
@pytest.mark.parametrize(
    "bad_hash",
    ["../escape", "../../secret", "deadbeef", "not-a-sha256", "g" * 64],
)
def test_get_rejects_malformed_hash(
    tmp_artifact_root: pathlib.Path,
    bad_hash: str,
) -> None:
    store = ArtifactStore(tmp_artifact_root)
    ref = ArtifactRef(id="bad", hash=bad_hash)
    with pytest.raises(ValueError):
        store.get(ref)


# (k) tampered on-disk content rejected by sha256 re-check
def test_get_rejects_tampered_content(tmp_artifact_root: pathlib.Path) -> None:
    store = ArtifactStore(tmp_artifact_root)
    artifact = store.put(b"original", type_="witness", created_by="test")

    pathlib.Path(artifact.content_ref).write_bytes(b"tampered")

    with pytest.raises(ValueError):
        store.get(store.ref(artifact))


# (l) valid refs resolve across store instances sharing the same root
def test_ref_resolves_across_store_instances(tmp_artifact_root: pathlib.Path) -> None:
    first = ArtifactStore(tmp_artifact_root)
    artifact = first.put(b"payload", type_="witness", created_by="test")
    ref = first.ref(artifact)

    second = ArtifactStore(tmp_artifact_root)
    assert second.get(ref) == b"payload"


if __name__ == "__main__":  # pragma: no cover — direct-run convenience
    import sys

    sys.exit(pytest.main([__file__, "-x", "-q"]))
