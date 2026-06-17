"""sha256 content-addressed ArtifactStore (EXEC-03, the VERIFY-06 witness backbone).

``ArtifactStore`` persists arbitrary witness/evidence bytes under a local
content-addressed root and returns frozen
:class:`~alphaapollo.schema.models.Artifact` records (stable content hash +
provenance), retrievable by :class:`~alphaapollo.schema.refs.ArtifactRef`. It is
the reproducible, hash-addressable evidence layer that flows into the eventual
``SolutionPackage`` and is independently re-checkable (D-09): the same bytes
always hash to the same digest, so a stored proof / test report / RM score record
can be re-fetched and re-verified from its ref alone.

Design (02-RESEARCH §Code Examples + threat register T-02-09/T-02-10):

* **Content-addressed.** ``put`` computes ``hashlib.sha256(content).hexdigest()``
  (stdlib, never a hand-rolled hash — V6) and uses it as both the ``Artifact.id``
  and ``Artifact.hash``. Identical bytes -> identical digest (XCUT-04 stability).
* **Digest-derived paths only (no path traversal).** The on-disk path is
  ``root / digest[:2] / digest`` — derived purely from the content digest, never
  from a caller-supplied filename. There is no API surface that joins an external
  name into the path, so traversal (``../``) is impossible by construction
  (threat T-02-09, V12).
* **Write-once.** If the digest's file already exists the bytes are NOT rewritten
  (the content is, by definition, already correct). This makes ``put`` idempotent
  and keeps stored evidence immutable.

This module imports only stdlib + the frozen schema bus; it has ZERO verl
coupling (XCUT-02) and does NOT extend the ``Artifact`` / ``ArtifactRef``
contracts (``extra="forbid"`` — frozen §3 bus).
"""

from __future__ import annotations

import hashlib
import logging
import pathlib

from alphaapollo.schema.models import Artifact
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef

logger = logging.getLogger(__name__)

_SHA256_HEX_LENGTH = 64
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _validate_sha256_digest(digest: str) -> str:
    """Return a normalized sha256 hex digest, or raise on malformed refs."""
    if not isinstance(digest, str):
        raise ValueError("ArtifactRef hash must be a sha256 hex string")
    if len(digest) != _SHA256_HEX_LENGTH or any(ch not in _HEX_CHARS for ch in digest):
        raise ValueError(
            "ArtifactRef hash must be a 64-character sha256 hex digest"
        )
    return digest.lower()


class ArtifactStore:
    """Local sha256 content-addressed store: ``put`` / ``get`` / ``ref``.

    The store owns a single ``root`` directory; every artifact lives at
    ``root / digest[:2] / digest`` (digest = sha256 of the content bytes). The
    two-char shard prefix keeps any one directory from holding the whole store.
    """

    def __init__(self, root: pathlib.Path) -> None:
        """Create (or attach to) a content-addressed store rooted at ``root``.

        The root is created eagerly (``parents=True, exist_ok=True``) so a fresh
        store is immediately writable; re-attaching to an existing root is a
        no-op (the content already on disk stays valid — content-addressed).
        """
        self._root = pathlib.Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, digest: str) -> pathlib.Path:
        """Digest-derived on-disk path (``root/digest[:2]/digest``) — no traversal.

        The path is a pure function of the content digest; no caller-supplied
        string ever reaches it, so this cannot escape ``root`` (T-02-09 / V12).
        """
        return self._root / digest[:2] / digest

    def put(
        self,
        content: bytes,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
    ) -> Artifact:
        """Store ``content`` write-once and return its frozen ``Artifact`` record.

        The sha256 digest of ``content`` is the artifact's stable ``id`` and
        ``hash``. The bytes are written to the digest-derived path only if that
        path does not already exist (write-once: identical bytes -> same digest ->
        no rewrite, idempotent). ``type_`` / ``created_by`` / ``provenance`` are
        recorded on the returned record for evidence provenance (D-09).
        """
        digest = hashlib.sha256(content).hexdigest()
        path = self._path_for(digest)
        if not path.exists():  # content-addressed: write-once, never rewrite
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            logger.debug("ArtifactStore: stored %d bytes at %s", len(content), digest)
        else:
            logger.debug("ArtifactStore: digest %s already present (write-once)", digest)
        return Artifact(
            id=digest,
            type=type_,
            content_ref=str(path),
            hash=digest,
            provenance=provenance,
            created_by=created_by,
        )

    def get(self, ref: ArtifactRef) -> bytes:
        """Return the exact original bytes referenced by ``ref`` (by content hash).

        Reads ``root / ref.hash[:2] / ref.hash`` after validating that ``ref.hash``
        is a sha256 hex digest. The loaded bytes are re-hashed before return, so a
        malformed ref, missing file, or tampered on-disk artifact fails loud.
        """
        if not ref.hash:
            raise ValueError("ArtifactRef has no content hash; cannot resolve content")
        digest = _validate_sha256_digest(ref.hash)
        path = self._path_for(digest)
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"No stored content for artifact hash {digest!r}") from exc

        actual = hashlib.sha256(content).hexdigest()
        if actual != digest:
            raise ValueError(
                f"Stored content for artifact hash {digest!r} failed sha256 "
                f"verification; actual hash is {actual!r}"
            )
        return content

    def ref(self, artifact: Artifact) -> ArtifactRef:
        """Build an :class:`ArtifactRef` resolving back to ``artifact`` by hash.

        The ref carries the same content digest, so ``store.get(store.ref(a))``
        round-trips to the original bytes regardless of store instance.
        """
        return ArtifactRef(
            id=artifact.id,
            location=artifact.content_ref,
            hash=artifact.hash,
        )
