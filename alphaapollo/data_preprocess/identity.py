"""Canonical encoding, digests, and task identity.

``task_uid`` is deliberately *not* content-derived. It appears in the public file, and
a hash covering the raw record would be a public commitment to the private answer:
AIME answers range over 1000 values and every other raw field is known, so the hash
could simply be brute-forced back to the answer. Content change is tracked separately
by ``Lineage.raw_digest``, which lives on the private side.

The second reason is stability. A content-derived id changes when upstream fixes a
typo, which would break run ledgers, resume caches, and cross-version comparison.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

__all__ = [
    "PREPROCESS_VERSION",
    "builder_version",
    "canonical_json",
    "raw_digest",
    "sha256_hex",
    "task_uid",
]

# Bumped by hand when adapter or store logic changes in a way that alters output.
# A content digest of the spec alone cannot see a code change, so this is the manual
# half of ``builder_version``.
PREPROCESS_VERSION = "1"

_UID_HEX = 32  # 128 bits


def canonical_json(value: Any) -> str:
    """Encode with sorted keys and no incidental whitespace.

    Every digest and every persisted line goes through this, so two builds of the
    same input are byte-comparable rather than merely equivalent.
    """

    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def task_uid(source_id: str, source_record_id: str) -> str:
    """Stable primary key derived only from the source namespace and record id."""

    return sha256_hex(f"{source_id}\x00{source_record_id}")[:_UID_HEX]


def raw_digest(record: Mapping[str, Any]) -> str:
    """Digest of the raw source record, answer included. Private."""

    return sha256_hex(canonical_json(dict(record)))


def builder_version(spec_payload: Mapping[str, Any]) -> str:
    payload = {"preprocess_version": PREPROCESS_VERSION, "spec": dict(spec_payload)}
    return sha256_hex(canonical_json(payload))[:16]
