"""Small dependency-light semantic memory for one process."""

from __future__ import annotations

import hashlib
import re

import numpy as np

from .interface import MemoryEntry, MemoryScope, canonical_entry_id

_TOKEN = re.compile(r"[A-Za-z0-9_.:+-]+")


class HashingSentenceEmbedder:
    """Deterministic local embeddings suitable for bounded reasoning records."""

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be at least 32")
        self.dimensions = dimensions

    def encode(self, text: str) -> np.ndarray:
        tokens = [token.casefold() for token in _TOKEN.findall(text)]
        features = (
            *tokens,
            *(f"{left}::{right}" for left, right in zip(tokens, tokens[1:], strict=False)),
        )
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest, "big") % self.dimensions
            vector[bucket] += 1.0 if digest[0] & 1 else -1.0
        norm = float(np.linalg.norm(vector))
        return vector if norm == 0.0 else vector / norm


class WorkingMemory:
    """In-process memory that enforces scope before similarity ranking."""

    def __init__(self, embedder: HashingSentenceEmbedder | None = None) -> None:
        self._embedder = embedder or HashingSentenceEmbedder()
        self._entries: dict[str, MemoryEntry] = {}
        self._vectors: dict[str, np.ndarray] = {}

    def write(self, entry: MemoryEntry) -> str:
        if not isinstance(entry, MemoryEntry):
            entry = MemoryEntry.model_validate(entry, strict=True)
        entry_id = canonical_entry_id(entry)
        self._entries.setdefault(entry_id, entry)
        self._vectors.setdefault(entry_id, self._embedder.encode(entry.content))
        return entry_id

    def query(self, query: str, *, reader: MemoryScope, top_k: int = 5) -> tuple[MemoryEntry, ...]:
        if not query.strip():
            raise ValueError("memory query must be non-empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_vector = self._embedder.encode(query)
        scored = [
            (float(query_vector @ self._vectors[entry_id]), entry_id, entry)
            for entry_id, entry in self._entries.items()
            if entry.visible_to(reader)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in scored[:top_k])

    def dedup(self, entry: MemoryEntry, *, threshold: float = 0.95) -> bool:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between zero and one")
        if canonical_entry_id(entry) in self._entries:
            return True
        vector = self._embedder.encode(entry.content)
        return any(
            stored.visible_to(entry.scope) and float(vector @ self._vectors[entry_id]) >= threshold
            for entry_id, stored in self._entries.items()
        )

    def snapshot(self, *, reader: MemoryScope) -> tuple[MemoryEntry, ...]:
        return tuple(entry for entry in self._entries.values() if entry.visible_to(reader))
