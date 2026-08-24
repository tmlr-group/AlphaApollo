"""Compose fast working memory with optional durable persistence."""

from __future__ import annotations

from .interface import MemoryEntry, MemoryScope, SharedMemory, canonical_entry_id
from .working_memory import WorkingMemory


class TieredMemory:
    def __init__(
        self,
        *,
        working: WorkingMemory | None = None,
        persistent: SharedMemory | None = None,
    ) -> None:
        self._working = working or WorkingMemory()
        self._persistent = persistent

    def write(self, entry: MemoryEntry) -> str:
        entry_id = self._working.write(entry)
        if self._persistent is not None:
            persisted_id = self._persistent.write(entry)
            if persisted_id != entry_id:
                raise RuntimeError("persistent memory returned a non-canonical entry id")
        return entry_id

    def warm(self, entry: MemoryEntry) -> str:
        """Hydrate the process cache without repeating a durable write."""

        return self._working.write(entry)

    def query(self, query: str, *, reader: MemoryScope, top_k: int = 5) -> tuple[MemoryEntry, ...]:
        candidates = list(self._working.query(query, reader=reader, top_k=top_k))
        if self._persistent is not None:
            candidates.extend(self._persistent.query(query, reader=reader, top_k=top_k))
        unique: dict[str, MemoryEntry] = {}
        for entry in candidates:
            unique.setdefault(canonical_entry_id(entry), entry)
        return tuple(unique.values())[:top_k]

    def dedup(self, entry: MemoryEntry, *, threshold: float = 0.95) -> bool:
        return self._working.dedup(entry, threshold=threshold) or (
            self._persistent is not None and self._persistent.dedup(entry, threshold=threshold)
        )
