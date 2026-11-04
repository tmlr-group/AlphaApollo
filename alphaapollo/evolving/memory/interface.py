"""Compatibility imports from the canonical Core interface memory mechanism."""

from alphacore.memory.interface import (
    MemoryEntry,
    MemoryKind,
    MemoryLifetime,
    MemoryMode,
    MemoryProvenance,
    MemoryScope,
    SharedMemory,
    canonical_entry_id,
)

__all__ = [
    "MemoryEntry",
    "MemoryKind",
    "MemoryLifetime",
    "MemoryMode",
    "MemoryProvenance",
    "MemoryScope",
    "SharedMemory",
    "canonical_entry_id",
]
