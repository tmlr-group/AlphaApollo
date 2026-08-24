"""Scoped reasoning memory with optional persistent backends."""

from .backends import DEFAULT_MEMORY_BACKENDS, MemoryBackendRegistry
from .interface import (
    MemoryEntry,
    MemoryKind,
    MemoryLifetime,
    MemoryMode,
    MemoryProvenance,
    MemoryScope,
    SharedMemory,
    canonical_entry_id,
)
from .persistent import Mem0MemoryAdapter, Mem0MemoryError
from .tiered import TieredMemory
from .working_memory import HashingSentenceEmbedder, WorkingMemory

__all__ = [
    "HashingSentenceEmbedder",
    "DEFAULT_MEMORY_BACKENDS",
    "Mem0MemoryAdapter",
    "Mem0MemoryError",
    "MemoryEntry",
    "MemoryKind",
    "MemoryLifetime",
    "MemoryMode",
    "MemoryBackendRegistry",
    "MemoryProvenance",
    "MemoryScope",
    "SharedMemory",
    "TieredMemory",
    "WorkingMemory",
    "canonical_entry_id",
]
