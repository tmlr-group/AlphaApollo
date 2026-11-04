"""Compatibility imports from the canonical Core working_memory memory mechanism."""

from alphacore.memory.working_memory import (
    FloatVector,
    HashingSentenceEmbedder,
    SentenceEmbedder,
    SentenceTransformerEmbedder,
    WorkingMemory,
    WorkingMemoryError,
)

__all__ = [
    "FloatVector",
    "HashingSentenceEmbedder",
    "SentenceEmbedder",
    "SentenceTransformerEmbedder",
    "WorkingMemory",
    "WorkingMemoryError",
]
