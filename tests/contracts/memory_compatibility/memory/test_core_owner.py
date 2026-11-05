"""Core owns memory capabilities used by Apollo."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module,symbols",
    [
        ("interface", ["MemoryEntry", "MemoryScope", "MemoryKind", "canonical_entry_id"]),
        ("working_memory", ["WorkingMemory", "HashingSentenceEmbedder"]),
        ("persistent", ["Mem0MemoryAdapter", "Mem0MemoryError"]),
        ("backends", ["MemoryBackendRegistry", "DEFAULT_MEMORY_BACKENDS"]),
        ("tiered", ["TieredMemory", "Tier", "MemoryPolicyError"]),
        ("grep_stm", ["FileSource", "TranscriptSource", "grep"]),
    ],
)
def test_memory_symbols_belong_to_core(module, symbols):
    canonical = importlib.import_module("alphacore.memory." + module)
    for symbol in symbols:
        assert getattr(canonical, symbol).__module__.startswith("alphacore.memory")
