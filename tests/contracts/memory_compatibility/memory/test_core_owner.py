"""Legacy imports resolve to one canonical entry and memory implementation."""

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
def test_legacy_memory_is_the_core_implementation(module, symbols):
    legacy = importlib.import_module("alphaapollo.evolving.memory." + module)
    canonical = importlib.import_module("alphacore.memory." + module)
    for symbol in symbols:
        assert getattr(legacy, symbol) is getattr(canonical, symbol)
