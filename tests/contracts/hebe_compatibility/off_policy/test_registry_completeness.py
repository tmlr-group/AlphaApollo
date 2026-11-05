"""Registry completeness for the pretrain package's component families.

Pins the PACKAGED surface in both directions: a component that silently stops
registering (broken import, renamed decorator) fails here, and adding/removing an
entry becomes a deliberate edit to the expected set. All registry modules import
with torch only (megatron/transformers are function-level inside the members), so
this runs anywhere the converter tests do.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from alphahebe.backends.megatron.archs import ARCHS
from alphahebe.backends.megatron.converters import CONVERTERS
from alphahebe.backends.megatron.datasets import DATASETS
from alphahebe.backends.megatron.forward import FORWARD
from alphahebe.backends.megatron.tokenizers import TOKENIZERS


def test_arch_registry_is_the_packaged_set():
    assert sorted(ARCHS.names()) == ["bert", "causal_mlp", "example_custom", "gpt", "myarch"]


def test_forward_registry_is_the_packaged_set():
    assert sorted(FORWARD.names()) == ["causal_lm", "masked_diffusion"]


def test_dataset_registry_is_the_packaged_set():
    assert sorted(DATASETS.names()) == ["gpt_mmap", "mock"]


def test_tokenizer_registry_is_the_packaged_set():
    assert sorted(TOKENIZERS.names()) == [
        "HuggingFaceTokenizer",
        "NullTokenizer",
        "huggingface",
        "null",
    ]


def test_converter_registry_is_the_packaged_set():
    assert sorted(CONVERTERS.names()) == [
        "bridge",
        "causal_mlp",
        "decoder",
        "llama",
        "mapping",
        "qwen2",
    ]
