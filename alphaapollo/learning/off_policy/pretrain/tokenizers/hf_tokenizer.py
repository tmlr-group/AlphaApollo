"""Exact compatibility alias for the canonical Hebe provider."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module(
    "alphahebe.integrations.megatron.tokenizers.hf_tokenizer"
)
