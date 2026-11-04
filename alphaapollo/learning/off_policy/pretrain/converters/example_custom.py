"""Exact compatibility alias for the canonical Hebe provider."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module(
    "alphahebe.integrations.megatron.converters.example_custom"
)
