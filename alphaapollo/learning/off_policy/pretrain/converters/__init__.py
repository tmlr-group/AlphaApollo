"""mcore -> HuggingFace checkpoint converters (registry + selection)."""
from __future__ import annotations

from alphaapollo.learning.off_policy.pretrain.base import BaseCheckpointConverter, Registry

CONVERTERS = Registry("converter")


def get_converter(name: str) -> BaseCheckpointConverter:
    """Resolve a converter by name (or ``custom:<mod>:<Cls>``), e.g. ``get_converter('qwen2')``."""
    return CONVERTERS.get_or_custom(name)


# Side-effect registration — MUST follow the CONVERTERS definition above.
from alphaapollo.learning.off_policy.pretrain.converters import decoder, mapping, qwen2  # noqa: E402,F401

__all__ = ["CONVERTERS", "get_converter"]
