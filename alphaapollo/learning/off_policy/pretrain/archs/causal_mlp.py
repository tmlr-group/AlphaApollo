"""Legacy architecture names resolved from Hebe's builder and model modules."""

from importlib import import_module

from alphahebe.integrations.megatron.archs.causal_mlp import CausalMLPArch as CausalMLPArch

_MODEL_TYPES = {"CausalDepthwiseConv", "GLUMLP", "CausalMLPLayer", "CausalMLPModel"}
__all__ = ["CausalMLPArch", *sorted(_MODEL_TYPES)]


def __getattr__(name):
    if name in _MODEL_TYPES:
        return getattr(
            import_module("alphahebe.integrations.megatron.archs.causal_mlp_model"), name
        )
    return getattr(import_module("alphahebe.integrations.megatron.archs.causal_mlp"), name)
