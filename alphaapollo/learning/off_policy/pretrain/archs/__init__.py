"""Legacy package facade for the canonical Hebe provider."""

from importlib import import_module

_owner = import_module("alphahebe.integrations.megatron.archs")


def __getattr__(name):
    if name == "causal_mlp":
        return import_module(f"{__name__}.causal_mlp")
    if name == "ARCH_REGISTRY" and hasattr(_owner, "ARCHS"):
        return _owner.ARCHS
    return getattr(_owner, name)


__all__ = list(getattr(_owner, "__all__", []))
if "ARCH_REGISTRY" not in __all__:
    __all__.append("ARCH_REGISTRY")
