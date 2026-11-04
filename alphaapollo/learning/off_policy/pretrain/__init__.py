"""Legacy package facade for the canonical Hebe provider."""

from importlib import import_module

_owner = import_module("alphahebe.integrations.megatron")


def __getattr__(name):
    if name in {"archs", "main_pretrain"}:
        return import_module(f"{__name__}.{name}")
    if name == "ARCH_REGISTRY" and hasattr(_owner, "ARCHS"):
        return _owner.ARCHS
    return getattr(_owner, name)


__all__ = getattr(_owner, "__all__", [])
