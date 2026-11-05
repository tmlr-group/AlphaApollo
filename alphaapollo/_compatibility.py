"""Temporary package facades that preserve legacy child resolution and mutation."""

import sys
from importlib import import_module
from types import ModuleType


class _PackageFacade(ModuleType):
    def __getattribute__(self, name):
        if name.startswith("__"):
            return super().__getattribute__(name)
        owner = super().__getattribute__("__canonical_owner__")
        value = getattr(owner, name)
        # Module patchers retain the prior __dict__ entry for restoration.
        # Refresh it on every read; the canonical owner remains authoritative.
        super().__setattr__(name, value)
        return value

    def __setattr__(self, name, value):
        if name.startswith("__"):
            super().__setattr__(name, value)
        else:
            setattr(self.__canonical_owner__, name, value)
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name.startswith("__"):
            super().__delattr__(name)
        else:
            delattr(self.__canonical_owner__, name)
            if name in super().__getattribute__("__dict__"):
                super().__delattr__(name)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(dir(self.__canonical_owner__)))


class _FacadeLoader:
    """Keep old child imports while resolving resources from the canonical owner."""

    def __init__(self, loader, owner):
        self.loader = loader
        self.owner = owner

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def get_resource_reader(self, fullname):
        spec = self.owner.__spec__
        reader = getattr(spec.loader, "get_resource_reader", None) if spec else None
        return reader(self.owner.__name__) if reader is not None else None


def forward_package(legacy_name: str, canonical_name: str) -> None:
    """Keep legacy __path__ while public reads/writes reach the canonical owner.

    Aliasing a whole package would let Python load canonical child source under
    the legacy name a second time. Explicit child aliases avoid duplicate class
    definitions; forwarding package writes also preserves caller patch behavior.
    """
    legacy = sys.modules[legacy_name]
    owner = import_module(canonical_name)
    legacy.__canonical_owner__ = owner
    legacy.__all__ = getattr(
        owner, "__all__", [name for name in vars(owner) if not name.startswith("_")]
    )
    if legacy.__spec__ is not None:
        legacy.__spec__.loader = _FacadeLoader(legacy.__spec__.loader, owner)
    legacy.__class__ = _PackageFacade
