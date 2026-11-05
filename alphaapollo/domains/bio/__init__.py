"""Lazy public bio capabilities; importing a domain starts no workflow."""

from importlib import import_module

_EXPORTS = {
    "ChemistryCatalog": "alphaapollo.domains.bio.chemistry",
    "CompoundRecord": "alphaapollo.domains.bio.chemistry",
    "chemistry_identity": "alphaapollo.domains.bio.workflow",
    "run_chemistry": "alphaapollo.domains.bio.workflow",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
