"""Lazy public math capabilities; importing a domain starts no workflow."""

from importlib import import_module

_EXPORTS = {"solve_math": "alphaapollo.domains.math.workflow"}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
