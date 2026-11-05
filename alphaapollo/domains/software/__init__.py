"""Lazy public software capabilities; importing a domain starts no workflow."""

from importlib import import_module

_EXPORTS = {
    "SoftwareRunResult": "alphaapollo.domains.software.workspace",
    "WorkspaceResult": "alphaapollo.domains.software.workspace",
    "repair_workspace": "alphaapollo.domains.software.workspace",
    "workspace_identity": "alphaapollo.domains.software.workspace",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
