"""Interchangeable local, Docker, and Podman execution backends."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "DockerBackend": "alphaapollo.common.execution.backends.docker",
    "LocalSubprocessBackend": "alphaapollo.common.execution.backends.local",
    "PodmanBackend": "alphaapollo.common.execution.backends.podman",
    "SandboxError": "alphaapollo.common.execution.backends.base",
    "SandboxManager": "alphaapollo.common.execution.backends.manager",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
