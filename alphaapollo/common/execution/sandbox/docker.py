"""Core Docker mechanisms with legacy Apollo manager import compatibility."""

from importlib import import_module
from typing import Any

from alphacore.execution.sandbox import docker as _owner
from alphacore.execution.sandbox.docker import (
    CLISandboxEnv as CLISandboxEnv,
)
from alphacore.execution.sandbox.docker import (
    DockerBackend as DockerBackend,
)
from alphacore.execution.sandbox.docker import (
    EnvResult as EnvResult,
)
from alphacore.execution.sandbox.docker import (
    FsDiff as FsDiff,
)
from alphacore.execution.sandbox.docker import (
    StateSnapshot as StateSnapshot,
)

_COMPATIBILITY_EXPORTS = {
    "DEFAULT_ADDRESS_SPACE_BYTES": "alphaapollo.common.execution.sandbox.local",
    "DEFAULT_CPU_SECONDS": "alphaapollo.common.execution.sandbox.local",
    "DEFAULT_MAX_OPEN_FILES": "alphaapollo.common.execution.sandbox.local",
    "DEFAULT_MAX_PROCESSES": "alphaapollo.common.execution.sandbox.local",
    "DEFAULT_TIMEOUT_SECONDS": "alphaapollo.common.execution.sandbox.local",
    "LocalSubprocessBackend": "alphaapollo.common.execution.sandbox.local",
    "_DOCKER_KINDS": "alphaapollo.common.execution.sandbox.manager",
    "_LOCAL_KINDS": "alphaapollo.common.execution.sandbox.manager",
    "_PODMAN_KINDS": "alphaapollo.common.execution.sandbox.manager",
    "SandboxManager": "alphaapollo.common.execution.sandbox.manager",
}


def __getattr__(name: str) -> Any:
    module_name = _COMPATIBILITY_EXPORTS.get(name)
    if module_name is None:
        return getattr(_owner, name)
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
