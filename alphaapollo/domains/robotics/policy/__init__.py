# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Provider-neutral VLA generation, adapters, clients, and standalone serving.

Public names resolve on demand so the serving entry points can run without
loading observation adapters or their numerical dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from alphacore.generation.vla.base import PublicVLAAdapter, VLAPolicy
    from alphacore.generation.vla.result import VLAResult

    from alphaapollo.domains.robotics.policy.adapters import (
        LIBERO_OPENPI_ADAPTER_IDENTITY,
        ROBOCASA_OPENPI_ADAPTER_IDENTITY,
        ROBODOJO_OWNED_IMPLEMENTATION,
        ROBODOJO_POLICY_CONFIG,
        ROBODOJO_SHARED_IMPLEMENTATION,
        VLABENCH_OPENPI_ADAPTER_IDENTITY,
        LiberoOpenPIAdapter,
        LiberoOpenPIAdapterError,
        LiberoOpenPIAdapterIdentity,
        LiberoOpenPICompatibilityError,
        LiberoOpenPIEvidenceError,
        LiberoOpenPIProtocolError,
        RoboCasaOpenPIAdapter,
        RoboCasaOpenPIAdapterError,
        RoboCasaOpenPIAdapterIdentity,
        RoboCasaOpenPICompatibilityError,
        RoboCasaOpenPIEvidenceError,
        RoboCasaOpenPIProtocolError,
        RoboDojoOpenPIAdapter,
        VLABenchOpenPIAdapter,
        connect_robodojo_policy,
    )
    from alphaapollo.domains.robotics.policy.openpi import OpenPIClientPolicy

__all__ = [
    "ROBODOJO_OWNED_IMPLEMENTATION",
    "ROBODOJO_POLICY_CONFIG",
    "ROBODOJO_SHARED_IMPLEMENTATION",
    "RoboDojoOpenPIAdapter",
    "connect_robodojo_policy",
    "VLABENCH_OPENPI_ADAPTER_IDENTITY",
    "VLABenchOpenPIAdapter",
    "LIBERO_OPENPI_ADAPTER_IDENTITY",
    "LiberoOpenPIAdapter",
    "LiberoOpenPIAdapterError",
    "LiberoOpenPIAdapterIdentity",
    "LiberoOpenPICompatibilityError",
    "LiberoOpenPIEvidenceError",
    "LiberoOpenPIProtocolError",
    "ROBOCASA_OPENPI_ADAPTER_IDENTITY",
    "RoboCasaOpenPIAdapter",
    "RoboCasaOpenPIAdapterError",
    "RoboCasaOpenPIAdapterIdentity",
    "RoboCasaOpenPICompatibilityError",
    "RoboCasaOpenPIEvidenceError",
    "RoboCasaOpenPIProtocolError",
    "OpenPIClientPolicy",
    "PublicVLAAdapter",
    "VLAPolicy",
    "VLAResult",
]

# The literal names the full facade; the installed subset is computed on first use.
_NAMES = tuple(__all__)
del __all__

# Keep the established facade while leaving serving independent of adapters.
_EXPORT_MODULES = {name: ".adapters" for name in _NAMES}
_EXPORT_MODULES.update(
    OpenPIClientPolicy=".openpi",
    PublicVLAAdapter="alphacore.generation.vla.base",
    VLAPolicy="alphacore.generation.vla.base",
    VLAResult="alphacore.generation.vla.result",
)


def _public_names() -> list[str]:
    """Exported names whose module is installed, computed on first use.

    A distribution may omit benchmark adapters; ``from ... import *`` and
    ``dir()`` then list only what can be imported.
    """

    names = globals().get("__all__")
    if names is None:
        adapters = set(import_module(".adapters", __name__).__all__)
        names = [
            name for name in _NAMES if _EXPORT_MODULES[name] != ".adapters" or name in adapters
        ]
        globals()["__all__"] = names
    return names


def __getattr__(name: str) -> Any:
    if name == "__all__":
        return _public_names()
    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_public_names()))
