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
        VLABenchOpenPIAdapter,
    )
    from alphaapollo.domains.robotics.policy.openpi import OpenPIClientPolicy

__all__ = [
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

# Keep the established facade while leaving serving independent of adapters.
_EXPORT_MODULES = {name: ".adapters" for name in __all__}
_EXPORT_MODULES.update(
    OpenPIClientPolicy=".openpi",
    PublicVLAAdapter="alphacore.generation.vla.base",
    VLAPolicy="alphacore.generation.vla.base",
    VLAResult="alphacore.generation.vla.result",
)


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
