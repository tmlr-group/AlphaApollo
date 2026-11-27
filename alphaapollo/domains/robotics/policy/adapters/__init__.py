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

"""Lazy benchmark adapters facade for provider-neutral VLA policies.

Benchmark-specific adapters resolve on demand so importing one adapter (for
example ``robodojo_openpi``) never eagerly loads unrelated benchmark adapters
or optional evaluation providers.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "VLABENCH_OPENPI_ADAPTER_IDENTITY": "vlabench_openpi",
    "VLABenchOpenPIAdapter": "vlabench_openpi",
    "LIBERO_OPENPI_ADAPTER_IDENTITY": "libero_openpi",
    "LiberoOpenPIAdapter": "libero_openpi",
    "LiberoOpenPIAdapterError": "libero_openpi",
    "LiberoOpenPIAdapterIdentity": "libero_openpi",
    "LiberoOpenPICompatibilityError": "libero_openpi",
    "LiberoOpenPIEvidenceError": "libero_openpi",
    "LiberoOpenPIProtocolError": "libero_openpi",
    "ROBOCASA_OPENPI_ADAPTER_IDENTITY": "robocasa_openpi",
    "RoboCasaOpenPIAdapter": "robocasa_openpi",
    "RoboCasaOpenPIAdapterError": "robocasa_openpi",
    "RoboCasaOpenPIAdapterIdentity": "robocasa_openpi",
    "RoboCasaOpenPICompatibilityError": "robocasa_openpi",
    "RoboCasaOpenPIEvidenceError": "robocasa_openpi",
    "RoboCasaOpenPIProtocolError": "robocasa_openpi",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    submodule = _EXPORTS.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{submodule}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
