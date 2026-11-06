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

"""Benchmark adapters for provider-neutral VLA policies."""

from importlib import import_module

from alphaapollo.domains.robotics.policy.adapters.libero_openpi import (
    LIBERO_OPENPI_ADAPTER_IDENTITY,
    LiberoOpenPIAdapter,
    LiberoOpenPIAdapterError,
    LiberoOpenPIAdapterIdentity,
    LiberoOpenPICompatibilityError,
    LiberoOpenPIEvidenceError,
    LiberoOpenPIProtocolError,
)
from alphaapollo.domains.robotics.policy.adapters.robocasa_openpi import (
    ROBOCASA_OPENPI_ADAPTER_IDENTITY,
    RoboCasaOpenPIAdapter,
    RoboCasaOpenPIAdapterError,
    RoboCasaOpenPIAdapterIdentity,
    RoboCasaOpenPICompatibilityError,
    RoboCasaOpenPIEvidenceError,
    RoboCasaOpenPIProtocolError,
)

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
]


def __getattr__(name: str):
    # This benchmark adapter uses Diana's evaluation protocol. Importing another
    # policy must not acquire that optional provider as a package side effect.
    if name in {"VLABENCH_OPENPI_ADAPTER_IDENTITY", "VLABenchOpenPIAdapter"}:
        value = getattr(import_module(f"{__name__}.vlabench_openpi"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
