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

"""Provider-neutral VLA generation, adapters, and optional clients."""

from alphaapollo.common.generation.vla.adapters import (
    LIBERO_OPENPI_ADAPTER_IDENTITY,
    ROBOCASA_OPENPI_ADAPTER_IDENTITY,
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
)
from alphaapollo.common.generation.vla.base import VLAPolicy
from alphaapollo.common.generation.vla.openpi import OpenPIClientPolicy
from alphaapollo.common.generation.vla.result import VLAResult

__all__ = [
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
    "VLAPolicy",
    "VLAResult",
]
