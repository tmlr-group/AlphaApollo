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

"""Provider-neutral VLA policy and public observation adapter contracts.

``VLAPolicy`` maps encoded inputs to raw model outputs. ``PublicVLAAdapter``
maps a public observation and prompt to validated actions. Tool providers
remain separate consumers of the adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from alphaapollo.common.execution.robotics.schemas import PublicRobotObservation
    from alphaapollo.common.generation.vla.result import VLAResult

__all__ = ["PublicVLAAdapter", "VLAPolicy"]


@runtime_checkable
class PublicVLAAdapter(Protocol):
    """Convert one public observation and instruction to a validated action chunk."""

    def infer(
        self,
        *,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> VLAResult: ...


@runtime_checkable
class VLAPolicy(Protocol):
    """Run one inference over an already-encoded model input.

    Implementations are long-lived: the concrete class owns model/transport
    lifecycle (start once, reuse, bounded deadlines, explicit cleanup), which
    this protocol intentionally does not model.
    """

    def infer(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the model's raw output mapping for ``inputs``.

        Failures raise; they are never silently retried by the policy itself.
        """
        ...
