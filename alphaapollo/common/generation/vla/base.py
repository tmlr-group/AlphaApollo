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

"""The provider-neutral VLA inference protocol (#294).

One method, deliberately: map an already-encoded model input mapping to the
model's raw output mapping. Everything model- or benchmark-specific — input
construction, output validation, action-chunk slicing — belongs to the
adapter or the consumer, so this protocol stays usable by any VLA reachable
over a request/response boundary. Do not add Pi0.5, LIBERO, Agent, MCP,
Simulator, action-budget, or ``replan_steps`` concepts to it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

__all__ = ["VLAPolicy"]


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
