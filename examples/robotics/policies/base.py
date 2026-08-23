"""The example-local VLA inference protocol (#294).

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
