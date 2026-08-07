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

"""Fleet config + model registry (Level 1 of the two-level router).

Parses the fleet JSON into strict objects and picks a model deterministically
from a capability list. Pure: no client, no I/O beyond reading the file once,
no clock. ``routing.FleetBackend`` turns a pick into an actual call.

Two levels are described by the same JSON and must not be confused:

  * ``endpoint`` — the **L2** address for a model: a router or Ray Serve that
    already spreads load across that model's replicas. Routing calls this.
  * ``replicas`` — the raw per-server URLs behind that L2. Only in-process
    balancing touches these, and only when it is explicitly turned on.

Golden rule: nothing here runs unless a fleet registry is configured; without
one, callers keep using their single-endpoint backend unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

_STRICT = ConfigDict(extra="forbid", validate_assignment=True)


class ModelEndpoint(BaseModel):
    """One model: where to reach it, what it is good at, and its raw replicas."""

    model_config = _STRICT

    name: str
    endpoint: str
    capabilities: list[str] = Field(default_factory=list)
    weight: int = 1
    replicas: list[str] = Field(default_factory=list)


class ModelRegistry(BaseModel):
    """The whole fleet, plus the policy knobs the routing backend reads."""

    model_config = _STRICT

    models: list[ModelEndpoint]
    default_model: str
    session_affinity: bool = True
    failover: bool = True

    def by_name(self, name: str) -> ModelEndpoint:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(name)

    def select(self, capabilities: list[str]) -> ModelEndpoint:
        """Deterministic: models whose capabilities intersect ``capabilities``,
        pick the highest weight; ties broken by name ascending. If nothing
        matches (or capabilities is empty), return the default model.

        Note the matching is an **intersection**, not a subset: a model that
        covers one requested capability is as eligible as one covering three.
        The capability tag vocabulary is owned by the fleet config author.
        """
        caps = set(capabilities or [])
        candidates = [m for m in self.models if caps & set(m.capabilities)]
        if not candidates:
            return self.by_name(self.default_model)
        return sorted(candidates, key=lambda m: (-m.weight, m.name))[0]


def load_registry(path: str | Path) -> ModelRegistry:
    """Load and validate a fleet JSON. Raises ValueError on an unknown default."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    reg = ModelRegistry(**data)
    names = [m.name for m in reg.models]
    if reg.default_model not in names:
        raise ValueError(f"default_model {reg.default_model!r} not in {names}")
    return reg
