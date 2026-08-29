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

"""Provider-neutral result returned by VLA observation adapters."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from alphaapollo.common.artifacts.schemas import require_json_value
from alphaapollo.common.execution.robotics.schemas import RobotAction

__all__ = ["VLAResult"]


@dataclass(frozen=True, slots=True)
class VLAResult:
    """Validated action chunk and public provider identity for one inference."""

    actions: tuple[RobotAction, ...]
    provider: str
    model: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        actions = tuple(self.actions)
        if not actions:
            raise ValueError("actions must not be empty")
        if any(not isinstance(action, RobotAction) for action in actions):
            raise TypeError("actions must contain only RobotAction values")
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be non-empty")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("model must be non-empty when provided")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("$.metadata must be a mapping")
        metadata = deepcopy(dict(self.metadata))
        require_json_value(metadata, path="$.metadata")
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "metadata", metadata)
