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

"""Lifecycle and observation records for the shared agent environment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class EnvironmentState(str, Enum):
    """Valid lifecycle states for one environment episode."""

    CREATED = "created"
    ACTIVE = "active"
    TERMINATED = "terminated"
    FAILED = "failed"
    CLOSED = "closed"


class EnvironmentLifecycleError(RuntimeError):
    """Raised when a caller violates the environment lifecycle."""


@dataclass(frozen=True, slots=True)
class EnvironmentObservation:
    """Stable, JSON-compatible observation returned to an agent runtime."""

    kind: str
    content: str
    call_id: str | None = None
    tool_id: str | None = None
    attempted: bool = False
    exit_code: int | None = None
    error_stage: str | None = None
    error_code: str | None = None
    contamination_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["contamination_flags"] = list(self.contamination_flags)
        return value


__all__ = [
    "EnvironmentLifecycleError",
    "EnvironmentObservation",
    "EnvironmentState",
]
