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

"""Episode-local state owned by an :class:`AgentEnvironment`."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.environment.state import (
    EnvironmentLifecycleError,
    EnvironmentState,
)
from alphaapollo.common.execution import ExecutionContext


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class EnvironmentSession:
    """Mutable lifecycle record for one Solver or Verifier environment."""

    session_id: str
    actor: str
    branch_id: str = "main"
    round_index: int = 0
    workspace_snapshot_ref: str | None = None
    execution_mode: str = "default"
    state: EnvironmentState = EnvironmentState.CREATED
    step_index: int = 0
    started_at: datetime | None = None
    ended_at: datetime | None = None
    termination_reason: str | None = None
    cleanup_errors: list[str] = field(default_factory=list)
    event_errors: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if (
            isinstance(self.round_index, bool)
            or not isinstance(self.round_index, int)
            or self.round_index < 0
        ):
            raise ValueError("round_index must be a non-negative integer")
        # Reuse the canonical execution validation rather than maintaining a
        # second set of rules for session, branch, actor, and workspace values.
        self.execution_context()

    def execution_context(self, *, timeout_s: float | None = None) -> ExecutionContext:
        return ExecutionContext(
            session_id=self.session_id,
            branch_id=self.branch_id,
            workspace_snapshot_ref=self.workspace_snapshot_ref,
            actor=self.actor,
            mode=self.execution_mode,
            timeout_s=timeout_s,
        )

    def activate(self) -> None:
        if self.state is not EnvironmentState.CREATED:
            raise EnvironmentLifecycleError(
                f"init requires created state, got {self.state.value}"
            )
        self.state = EnvironmentState.ACTIVE
        self.started_at = _now()

    def require_active(self) -> None:
        if self.state is not EnvironmentState.ACTIVE:
            raise EnvironmentLifecycleError(
                f"step requires active state, got {self.state.value}"
            )

    def advance(self) -> None:
        self.require_active()
        self.step_index += 1

    def terminate(self, reason: str) -> None:
        self.require_active()
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("termination reason must be non-empty")
        self.state = EnvironmentState.TERMINATED
        self.termination_reason = reason
        self.ended_at = _now()

    def fail(self, reason: str) -> None:
        if self.state is not EnvironmentState.ACTIVE:
            raise EnvironmentLifecycleError(
                f"failure requires active state, got {self.state.value}"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("failure reason must be non-empty")
        self.state = EnvironmentState.FAILED
        self.termination_reason = reason
        self.ended_at = _now()

    def close(self) -> None:
        if self.state is EnvironmentState.CLOSED:
            return
        self.state = EnvironmentState.CLOSED
        self.ended_at = self.ended_at or _now()

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "actor": self.actor,
            "branch_id": self.branch_id,
            "round_index": self.round_index,
            "workspace_snapshot_ref": self.workspace_snapshot_ref,
            "execution_mode": self.execution_mode,
            "state": self.state.value,
            "step_index": self.step_index,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "termination_reason": self.termination_reason,
            "cleanup_errors": list(self.cleanup_errors),
            "event_errors": list(self.event_errors),
        }


__all__ = ["EnvironmentSession"]
