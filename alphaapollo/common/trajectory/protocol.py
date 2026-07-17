"""Policy-free trajectory read/write interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from alphaapollo.schema import TrajectoryEvent, TrajectoryEventType


@dataclass(frozen=True)
class TrajectoryQuery:
    """Neutral event filter; Learning applies DataProto field policy later."""

    session_id: str | None = None
    branch_id: str | None = None
    event_types: tuple[TrajectoryEventType, ...] = ()
    training_eligible_only: bool = False
    exclude_contaminated: bool = False


@runtime_checkable
class TrajectorySink(Protocol):
    def append(self, event: TrajectoryEvent) -> TrajectoryEvent: ...


@runtime_checkable
class TrajectoryReader(Protocol):
    def read_events(self, query: TrajectoryQuery | None = None) -> list[TrajectoryEvent]: ...

    def export(self, query: TrajectoryQuery | None = None) -> list[TrajectoryEvent]: ...


__all__ = ["TrajectoryQuery", "TrajectoryReader", "TrajectorySink"]
