"""Robotics occurrence recording inside the existing Episode/Environment evidence.

Scopes are immutable and context-local. A worker must explicitly capture and run
its caller's context (see AgenticVLAProvider); no thread ID or latest-request join
is used. Snapshots never retain references to subsequently completed rows.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from threading import Lock
from time import monotonic
from typing import Any

from alphacore.artifacts.schemas import require_json_value
from alphacore.environments.robotics.schemas import RobotAction


class ExecutionJournal:
    """One owner's local boundaries; serialized by its existing evidence snapshot."""

    def __init__(self, execution_id: str, *, metadata: dict[str, Any] | None = None) -> None:
        self.execution_id = execution_id
        self.metadata = deepcopy(metadata or {})
        self._rows: list[dict[str, Any]] = []
        self._lock = Lock()

    def begin(self, kind: str, parent_id: str, **facts: Any) -> str:
        with self._lock:
            occurrence_id = f"{self.execution_id}/occurrence/{len(self._rows) + 1}"
            self._rows.append(
                {
                    "id": occurrence_id,
                    "parent_id": parent_id,
                    "kind": kind,
                    "producer": "alphaapollo",
                    "status": "pending",
                    **deepcopy(facts),
                }
            )
        return occurrence_id

    def update(self, occurrence_id: str, **facts: Any) -> None:
        index = int(occurrence_id.rsplit("/", 1)[1]) - 1
        with self._lock:
            row = self._rows[index]
            if row["id"] != occurrence_id:
                raise ValueError("occurrence belongs to another execution")
            self._rows[index] = {**row, **deepcopy(facts)}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            rows = deepcopy(self._rows)
        return {
            "schema_version": 1,
            "execution_id": self.execution_id,
            "producer": "alphaapollo",
            "coverage": "local_boundaries",
            "metadata": deepcopy(self.metadata),
            "occurrences": rows,
        }


@dataclass(frozen=True, slots=True)
class ExecutionScope:
    journal: ExecutionJournal
    parent_id: str


_SCOPE: ContextVar[ExecutionScope | None] = ContextVar("robotics_execution_scope", default=None)


@contextmanager
def execution_scope(journal: ExecutionJournal, parent_id: str) -> Iterator[None]:
    token = _SCOPE.set(ExecutionScope(journal, parent_id))
    try:
        yield
    finally:
        _SCOPE.reset(token)


@contextmanager
def occurrence(kind: str, **facts: Any) -> Iterator[ExecutionScope | None]:
    parent = _SCOPE.get()
    if parent is None:
        yield None
        return
    identity = parent.journal.begin(kind, parent.parent_id, **facts)
    scope = ExecutionScope(parent.journal, identity)
    started = monotonic()
    with execution_scope(scope.journal, identity):
        try:
            yield scope
        except BaseException as error:
            scope.journal.update(
                identity,
                status="raised",
                error_type=type(error).__name__,
                local_wall_seconds=monotonic() - started,
            )
            raise
        else:
            scope.journal.update(
                identity, status="returned", local_wall_seconds=monotonic() - started
            )


def record_handler(function):
    """Instrument actual built-in handler entry, including its argument failures."""

    @wraps(function)
    def execute(self, request, context, **options):
        with occurrence("handler", tool_id=request.tool_id) as scope:
            response = function(self, request, context, **options)
            if scope is not None:
                scope.journal.update(scope.parent_id, exit_code=response.exit_code)
            return response

    return execute


def action_with_scope(action: RobotAction) -> RobotAction:
    """Attach a causal reference at the action caller; preserve generating inference."""
    scope = _SCOPE.get()
    if scope is None:
        return action
    payload = action.to_dict()
    provenance = payload["provenance"]
    provenance["execution_parent"] = {
        "execution_id": scope.journal.execution_id,
        "occurrence_id": scope.parent_id,
    }
    return RobotAction(kind=action.kind, arguments=payload["arguments"], provenance=provenance)


def current_execution_parent() -> dict[str, str]:
    scope = _SCOPE.get()
    return (
        {}
        if scope is None
        else {"execution_id": scope.journal.execution_id, "occurrence_id": scope.parent_id}
    )


def recording_execution_metadata() -> dict[str, Any]:
    scope = _SCOPE.get()
    return (
        {}
        if scope is None
        else {
            "execution": {
                "schema_version": 1,
                "episode_execution_id": scope.journal.execution_id,
                **deepcopy(scope.journal.metadata),
            }
        }
    )


def record_service_receipt(scope: ExecutionScope | None, receipt: Any) -> None:
    """Bad optional metadata rejects accounting, never a previously usable action."""
    if scope is None or receipt is None:
        return
    try:
        require_json_value(receipt, path="$.service_receipt")
    except (TypeError, ValueError):
        receipt = {"invalid_receipt": True}
    scope.journal.update(scope.parent_id, service_receipt=receipt)


def actions_from_occurrence(
    actions: Sequence[RobotAction], scope: ExecutionScope | None
) -> tuple[RobotAction, ...]:
    """Retain a deeper adapter/client reference, or identify the returning provider.

    This associates an exposed chunk with its local producing boundary. It does
    not certify a remote model invocation. Uninstrumented callers keep identity.
    """
    if scope is None:
        return tuple(actions)
    linked = []
    for index, action in enumerate(actions):
        payload = action.to_dict()
        if payload["provenance"].get("inference_execution") is None:
            payload["provenance"].update(
                inference_execution={
                    "execution_id": scope.journal.execution_id,
                    "occurrence_id": scope.parent_id,
                },
                chunk_index=index,
            )
            action = RobotAction(**payload)
        linked.append(action)
    return tuple(linked)
