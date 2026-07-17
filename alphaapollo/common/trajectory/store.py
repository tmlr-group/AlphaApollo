"""Append-only JSONL trajectory log with ArtifactStore-backed blob offload."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.trajectory.protocol import TrajectoryQuery
from alphaapollo.schema import (
    ArtifactRef,
    ProvenanceRef,
    TrajectoryEvent,
    TrajectoryRef,
)

_GROUND_TRUTH_KEYS = frozenset({"gold", "ground_truth", "expected"})


class TrajectoryStoreError(Exception):
    pass


class TrajectoryStore:
    """Single-writer append log; file order is authoritative replay order."""

    def __init__(self, *, jsonl_path: Path, artifacts: ArtifactStore) -> None:
        self._jsonl_path = Path(jsonl_path)
        self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._artifacts = artifacts
        existing = self._read_unfiltered()
        self._event_ids = {event.event_id for event in existing}
        if len(self._event_ids) != len(existing):
            raise TrajectoryStoreError("existing trajectory contains duplicate event_id")
        for expected, event in enumerate(existing):
            if event.sequence is not None and event.sequence != expected:
                raise TrajectoryStoreError(
                    "existing trajectory sequence does not match append order: "
                    f"event {event.event_id!r} has {event.sequence}, expected {expected}"
                )
        self._next_sequence = len(existing)

    @property
    def jsonl_path(self) -> Path:
        return self._jsonl_path

    def append(self, event: TrajectoryEvent) -> TrajectoryEvent:
        if not isinstance(event, TrajectoryEvent):
            raise TrajectoryStoreError(
                f"append expects TrajectoryEvent, got {type(event).__name__}"
            )
        if event.event_id in self._event_ids:
            raise TrajectoryStoreError(f"duplicate event_id {event.event_id!r}")
        if event.sequence is None:
            stored = event.model_copy(update={"sequence": self._next_sequence})
        elif event.sequence != self._next_sequence:
            raise TrajectoryStoreError(
                f"event sequence must be {self._next_sequence}, got {event.sequence}"
            )
        else:
            stored = event

        line = stored.model_dump_json()
        try:
            with self._jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise TrajectoryStoreError(f"failed to append trajectory event: {exc}") from exc

        self._event_ids.add(stored.event_id)
        self._next_sequence += 1
        return stored

    def _read_unfiltered(self) -> list[TrajectoryEvent]:
        if not self._jsonl_path.exists():
            return []
        events: list[TrajectoryEvent] = []
        with self._jsonl_path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                if not raw.strip():
                    continue
                try:
                    events.append(TrajectoryEvent.model_validate_json(raw))
                except Exception as exc:
                    raise TrajectoryStoreError(
                        f"malformed trajectory JSONL at line {line_number}: {exc}"
                    ) from exc
        return events

    def read_events(self, query: TrajectoryQuery | None = None) -> list[TrajectoryEvent]:
        events = self._read_unfiltered()
        if query is None:
            return events
        allowed_types = set(query.event_types)
        selected: list[TrajectoryEvent] = []
        for event in events:
            if query.session_id is not None and event.session_id != query.session_id:
                continue
            if query.branch_id is not None and event.branch_id != query.branch_id:
                continue
            if allowed_types and event.type not in allowed_types:
                continue
            flags = event.payload.get("contamination_flags", [])
            if query.exclude_contaminated and flags:
                continue
            if query.training_eligible_only and not bool(
                event.payload.get("training_eligibility", False)
            ):
                continue
            selected.append(event)
        return selected

    def export(self, query: TrajectoryQuery | None = None) -> list[TrajectoryEvent]:
        """Return neutral semantic records for an owner adapter to transform."""

        return self.read_events(query)

    def export_json(self, query: TrajectoryQuery | None = None) -> list[dict[str, Any]]:
        return [event.model_dump(mode="json") for event in self.export(query)]

    def put_blob(
        self,
        content: bytes,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
        contamination_flags: list[str] | None = None,
    ) -> ArtifactRef:
        artifact = self._artifacts.put(
            content,
            type_=type_,
            created_by=created_by,
            provenance=provenance,
            contamination_flags=contamination_flags,
        )
        return self._artifacts.ref(artifact)

    def get_blob(self, ref: ArtifactRef) -> bytes:
        return self._artifacts.get(ref)

    def trajectory_ref(self) -> TrajectoryRef:
        return TrajectoryRef(
            id=self._jsonl_path.stem,
            location=str(self._jsonl_path),
            version="1.0",
        )

    @staticmethod
    def stamp_payload(
        payload: dict[str, Any],
        *,
        source_flags: list[str],
        training_eligible: bool,
    ) -> dict[str, Any]:
        """Copy, label, and recursively remove evaluation ground truth."""

        stamped = copy.deepcopy(payload)
        flags = sorted(set(source_flags))
        stamped["contamination_flags"] = flags
        stamped["training_eligibility"] = bool(training_eligible) and not flags
        TrajectoryStore._strip_ground_truth(stamped)
        return stamped

    @staticmethod
    def _strip_ground_truth(value: Any) -> None:
        if isinstance(value, dict):
            for key in list(value):
                if key in _GROUND_TRUTH_KEYS:
                    del value[key]
            for nested in value.values():
                TrajectoryStore._strip_ground_truth(nested)
        elif isinstance(value, list):
            for nested in value:
                TrajectoryStore._strip_ground_truth(nested)

    def audit_summary(self) -> dict[str, Any]:
        """Small store-level summary; never substitutes for the event log."""

        events = self._read_unfiltered()
        return {
            "trajectory": self.trajectory_ref().model_dump(mode="json"),
            "event_count": len(events),
            "event_types": sorted({event.type.value for event in events}),
            "session_ids": sorted({event.session_id for event in events}),
        }


__all__ = ["TrajectoryStore", "TrajectoryStoreError"]
