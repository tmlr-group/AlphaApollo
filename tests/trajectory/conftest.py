"""Shared GPU/Docker-free fixtures for the tests/trajectory suite.

This conftest wires a *real* (local, content-addressed) ``ArtifactStore`` into a
``TrajectoryStore`` under ``tmp_path`` and provides a ``make_event`` factory that
builds valid frozen-contract :class:`~alphaapollo.schema.models.TrajectoryEvent`
inputs for the append / replay / stamping suites.

There are NO torch / ray / openai / docker imports at module top level (the
acceptance criterion): the trajectory store is pure stdlib + the frozen schema
bus + the local ArtifactStore, so the entire suite runs without a GPU, a Docker
daemon, or Ray.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.schema.enums import TrajectoryEventType
from alphaapollo.schema.models import TrajectoryEvent
from alphaapollo.schema.refs import ProvenanceRef
from alphaapollo.trajectory import TrajectoryStore

logger = logging.getLogger(__name__)


@pytest.fixture
def make_event() -> Callable[..., TrajectoryEvent]:
    """Return a factory building a valid ``TrajectoryEvent`` with sane defaults.

    Any field can be overridden by keyword (``make_event(payload={...})``); the
    defaults supply a synthetic ``ProvenanceRef``, an aware UTC timestamp, and a
    default ``TrajectoryEventType`` so the suites need only override what they
    assert on.
    """

    _counter = {"n": 0}

    def _make(**overrides: Any) -> TrajectoryEvent:
        _counter["n"] += 1
        fields: dict[str, Any] = {
            "type": TrajectoryEventType.EVIDENCE_ADDED,
            "event_id": f"evt-{_counter['n']:04d}",
            "session_id": "sess-test",
            "branch_id": None,
            "timestamp": datetime.now(timezone.utc),
            "payload": {},
            "provenance": ProvenanceRef(id="prov-test"),
        }
        fields.update(overrides)
        return TrajectoryEvent(**fields)

    return _make


@pytest.fixture
def tmp_store(tmp_path) -> TrajectoryStore:
    """A ``TrajectoryStore`` backed by a real local ArtifactStore under tmp_path."""
    artifacts = ArtifactStore(tmp_path / "artifacts")
    return TrajectoryStore(jsonl_path=tmp_path / "traj.jsonl", artifacts=artifacts)
