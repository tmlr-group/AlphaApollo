from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from alphaapollo.common.artifacts.schemas import ProvenanceRef
from alphaapollo.common.trajectory.schemas import (
    TRAJECTORY_EVENT_SCHEMA_VERSION,
    TrajectoryEvent,
    TrajectoryEventType,
    require_supported_trajectory_event_schema,
)


def test_historical_trajectory_json_remains_readable() -> None:
    historical = {
        "type": "HypothesisCreated",
        "event_id": "event-1",
        "session_id": "session-1",
        "branch_id": "main",
        "timestamp": "2026-07-17T00:00:00Z",
        "payload": {"candidate_id": "candidate-1", "answer": "42"},
        "cost_delta": {"tokens": 7},
        "provenance": {"id": "model-a"},
    }

    event = TrajectoryEvent.model_validate(historical)

    assert event.type is TrajectoryEventType.HYPOTHESIS_CREATED
    assert event.schema_version == TRAJECTORY_EVENT_SCHEMA_VERSION
    assert event.model_dump(mode="json", exclude_defaults=True) == historical


def test_trajectory_reader_accepts_additive_fields() -> None:
    event = TrajectoryEvent.model_validate(
        {
            "type": "ProblemUnderstood",
            "event_id": "future-event",
            "session_id": "session",
            "timestamp": "2026-07-17T00:00:00Z",
            "payload": {},
            "future_optional_field": {"value": 1},
        }
    )

    assert event.model_extra == {"future_optional_field": {"value": 1}}


def test_trajectory_event_rejects_naive_timestamp_and_non_json_payload() -> None:
    with pytest.raises(ValidationError):
        TrajectoryEvent(
            type=TrajectoryEventType.PROBLEM_UNDERSTOOD,
            event_id="naive",
            session_id="session",
            timestamp=datetime.now(),
            provenance=ProvenanceRef(id="test"),
        )
    with pytest.raises(ValidationError, match="JSON"):
        TrajectoryEvent(
            type=TrajectoryEventType.EVIDENCE_ADDED,
            event_id="unsafe",
            session_id="session",
            timestamp=datetime.now(timezone.utc),
            payload={"unsafe": ("tuple",)},
        )


def test_trajectory_schema_rejects_unknown_major() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        require_supported_trajectory_event_schema("2.0")
