from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from alphaapollo.schema import (
    SCHEMA_VERSION,
    ArtifactRef,
    Budget,
    CandidateSubmission,
    Domain,
    InferenceCaptureRecord,
    ProblemSpec,
    ProblemView,
    ProvenanceRef,
    SolutionPackage,
    TrajectoryEvent,
    TrajectoryEventType,
    TrajectoryRef,
    Verdict,
    VerificationReport,
    VerifierGraphConfig,
    VerifierLayer,
    VerifierResult,
    VoteSummary,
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
    assert event.schema_version == "1.0"
    assert event.sequence is None
    assert event.artifact_refs == []
    assert event.model_dump(mode="json", exclude_defaults=True) == historical


def test_schema_round_trip_preserves_candidate_lineage_and_artifacts() -> None:
    artifact = ArtifactRef(id="artifact-1", hash="a" * 64)
    candidate = CandidateSubmission(
        candidate_id="candidate-2",
        parent_candidate_id="candidate-1",
        session_id="session-1",
        round=1,
        answer_text="revised",
        artifacts=[artifact],
        problem_view=ProblemView(statement="question", domain=Domain.MATH),
    )
    event = TrajectoryEvent(
        type=TrajectoryEventType.HYPOTHESIS_CREATED,
        event_id="event-2",
        session_id="session-1",
        branch_id="main",
        timestamp=datetime.now(timezone.utc),
        payload={"candidate": candidate.model_dump(mode="json")},
        artifact_refs=[artifact],
        provenance=ProvenanceRef(id="solver", version="1"),
        sequence=2,
    )

    restored = TrajectoryEvent.model_validate_json(event.model_dump_json())

    assert restored == event
    restored_candidate = CandidateSubmission.model_validate(restored.payload["candidate"])
    assert restored_candidate.parent_candidate_id == "candidate-1"


def test_problem_verification_and_solution_contracts_connect() -> None:
    problem = ProblemSpec(problem_statement="1 + 1 = ?", domain=Domain.MATH)
    report = VerificationReport(verdict=Verdict.PASS, trust_level=2, is_solve=True)
    solution = SolutionPackage(
        final_answer="2",
        reasoning_summary="addition",
        trust_level=report.trust_level,
        trajectory_summary=TrajectoryRef(id="trajectory-1", location="trajectory.jsonl"),
        confidence=1.0,
    )

    assert problem.model_dump(mode="json")["domain"] == "math"
    assert json.loads(report.model_dump_json())["verdict"] == "pass"
    assert SolutionPackage.model_validate_json(solution.model_dump_json()) == solution


def test_schema_rejects_unknown_fields_and_naive_timestamps() -> None:
    with pytest.raises(ValidationError):
        ProblemSpec(
            problem_statement="x",
            domain=Domain.OTHER,
            unexpected="not allowed",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        TrajectoryEvent(
            type=TrajectoryEventType.PROBLEM_UNDERSTOOD,
            event_id="e",
            session_id="s",
            timestamp=datetime.now(),
            provenance=ProvenanceRef(id="test"),
        )


def test_ground_truth_has_no_field_in_verifier_problem_view() -> None:
    with pytest.raises(ValidationError):
        ProblemView(
            statement="question",
            domain=Domain.MATH,
            gold="secret",  # type: ignore[call-arg]
        )


def test_is_solve_requires_pass_verdict() -> None:
    with pytest.raises(ValidationError, match="is_solve=True requires verdict=PASS"):
        VerificationReport(verdict=Verdict.FAIL, is_solve=True)


def test_verifier_result_omitted_risk_is_conservatively_nonzero() -> None:
    result = VerifierResult(
        verifier_id="weak",
        layer=VerifierLayer.WEAK,
        trust_level=1,
        verdict=Verdict.PASS,
        score=1.0,
    )

    assert result.false_positive_risk == 1.0


def test_vote_summary_requires_a_complete_partition() -> None:
    with pytest.raises(ValidationError, match="must equal"):
        VoteSummary(n=3, n_pass=1, n_fail=1, n_inconclusive=0)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_persistent_float_contracts_reject_non_finite_values(value: float) -> None:
    with pytest.raises(ValidationError):
        Budget(max_dollars=value)
    with pytest.raises(ValidationError, match="finite"):
        VerifierGraphConfig(weights={"judge": value})


@pytest.mark.parametrize(
    "unsafe",
    [float("nan"), float("inf"), ("tuple",), {"not-json"}, object()],
)
def test_persistent_any_fields_reject_values_json_would_mutate(unsafe: object) -> None:
    with pytest.raises(ValidationError, match="JSON|finite"):
        VerificationReport(verdict=Verdict.FAIL, details={"unsafe": unsafe})
    with pytest.raises(ValidationError, match="JSON|finite"):
        TrajectoryEvent(
            type=TrajectoryEventType.EVIDENCE_ADDED,
            event_id="unsafe",
            session_id="session",
            timestamp=datetime.now(timezone.utc),
            payload={"unsafe": unsafe},
        )


def test_persistent_any_fields_round_trip_without_truth_changes() -> None:
    report = VerificationReport(
        verdict=Verdict.FAIL,
        details={"nested": [None, True, "x", 7, 0.5, {"key": "value"}]},
    )

    assert VerificationReport.model_validate_json(report.model_dump_json()) == report


def test_trajectory_reader_accepts_additive_fields_and_missing_provenance() -> None:
    raw = {
        "type": "ProblemUnderstood",
        "event_id": "future-event",
        "session_id": "session",
        "timestamp": "2026-07-17T00:00:00Z",
        "payload": {},
        "future_optional_field": {"value": 1},
    }

    event = TrajectoryEvent.model_validate(raw)

    assert event.provenance is None
    assert event.model_extra == {"future_optional_field": {"value": 1}}
    assert event.model_dump(mode="json")["future_optional_field"] == {"value": 1}


def test_all_versioned_records_share_the_schema_version_constant() -> None:
    now = datetime.now(timezone.utc)
    event = TrajectoryEvent(
        type=TrajectoryEventType.PROBLEM_UNDERSTOOD,
        event_id="event",
        session_id="session",
        timestamp=now,
    )
    capture = InferenceCaptureRecord(
        record_id="capture",
        created_at=now,
        model="model",
    )
    assert {event.schema_version, capture.schema_version} == {SCHEMA_VERSION}
