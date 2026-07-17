from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.trajectory import (
    TrajectoryQuery,
    TrajectoryReader,
    TrajectorySink,
    TrajectoryStore,
    TrajectoryStoreError,
)
from alphaapollo.schema import (
    ProvenanceRef,
    TrajectoryEvent,
    TrajectoryEventType,
)


def _event(
    event_id: str,
    event_type: TrajectoryEventType,
    *,
    payload: dict | None = None,
    session_id: str = "session-1",
) -> TrajectoryEvent:
    return TrajectoryEvent(
        type=event_type,
        event_id=event_id,
        session_id=session_id,
        branch_id="main",
        timestamp=datetime.now(timezone.utc),
        payload=payload or {},
        provenance=ProvenanceRef(id="test"),
    )


def _store(tmp_path: Path) -> TrajectoryStore:
    return TrajectoryStore(
        jsonl_path=tmp_path / "trajectory.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )


def test_store_satisfies_protocols_and_assigns_replay_sequence(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert isinstance(store, TrajectorySink)
    assert isinstance(store, TrajectoryReader)

    first = store.append(_event("e1", TrajectoryEventType.PROBLEM_UNDERSTOOD))
    second = store.append(_event("e2", TrajectoryEventType.HYPOTHESIS_CREATED))

    assert first.sequence == 0
    assert second.sequence == 1
    assert store.read_events() == [first, second]
    assert TrajectoryStore(
        jsonl_path=store.jsonl_path,
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    ).read_events() == [first, second]


def test_duplicate_id_and_out_of_order_sequence_fail_loudly(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.append(_event("e1", TrajectoryEventType.PROBLEM_UNDERSTOOD))

    with pytest.raises(TrajectoryStoreError, match="duplicate"):
        store.append(_event("e1", TrajectoryEventType.EVIDENCE_ADDED))
    with pytest.raises(TrajectoryStoreError, match="sequence must be 1"):
        store.append(
            _event("e2", TrajectoryEventType.EVIDENCE_ADDED).model_copy(
                update={"sequence": 7}
            )
        )


def test_training_query_returns_clean_eligible_semantic_events(tmp_path: Path) -> None:
    store = _store(tmp_path)
    eligible = TrajectoryStore.stamp_payload(
        {"prompt": "question", "response": "answer"},
        source_flags=[],
        training_eligible=True,
    )
    contaminated = TrajectoryStore.stamp_payload(
        {"prompt": "seen", "response": "bad"},
        source_flags=["benchmark_seen"],
        training_eligible=True,
    )
    store.append(_event("clean", TrajectoryEventType.SOLUTION_PACKAGED, payload=eligible))
    store.append(
        _event("dirty", TrajectoryEventType.SOLUTION_PACKAGED, payload=contaminated)
    )
    store.append(
        _event(
            "audit-only",
            TrajectoryEventType.TOOL_CALLED,
            payload={"training_eligibility": False},
        )
    )

    exported = store.export(TrajectoryQuery(training_eligible_only=True))

    assert [event.event_id for event in exported] == ["clean"]
    assert store.export_json(TrajectoryQuery(training_eligible_only=True))[0][
        "payload"
    ]["response"] == "answer"


def test_stamp_payload_strips_nested_ground_truth_without_mutating_input() -> None:
    source = {
        "response": "model answer",
        "details": {"gold": "secret", "ground_truth": "secret", "kept": 1},
        "items": [{"expected": "secret", "extracted": "model answer"}],
    }

    stamped = TrajectoryStore.stamp_payload(
        source, source_flags=[], training_eligible=True
    )

    assert "secret" not in str(stamped)
    assert stamped["details"]["kept"] == 1
    assert stamped["items"][0]["extracted"] == "model answer"
    assert source["details"]["gold"] == "secret"


def test_blob_reference_recovers_exact_large_payload(tmp_path: Path) -> None:
    store = _store(tmp_path)
    ref = store.put_blob(
        b"long completion",
        type_="model-response",
        created_by="generation",
        provenance=ProvenanceRef(id="model-a"),
    )
    event = _event(
        "response",
        TrajectoryEventType.HYPOTHESIS_CREATED,
        payload={"response_ref": ref.model_dump(mode="json")},
    ).model_copy(update={"artifact_refs": [ref]})
    stored = store.append(event)

    assert store.get_blob(stored.artifact_refs[0]) == b"long completion"


def test_malformed_line_names_its_line_number(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.append(_event("ok", TrajectoryEventType.PROBLEM_UNDERSTOOD))
    with store.jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write("{not json}\n")

    with pytest.raises(TrajectoryStoreError, match="line 2"):
        store.read_events()


def test_reattach_rejects_sequence_that_disagrees_with_file_order(tmp_path: Path) -> None:
    store = _store(tmp_path)
    event = _event("bad-sequence", TrajectoryEventType.PROBLEM_UNDERSTOOD).model_copy(
        update={"sequence": 9}
    )
    store.jsonl_path.write_text(event.model_dump_json() + "\n", encoding="utf-8")

    with pytest.raises(TrajectoryStoreError, match="expected 0"):
        _store(tmp_path)


def test_query_filters_session_branch_and_event_type(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.append(_event("s1", TrajectoryEventType.TOOL_CALLED, session_id="one"))
    store.append(_event("s2", TrajectoryEventType.VERIFIER_PASSED, session_id="two"))

    query = TrajectoryQuery(
        session_id="two",
        branch_id="main",
        event_types=(TrajectoryEventType.VERIFIER_PASSED,),
        exclude_contaminated=False,
    )
    assert [event.event_id for event in store.read_events(query)] == ["s2"]
