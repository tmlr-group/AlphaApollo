"""Causal-order replay read + contamination/eligibility stamping + GT-stripping.

Covers Task 2 of 03-01 (TRAJ-02, XCUT-04, D-05/D-07/D-15):

  - ``read_events`` reconstructs the event stream in append/causal order; a
    recorded sequence written then read back is byte-equal event-for-event,
  - re-reading the same on-disk JSONL twice yields identical event lists
    (deterministic replay source),
  - a malformed JSONL line fails loud with the 1-based line number,
  - ``stamp_payload`` propagates contamination_flags honestly (sorted+deduped)
    and forces ``training_eligibility=False`` whenever any flag is present
    (contaminated never eligible),
  - ``stamp_payload`` strips ``gold``/``expected`` from every nested
    ``repairable_failures[*].details`` (D-15) while preserving ``extracted``,
  - ``stamp_payload`` never mutates its input dict and is deterministic.
"""

from __future__ import annotations

import pytest

from alphaapollo.trajectory import TrajectoryStore, TrajectoryStoreError


# ---------------------------------------------------------------------------
# read_events — causal-order replay source (XCUT-04, D-05)
# ---------------------------------------------------------------------------
def test_read_events_round_trips_in_append_order(tmp_store, make_event):
    events = [make_event(event_id=f"e-{i}") for i in range(4)]
    for ev in events:
        tmp_store.append(ev)

    read = tmp_store.read_events()
    assert read == events, "events come back byte-equal, in append/causal order"
    assert [e.event_id for e in read] == [e.event_id for e in events]


def test_read_events_is_deterministic(tmp_store, make_event):
    for i in range(3):
        tmp_store.append(make_event(event_id=f"e-{i}"))
    first = tmp_store.read_events()
    second = tmp_store.read_events()
    assert first == second, "re-reading the same on-disk log yields identical events"


def test_read_events_empty_for_fresh_store(tmp_store):
    assert tmp_store.read_events() == []


def test_read_events_fails_loud_on_malformed_line(tmp_store, make_event):
    tmp_store.append(make_event(event_id="ok-1"))
    # Inject a malformed second line directly onto the log.
    with tmp_store._jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write("{ this is not valid json }\n")
    tmp_store.append(make_event(event_id="ok-3"))

    with pytest.raises(TrajectoryStoreError) as exc:
        tmp_store.read_events()
    assert "2" in str(exc.value), "error names the 1-based malformed line number"


# ---------------------------------------------------------------------------
# stamp_payload — D-07 honest propagation
# ---------------------------------------------------------------------------
def test_stamp_contaminated_is_never_training_eligible():
    out = TrajectoryStore.stamp_payload(
        {"answer": 4}, source_flags=["leak"], training_eligible=True
    )
    assert out["training_eligibility"] is False
    assert out["contamination_flags"] == ["leak"]


def test_stamp_clean_verified_branch_is_eligible():
    out = TrajectoryStore.stamp_payload(
        {"answer": 4}, source_flags=[], training_eligible=True
    )
    assert out["training_eligibility"] is True
    assert out["contamination_flags"] == []


def test_stamp_flags_are_sorted_and_deduped():
    out = TrajectoryStore.stamp_payload(
        {}, source_flags=["b", "a", "b", "a"], training_eligible=False
    )
    assert out["contamination_flags"] == ["a", "b"]


# ---------------------------------------------------------------------------
# stamp_payload — D-15 GT-stripping (red->green: fails before _strip_gt exists)
# ---------------------------------------------------------------------------
def test_stamp_strips_gold_from_nested_repairable_failures():
    payload = {
        "repairable_failures": [
            {"layer": "executable", "details": {"gold": 42, "extracted": 7}},
            {"layer": "weak", "details": {"expected": "QED", "note": "mismatch"}},
        ],
        "verifier_result": {"details": {"gold": 99}},
    }
    out = TrajectoryStore.stamp_payload(payload, source_flags=[], training_eligible=False)

    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert k not in ("gold", "expected"), f"GT key {k!r} leaked into payload"
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(out)
    # The model's OWN answer survives.
    assert out["repairable_failures"][0]["details"]["extracted"] == 7
    assert out["repairable_failures"][1]["details"]["note"] == "mismatch"


def test_stamp_does_not_mutate_input():
    payload = {"repairable_failures": [{"details": {"gold": 1, "extracted": 2}}]}
    TrajectoryStore.stamp_payload(payload, source_flags=["x"], training_eligible=True)
    # Input still carries gold + has no stamp fields added.
    assert payload["repairable_failures"][0]["details"]["gold"] == 1
    assert "contamination_flags" not in payload
    assert "training_eligibility" not in payload


def test_stamp_is_deterministic():
    payload = {"repairable_failures": [{"details": {"gold": 5, "extracted": 6}}]}
    a = TrajectoryStore.stamp_payload(payload, source_flags=["f"], training_eligible=True)
    b = TrajectoryStore.stamp_payload(payload, source_flags=["f"], training_eligible=True)
    assert a == b


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
