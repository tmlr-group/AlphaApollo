"""Lifecycle-enum + emission-map snapshot suite — D-10 / OQ-3 (§5.7 freeze).

Pins the frozen-bus invariants for the §5.7 lifecycle event reference so a
missing/extra/renamed event fails the gate (threat T-03-01):

  (a) test_lifecycle_event_snapshot      : exact sorted §5.7 value set (snapshot, OQ-3)
  (b) test_lifecycle_event_count         : member count == 43 (41 §5.7 rows + tool_exec expansion)
  (c) test_emission_map_covers_every_event : LIFECYCLE_EMITS_TRAJECTORY keys == LifecycleEvent
  (d) test_emission_spot_checks          : representative §5.7 emission rows match the doc
  (e) test_emission_values_are_valid_types : every non-None map value is a TrajectoryEventType

No GPU / network / file I/O. Pure-Python. Run:  pytest tests/schema/test_emission_map.py -q
"""

from __future__ import annotations

from alphaapollo.schema.enums import TrajectoryEventType
from alphaapollo.schema.events import LIFECYCLE_EMITS_TRAJECTORY, LifecycleEvent

# Snapshot of the exact §5.7 lifecycle-event value set (transcribed verbatim,
# OQ-3). The tool_exec_start / _update / _end compound row is expanded to its 3
# distinct events. Any add/drop/rename of a §5.7 event fails (a)/(b) until this
# snapshot is updated under explicit review (T-03-01).
EXPECTED_LIFECYCLE_VALUES = sorted(
    [
        # session & checkpoint (6)
        "session_open",
        "session_checkpoint",
        "session_before_fork",
        "session_before_rollback",
        "session_rollback",
        "session_close",
        # discovery (1)
        "registry_discover",
        # run & schedule (3)
        "run_start",
        "schedule_tick",
        "run_end",
        # branch (6)
        "branch_create",
        "branch_before_step",
        "branch_step_end",
        "branch_fork",
        "branch_prune",
        "branch_promote",
        # propose & model (6)
        "memory_retrieve",
        "propose_start",
        "model_route",
        "before_model_request",
        "after_model_response",
        "propose_end",
        # tool (5; compound exec row expanded to 3)
        "tool_before",
        "tool_exec_start",
        "tool_exec_update",
        "tool_exec_end",
        "tool_result",
        # verify (5)
        "verify_start",
        "before_verifier",
        "verifier_result",
        "trust_promote",
        "verify_end",
        # revise (3)
        "revise_start",
        "revise_plan",
        "revise_end",
        # budget (3)
        "budget_charge",
        "budget_threshold",
        "budget_exhausted",
        # memory, steering & solution (5)
        "memory_write",
        "steer_request",
        "steer_apply",
        "solution_build",
        "solution_finalize",
    ]
)

EXPECTED_LIFECYCLE_COUNT = 43


def test_lifecycle_event_snapshot():
    """LifecycleEvent value set == the documented §5.7 set, exact and complete (OQ-3)."""
    actual = sorted(member.value for member in LifecycleEvent)
    # frozenset membership AND sorted-order equality (TESTING.md set/order idiom).
    assert frozenset(actual) == frozenset(EXPECTED_LIFECYCLE_VALUES)
    assert actual == EXPECTED_LIFECYCLE_VALUES


def test_lifecycle_event_count():
    """Member count is pinned at 43 (Success Criterion 2). Locking 41 would drop
    tool_exec_update / tool_exec_end from the expanded compound row."""
    assert len(list(LifecycleEvent)) == EXPECTED_LIFECYCLE_COUNT
    assert len(EXPECTED_LIFECYCLE_VALUES) == EXPECTED_LIFECYCLE_COUNT


def test_emission_map_covers_every_event():
    """LIFECYCLE_EMITS_TRAJECTORY has exactly one entry per LifecycleEvent (D-10)."""
    assert set(LIFECYCLE_EMITS_TRAJECTORY) == set(LifecycleEvent)
    assert len(LIFECYCLE_EMITS_TRAJECTORY) == EXPECTED_LIFECYCLE_COUNT


def test_emission_spot_checks():
    """Representative §5.7 'Emits TrajectoryEvent' rows match the doc verbatim."""
    M = LIFECYCLE_EMITS_TRAJECTORY
    assert M[LifecycleEvent.RUN_START] is TrajectoryEventType.PROBLEM_UNDERSTOOD
    assert M[LifecycleEvent.BRANCH_FORK] is TrajectoryEventType.BRANCH_FORKED
    assert M[LifecycleEvent.BRANCH_PRUNE] is TrajectoryEventType.BRANCH_PRUNED
    assert M[LifecycleEvent.STEER_APPLY] is TrajectoryEventType.HUMAN_INTERVENED
    assert M[LifecycleEvent.VERIFY_END] is TrajectoryEventType.ARTIFACT_GENERATED
    assert M[LifecycleEvent.MEMORY_RETRIEVE] is TrajectoryEventType.EVIDENCE_ADDED
    assert M[LifecycleEvent.SOLUTION_FINALIZE] is TrajectoryEventType.SOLUTION_PACKAGED
    # An observe-only row emits nothing.
    assert M[LifecycleEvent.SCHEDULE_TICK] is None
    assert M[LifecycleEvent.TOOL_EXEC_START] is None


def test_emission_values_are_valid_types():
    """Every non-None emission value is a member of the 16-value TrajectoryEventType."""
    for event, emitted in LIFECYCLE_EMITS_TRAJECTORY.items():
        if emitted is not None:
            assert isinstance(emitted, TrajectoryEventType), event


# Full 43-row snapshot of the §5.7 "Emits TrajectoryEvent" column (IN-04).
# Any silent drift in the map fails this gate before it reaches Phase 3.
_T = TrajectoryEventType
EXPECTED_EMISSION_MAP: dict[str, TrajectoryEventType | None] = {
    # Session & checkpoint (6)
    "session_open": None,
    "session_checkpoint": None,
    "session_before_fork": None,
    "session_before_rollback": None,
    "session_rollback": None,
    "session_close": _T.SOLUTION_PACKAGED,
    # Discovery (1)
    "registry_discover": None,
    # Run & schedule (3)
    "run_start": _T.PROBLEM_UNDERSTOOD,
    "schedule_tick": None,
    "run_end": None,
    # Branch (6)
    "branch_create": _T.PROBLEM_DECOMPOSED,
    "branch_before_step": None,
    "branch_step_end": None,
    "branch_fork": _T.BRANCH_FORKED,
    "branch_prune": _T.BRANCH_PRUNED,
    "branch_promote": None,
    # Propose & model (6)
    "memory_retrieve": _T.EVIDENCE_ADDED,
    "propose_start": None,
    "model_route": None,
    "before_model_request": None,
    "after_model_response": None,
    "propose_end": _T.HYPOTHESIS_CREATED,
    # Tool (5)
    "tool_before": None,
    "tool_exec_start": None,
    "tool_exec_update": None,
    "tool_exec_end": None,
    "tool_result": _T.TOOL_CALLED,
    # Verify (5)
    "verify_start": None,
    "before_verifier": None,
    "verifier_result": _T.VERIFIER_PASSED,
    "trust_promote": None,
    "verify_end": _T.ARTIFACT_GENERATED,
    # Revise (3)
    "revise_start": None,
    "revise_plan": _T.ASSUMPTION_CHANGED,
    "revise_end": None,
    # Budget (3)
    "budget_charge": None,
    "budget_threshold": None,
    "budget_exhausted": None,
    # Memory, steering & solution (5)
    "memory_write": None,
    "steer_request": None,
    "steer_apply": _T.HUMAN_INTERVENED,
    "solution_build": None,
    "solution_finalize": _T.SOLUTION_PACKAGED,
}


def test_emission_map_full_snapshot():
    """All 43 LIFECYCLE_EMITS_TRAJECTORY entries match the documented §5.7 table (IN-04).

    Replaces the 9-row spot-check with a complete snapshot so any silent drift
    in the map fails before Phase 3 reads it as authoritative.
    """
    assert len(EXPECTED_EMISSION_MAP) == EXPECTED_LIFECYCLE_COUNT
    for event in LifecycleEvent:
        assert event.value in EXPECTED_EMISSION_MAP, (
            f"EXPECTED_EMISSION_MAP is missing an entry for {event!r}; add it to the snapshot"
        )
        expected = EXPECTED_EMISSION_MAP[event.value]
        actual = LIFECYCLE_EMITS_TRAJECTORY[event]
        assert actual == expected, (
            f"Emission mismatch for {event!r}: expected {expected!r}, got {actual!r}"
        )


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
