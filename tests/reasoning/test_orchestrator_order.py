"""§5.6 per-step ordering test — STEP_EVENT_ORDER + emit() conformance (03-04).

The ``Orchestrator`` exposes the §5.6 per-step lifecycle ORDER as a single
transcribed constant (``STEP_EVENT_ORDER``) so the loop (03-06) iterates ONE
source of truth — LIFECYCLE-01 conformance is structural, not ad-hoc. This suite:

  - asserts ``STEP_EVENT_ORDER`` starts with ``BRANCH_BEFORE_STEP`` and its
    per-step body ends with ``BRANCH_STEP_END``; the finalize tail is
    ``SOLUTION_BUILD`` then ``SOLUTION_FINALIZE`` (§5.6).
  - drives a recording ``TrajectoryStore`` (a real store on ``tmp_path``), emits
    EACH event in ``STEP_EVENT_ORDER`` through the orchestrator, and asserts the
    recorded ``TrajectoryEvent`` types appear in the §5.6-consistent order — the
    subset of the sequence that emits a non-``None`` TrajectoryEvent (mirroring the
    ``RecordingVerifier`` order-assertion idiom in
    ``tests/verifiers/test_graph_ordering.py``).

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block.
"""

from __future__ import annotations

import pathlib

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.reasoning import STEP_EVENT_ORDER, Orchestrator, OrchestratorError
from alphaapollo.schema.enums import TrajectoryEventType, Verdict, VerifierLayer
from alphaapollo.schema.events import LIFECYCLE_EMITS_TRAJECTORY, LifecycleEvent
from alphaapollo.schema.models import ToolCallRecord, VerifierResult
from alphaapollo.trajectory.store import TrajectoryStore


def _orch(tmp_path: pathlib.Path) -> tuple[Orchestrator, TrajectoryStore]:
    store = TrajectoryStore(
        jsonl_path=tmp_path / "traj.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )
    return Orchestrator(store=store, session_id="sess-order"), store


def _ctx_for(event: LifecycleEvent) -> dict:
    """Provide the live records the two runtime-conditional rows require."""
    if event is LifecycleEvent.TOOL_RESULT:
        return {"tool_record": ToolCallRecord(tool_id="python", exit_code=0)}
    if event is LifecycleEvent.VERIFIER_RESULT:
        return {
            "verifier_result": VerifierResult(
                verifier_id="executable",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=2,
                verdict=Verdict.PASS,
                score=1.0,
            )
        }
    return {}


# ===========================================================================
# STEP_EVENT_ORDER structural assertions (§5.6)
# ===========================================================================
def test_barrel_exports_orchestrator_surface() -> None:
    # `from alphaapollo.reasoning import Orchestrator, OrchestratorError, STEP_EVENT_ORDER`
    assert Orchestrator is not None
    assert OrchestratorError is not None
    assert isinstance(STEP_EVENT_ORDER, tuple)


def test_step_order_starts_and_per_step_tail() -> None:
    assert STEP_EVENT_ORDER[0] is LifecycleEvent.BRANCH_BEFORE_STEP
    # The finalize tail is the last two; the per-step body ends just before it.
    assert STEP_EVENT_ORDER[-2] is LifecycleEvent.SOLUTION_BUILD
    assert STEP_EVENT_ORDER[-1] is LifecycleEvent.SOLUTION_FINALIZE
    per_step_tail = STEP_EVENT_ORDER[-3]
    assert per_step_tail is LifecycleEvent.BRANCH_STEP_END


def test_step_order_contains_canonical_per_step_sequence() -> None:
    # The §5.6 body order (subset checks against the transcribed constant).
    body = STEP_EVENT_ORDER[: STEP_EVENT_ORDER.index(LifecycleEvent.SOLUTION_BUILD)]
    expected = [
        LifecycleEvent.BRANCH_BEFORE_STEP,
        LifecycleEvent.PROPOSE_START,
        LifecycleEvent.TOOL_BEFORE,
        LifecycleEvent.TOOL_EXEC_START,
        LifecycleEvent.TOOL_EXEC_UPDATE,
        LifecycleEvent.TOOL_EXEC_END,
        LifecycleEvent.TOOL_RESULT,
        LifecycleEvent.PROPOSE_END,
        LifecycleEvent.VERIFY_START,
        LifecycleEvent.BEFORE_VERIFIER,
        LifecycleEvent.VERIFIER_RESULT,
        LifecycleEvent.VERIFY_END,
        LifecycleEvent.REVISE_START,
        LifecycleEvent.REVISE_PLAN,
        LifecycleEvent.REVISE_END,
        LifecycleEvent.BUDGET_CHARGE,
        LifecycleEvent.BRANCH_STEP_END,
    ]
    assert list(body) == expected


# ===========================================================================
# emit() in STEP_EVENT_ORDER → §5.6-consistent recorded TrajectoryEvent order
# ===========================================================================
def test_emitting_full_sequence_records_section_56_order(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)

    # The §5.6-consistent expected recorded subset: the events in STEP_EVENT_ORDER
    # whose static map entry is non-None, resolved for the live records we supply.
    expected_types: list[TrajectoryEventType] = []
    for event in STEP_EVENT_ORDER:
        mapped = LIFECYCLE_EMITS_TRAJECTORY[event]
        if mapped is None:
            continue
        if event is LifecycleEvent.TOOL_RESULT:
            expected_types.append(TrajectoryEventType.TOOL_CALLED)
        elif event is LifecycleEvent.VERIFIER_RESULT:
            expected_types.append(TrajectoryEventType.VERIFIER_PASSED)
        else:
            expected_types.append(mapped)

    for event in STEP_EVENT_ORDER:
        orch.emit(event, _ctx_for(event))

    recorded = [e.type for e in store.read_events()]
    assert recorded == expected_types
    # Sanity: the non-None subset is a proper subset (observe-only rows dropped).
    assert len(recorded) < len(STEP_EVENT_ORDER)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-x", "-q"]))
