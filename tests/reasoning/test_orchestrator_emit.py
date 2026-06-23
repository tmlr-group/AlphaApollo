"""Orchestrator.emit() dispatcher tests — LIFECYCLE-01 / TRAJ-02 / §5.8 (03-04).

Behavior contracts, ALL driven through a REAL ``TrajectoryStore`` on ``tmp_path``
(no GPU / Docker / Ray / vLLM — the whole Phase-3 suite stays light):

  Task 1 — static-map lookup + runtime-conditional type resolution + stamping:
    - emit of an event the §5.7 map sends to ``None`` appends ZERO TrajectoryEvents
      (observe-only rows).
    - emit of ``BRANCH_FORK`` appends one ``TrajectoryEvent`` with
      ``type == BRANCH_FORKED``.
    - ``TOOL_RESULT`` resolves ``TOOL_CALLED`` (exit_code 0) vs ``TOOL_FAILED``
      (nonzero) from the live ``ToolCallRecord`` (TRAJ-02, T-03-04-01).
    - ``VERIFIER_RESULT`` resolves ``VERIFIER_FAILED`` (verdict FAIL),
      ``VERIFIER_PASSED`` (PASS at trust < formal bar), and ``CLAIM_VERIFIED``
      (a formal PASS at trust >= 3) from the live ``VerifierResult`` (TRAJ-02).
    - every appended event carries stamped ``contamination_flags`` +
      ``training_eligibility`` in its payload (D-07).
    - a ``VERIFIER_RESULT`` ctx payload carrying a ``repairable_failures`` detail
      with ``gold`` produces an appended event whose payload has NO ``gold`` /
      ``expected`` — routed through ``TrajectoryStore.stamp_payload`` (D-15).

  Task 2 — handler dispatch in registration order + Veto / Patch / Override (§5.8):
    - two handlers run in registration order.
    - a ``Veto`` cancels the emission (zero appended).
    - ``Patch`` merges into the payload; two patches → last-writer-wins.
    - ``Override`` replaces the payload wholesale.
    - ``None`` is observe-only.

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block (mirrors ``tests/verifiers/test_graph_ordering.py``).
"""

from __future__ import annotations

import pathlib

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.reasoning.orchestrator import Orchestrator, OrchestratorError
from alphaapollo.schema.enums import TrajectoryEventType, Verdict, VerifierLayer
from alphaapollo.schema.events import LifecycleEvent, Override, Patch, Veto
from alphaapollo.schema.models import ToolCallRecord, VerifierResult
from alphaapollo.trajectory.store import TrajectoryStore


# ===========================================================================
# Fixtures — a real TrajectoryStore on tmp_path + an Orchestrator over it
# ===========================================================================
def _store(tmp_path: pathlib.Path) -> TrajectoryStore:
    return TrajectoryStore(
        jsonl_path=tmp_path / "traj.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )


def _orch(tmp_path: pathlib.Path) -> tuple[Orchestrator, TrajectoryStore]:
    store = _store(tmp_path)
    orch = Orchestrator(store=store, session_id="sess-1")
    return orch, store


def _tool_record(exit_code: int) -> ToolCallRecord:
    return ToolCallRecord(tool_id="python", exit_code=exit_code)


def _verifier_result(*, verdict: Verdict, layer: VerifierLayer, trust: int) -> VerifierResult:
    return VerifierResult(
        verifier_id=layer.value,
        layer=layer,
        trust_level=trust,
        verdict=verdict,
        score=1.0 if verdict is Verdict.PASS else 0.0,
    )


# ===========================================================================
# Task 1 — static map lookup + observe-only rows
# ===========================================================================
def test_observe_only_event_appends_nothing(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    # PROPOSE_START maps to None in LIFECYCLE_EMITS_TRAJECTORY (observe-only).
    orch.emit(LifecycleEvent.PROPOSE_START, {})
    assert store.read_events() == []


def test_branch_fork_appends_branch_forked(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.emit(LifecycleEvent.BRANCH_FORK, {"branch_id": "b-1"})
    events = store.read_events()
    assert len(events) == 1
    assert events[0].type is TrajectoryEventType.BRANCH_FORKED
    assert events[0].session_id == "sess-1"
    assert events[0].branch_id == "b-1"


# ===========================================================================
# Task 1 — runtime-conditional resolution (TRAJ-02)
# ===========================================================================
def test_tool_result_exit0_is_tool_called(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.emit(LifecycleEvent.TOOL_RESULT, {"tool_record": _tool_record(0)})
    events = store.read_events()
    assert len(events) == 1
    assert events[0].type is TrajectoryEventType.TOOL_CALLED


def test_tool_result_nonzero_is_tool_failed(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.emit(LifecycleEvent.TOOL_RESULT, {"tool_record": _tool_record(1)})
    events = store.read_events()
    assert len(events) == 1
    assert events[0].type is TrajectoryEventType.TOOL_FAILED


def test_verifier_result_fail_is_verifier_failed(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    vr = _verifier_result(verdict=Verdict.FAIL, layer=VerifierLayer.EXECUTABLE, trust=2)
    orch.emit(LifecycleEvent.VERIFIER_RESULT, {"verifier_result": vr})
    events = store.read_events()
    assert len(events) == 1
    assert events[0].type is TrajectoryEventType.VERIFIER_FAILED


def test_verifier_result_pass_is_verifier_passed(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    vr = _verifier_result(verdict=Verdict.PASS, layer=VerifierLayer.EXECUTABLE, trust=2)
    orch.emit(LifecycleEvent.VERIFIER_RESULT, {"verifier_result": vr})
    events = store.read_events()
    assert len(events) == 1
    assert events[0].type is TrajectoryEventType.VERIFIER_PASSED


def test_verifier_result_formal_pass_is_claim_verified(tmp_path: pathlib.Path) -> None:
    """A formal-layer PASS at trust >= 3 is a verified claim (documented rule)."""
    orch, store = _orch(tmp_path)
    vr = _verifier_result(verdict=Verdict.PASS, layer=VerifierLayer.FORMAL, trust=3)
    orch.emit(LifecycleEvent.VERIFIER_RESULT, {"verifier_result": vr})
    events = store.read_events()
    assert len(events) == 1
    assert events[0].type is TrajectoryEventType.CLAIM_VERIFIED


# ===========================================================================
# Task 1 — stamping (D-07) + GT-stripping (D-15)
# ===========================================================================
def test_appended_payload_is_stamped(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.emit(LifecycleEvent.BRANCH_FORK, {"payload": {"k": "v"}})
    payload = store.read_events()[0].payload
    assert "contamination_flags" in payload
    assert "training_eligibility" in payload
    assert payload["k"] == "v"


def test_contamination_flags_propagate(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.emit(
        LifecycleEvent.BRANCH_FORK,
        {"contamination_flags": ["leaked"], "training_eligible": True},
    )
    payload = store.read_events()[0].payload
    assert payload["contamination_flags"] == ["leaked"]
    # Conservative: any contamination flag forces eligibility False (D-07).
    assert payload["training_eligibility"] is False


def test_verifier_result_payload_strips_ground_truth(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    vr = _verifier_result(verdict=Verdict.FAIL, layer=VerifierLayer.EXECUTABLE, trust=2)
    ctx = {
        "verifier_result": vr,
        "payload": {
            "repairable_failures": [
                {"layer": "executable", "details": {"gold": "42", "extracted": "41"}}
            ],
            "expected": "42",
        },
    }
    orch.emit(LifecycleEvent.VERIFIER_RESULT, ctx)
    payload = store.read_events()[0].payload
    # No gold/expected anywhere in the recorded payload (D-15).
    assert "expected" not in payload
    assert "gold" not in payload["repairable_failures"][0]["details"]
    # The model's own answer survives.
    assert payload["repairable_failures"][0]["details"]["extracted"] == "41"


# ===========================================================================
# Task 1 — fail-loud
# ===========================================================================
def test_unknown_event_fails_loud(tmp_path: pathlib.Path) -> None:
    orch, _ = _orch(tmp_path)
    with pytest.raises(OrchestratorError):
        orch.emit("not_a_lifecycle_event", {})  # type: ignore[arg-type]


def test_tool_result_missing_record_fails_loud(tmp_path: pathlib.Path) -> None:
    orch, _ = _orch(tmp_path)
    with pytest.raises(OrchestratorError):
        orch.emit(LifecycleEvent.TOOL_RESULT, {})


def test_verifier_result_missing_record_fails_loud(tmp_path: pathlib.Path) -> None:
    orch, _ = _orch(tmp_path)
    with pytest.raises(OrchestratorError):
        orch.emit(LifecycleEvent.VERIFIER_RESULT, {})


# ===========================================================================
# Task 2 — handler dispatch in registration order
# ===========================================================================
def test_handlers_run_in_registration_order(tmp_path: pathlib.Path) -> None:
    orch, _ = _orch(tmp_path)
    trace: list[str] = []
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: trace.append("first") or None)
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: trace.append("second") or None)
    orch.emit(LifecycleEvent.BRANCH_FORK, {})
    assert trace == ["first", "second"]


def test_veto_handler_cancels_emission(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: Veto(reason="blocked"))
    orch.emit(LifecycleEvent.BRANCH_FORK, {})
    assert store.read_events() == []


def test_veto_short_circuits_later_handlers(tmp_path: pathlib.Path) -> None:
    orch, _ = _orch(tmp_path)
    trace: list[str] = []
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: Veto())
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: trace.append("ran") or None)
    orch.emit(LifecycleEvent.BRANCH_FORK, {})
    assert trace == []


def test_patch_merges_into_payload(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: Patch(added="yes"))
    orch.emit(LifecycleEvent.BRANCH_FORK, {"payload": {"orig": 1}})
    payload = store.read_events()[0].payload
    assert payload["orig"] == 1
    assert payload["added"] == "yes"


def test_two_patches_last_writer_wins(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: Patch(k="first"))
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: Patch(k="second"))
    orch.emit(LifecycleEvent.BRANCH_FORK, {})
    assert store.read_events()[0].payload["k"] == "second"


def test_override_replaces_payload_wholesale(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.register(
        LifecycleEvent.BRANCH_FORK,
        lambda e, c: Override({"only": "this"}),
    )
    orch.emit(LifecycleEvent.BRANCH_FORK, {"payload": {"orig": 1}})
    payload = store.read_events()[0].payload
    assert "orig" not in payload
    assert payload["only"] == "this"


def test_none_handler_is_observe_only(tmp_path: pathlib.Path) -> None:
    orch, store = _orch(tmp_path)
    orch.register(LifecycleEvent.BRANCH_FORK, lambda e, c: None)
    orch.emit(LifecycleEvent.BRANCH_FORK, {"payload": {"orig": 1}})
    assert store.read_events()[0].payload["orig"] == 1


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-x", "-q"]))
