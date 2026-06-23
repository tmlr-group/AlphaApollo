"""VerifierGraph ordering + short-circuit + routing tests (VERIFY-01 / D-10).

Behavior contracts, ALL via recording fake layers (no GPU / Docker / Ray):

  - the layers run in the FIXED cheap→expensive order
    ``weak → executable → scientific → formal → meta`` (recording fake asserts the
    call order).
  - a NON-repairable early fail (a fail with no concrete actionable failing case —
    an unparseable proof / crashing input) short-circuits BEFORE the expensive
    layers: the FormalVerifier fake is NEVER invoked (call-count == 0) — VERIFY-01.
  - a REPAIRABLE early fail (a concrete failing pytest case in ``details``) is
    FLAGGED in the aggregate for Phase 3 but does NOT short-circuit and does NOT
    retry — Phase 2 records the flag only (D-10).
  - routing (Pattern 4 / D-13): an AIME spec routes the executable slot to the
    AnswerChecker; a miniF2F spec routes to the formal layer.

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block (mirrors ``tests/schema/test_round_trip.py``).
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.graph import VerifierGraph, VerifierGraphReport


# ===========================================================================
# Recording fake layer — drives the graph with no GPU/Docker, records calls
# ===========================================================================
class RecordingVerifier:
    """A fake ``Verifier`` that records each call into a shared trace and returns
    a configured ``VerifierResult`` (built for its layer).

    ``calls`` counts invocations (for the short-circuit not-invoked assertion);
    ``trace`` is the shared ordered list of layer names (for the order assertion).
    """

    def __init__(
        self,
        *,
        layer: VerifierLayer,
        verdict: Verdict,
        trust_level: int,
        trace: list[str],
        verifier_id: str | None = None,
        details: dict | None = None,
        score: float | None = None,
    ) -> None:
        self._layer = layer
        self._verdict = verdict
        self._trust_level = trust_level
        self._trace = trace
        self._verifier_id = verifier_id or layer.value
        self._details = details or {}
        self._score = score if score is not None else (1.0 if verdict is Verdict.PASS else 0.0)
        self.calls = 0

    def verify(self, candidate: object, spec: ProblemSpec) -> VerifierResult:  # noqa: ARG002
        self.calls += 1
        self._trace.append(self._layer.value)
        return VerifierResult(
            verifier_id=self._verifier_id,
            layer=self._layer,
            trust_level=self._trust_level,
            verdict=self._verdict,
            score=self._score,
            details=self._details,
        )


def _aime_spec() -> ProblemSpec:
    """An AIME ProblemSpec (domain MATH + ``final_answer == N``) — routes to AnswerChecker."""
    return ProblemSpec(
        problem_statement="Find the answer.",
        domain=Domain.MATH,
        success_criteria=["final_answer == 42"],
    )


def _formal_spec() -> ProblemSpec:
    """A miniF2F ProblemSpec (domain FORMAL + lean4 criterion) — routes to formal layer."""
    return ProblemSpec(
        problem_statement="theorem t : 1 = 1",
        domain=Domain.FORMAL,
        success_criteria=["lean4 theorem t compiles with no sorry"],
    )


def _all_pass_graph(trace: list[str]) -> tuple[VerifierGraph, dict[str, RecordingVerifier]]:
    """Build a graph whose trust-bearing layers all PASS and stubs are no-trust."""
    layers = {
        "weak": RecordingVerifier(
            layer=VerifierLayer.WEAK, verdict=Verdict.PASS, trust_level=1, trace=trace
        ),
        "executable": RecordingVerifier(
            layer=VerifierLayer.EXECUTABLE, verdict=Verdict.PASS, trust_level=2, trace=trace
        ),
        "answer_checker": RecordingVerifier(
            layer=VerifierLayer.EXECUTABLE,
            verdict=Verdict.PASS,
            trust_level=2,
            trace=trace,
            verifier_id="answer_checker",
        ),
        "scientific": RecordingVerifier(
            layer=VerifierLayer.SCIENTIFIC, verdict=Verdict.INCONCLUSIVE, trust_level=0, trace=trace
        ),
        "formal": RecordingVerifier(
            layer=VerifierLayer.FORMAL, verdict=Verdict.PASS, trust_level=3, trace=trace
        ),
        "meta": RecordingVerifier(
            layer=VerifierLayer.META, verdict=Verdict.INCONCLUSIVE, trust_level=0, trace=trace
        ),
    }
    graph = VerifierGraph(
        weak=layers["weak"],
        executable=layers["executable"],
        answer_checker=layers["answer_checker"],
        formal=layers["formal"],
        scientific=layers["scientific"],
        meta=layers["meta"],
    )
    return graph, layers


# ===========================================================================
# Ordering — fixed cheap→expensive order (VERIFY-01)
# ===========================================================================
def test_layers_run_in_fixed_cheap_to_expensive_order() -> None:
    trace: list[str] = []
    graph, _ = _all_pass_graph(trace)

    report = graph.verify("candidate", _formal_spec())

    assert isinstance(report, VerifierGraphReport)
    # weak → executable → scientific → formal → meta (the stubs run but vote 0).
    assert trace == ["weak", "executable", "scientific", "formal", "meta"]


def test_weak_layer_always_runs_first() -> None:
    trace: list[str] = []
    graph, _ = _all_pass_graph(trace)

    graph.verify("candidate", _aime_spec())

    assert trace[0] == "weak"


# ===========================================================================
# Short-circuit — non-repairable early fail skips the expensive layers (VERIFY-01)
# ===========================================================================
def test_non_repairable_fail_short_circuits_before_expensive_layers() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)
    # Make the executable layer FAIL with NO concrete failing case → non-repairable.
    layers["executable"]._verdict = Verdict.FAIL
    layers["executable"]._trust_level = 2
    layers["executable"]._details = {"error": "crashing input"}

    report = graph.verify({"code": "boom", "test": "boom"}, _formal_spec())

    # The expensive FORMAL fake is NEVER invoked (VERIFY-01 — call-count assertion).
    assert layers["formal"].calls == 0
    assert layers["scientific"].calls == 0
    assert layers["meta"].calls == 0
    assert report.short_circuited is True
    assert "formal" not in trace


def test_short_circuit_still_runs_cheap_layers_first() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)
    layers["executable"]._verdict = Verdict.FAIL
    layers["executable"]._details = {"error": "crashing input"}

    graph.verify({"code": "x", "test": "x"}, _formal_spec())

    # weak + executable still ran before the short-circuit.
    assert trace == ["weak", "executable"]


def test_weak_inconclusive_does_not_short_circuit() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)
    # A weak INCONCLUSIVE (scorer error) is not a fail — the graph keeps going.
    layers["weak"]._verdict = Verdict.INCONCLUSIVE

    graph.verify("candidate", _formal_spec())

    assert layers["formal"].calls == 1


# ===========================================================================
# Repairable fail — flagged for Phase 3, no short-circuit, no retry (D-10)
# ===========================================================================
def test_repairable_fail_is_flagged_and_does_not_short_circuit() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)
    # A concrete failing pytest case → REPAIRABLE: flag for Phase 3, keep running.
    layers["executable"]._verdict = Verdict.FAIL
    layers["executable"]._details = {"failing_test": "t::case", "message": "assert 1 == 2"}

    report = graph.verify({"code": "x", "test": "x"}, _formal_spec())

    # NOT short-circuited; the expensive formal layer STILL ran.
    assert report.short_circuited is False
    assert layers["formal"].calls == 1
    # The concrete failing case is flagged for Phase 3.
    assert len(report.repairable_failures) == 1
    assert report.repairable_failures[0]["layer"] == "executable"
    assert report.repairable_failures[0]["details"]["failing_test"] == "t::case"


def test_repairable_fail_does_not_retry_the_layer() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)
    layers["executable"]._verdict = Verdict.FAIL
    layers["executable"]._details = {"failing_test": "t::case"}

    graph.verify({"code": "x", "test": "x"}, _formal_spec())

    # Phase 2 records the flag only — the failing layer is invoked exactly once.
    assert layers["executable"].calls == 1


def test_weak_fail_does_not_short_circuit_trust_bearing_layers() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)
    # An advisory weak low-score FAIL (no concrete failing case) must NOT short-circuit
    # — the trust-bearing formal layer still runs. The advisory weak layer can neither
    # certify nor block (D-07 / F3).
    layers["weak"]._verdict = Verdict.FAIL

    report = graph.verify("candidate", _formal_spec())

    assert layers["formal"].calls == 1   # formal MUST still run despite the weak FAIL
    assert report.short_circuited is False


# ===========================================================================
# Routing (Pattern 4 / D-13)
# ===========================================================================
def test_aime_spec_routes_to_answer_checker() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)

    graph.verify("\\boxed{42}", _aime_spec())

    # AIME → the AnswerChecker fake fires; the generic executable fake does NOT.
    assert layers["answer_checker"].calls == 1
    assert layers["executable"].calls == 0


def test_formal_spec_routes_to_formal_layer() -> None:
    trace: list[str] = []
    graph, layers = _all_pass_graph(trace)

    graph.verify("theorem t : 1 = 1 := by rfl", _formal_spec())

    # miniF2F → the generic executable fake runs (not AnswerChecker), and the
    # formal layer is reached.
    assert layers["answer_checker"].calls == 0
    assert layers["executable"].calls == 1
    assert layers["formal"].calls == 1


def test_per_layer_results_are_collected_for_phase3_emit() -> None:
    trace: list[str] = []
    graph, _ = _all_pass_graph(trace)

    report = graph.verify("candidate", _formal_spec())

    # Every per-layer VerifierResult is collected unchanged (shaped for §5.8 emit).
    assert all(isinstance(r, VerifierResult) for r in report.results)
    assert [r.layer for r in report.results] == [
        VerifierLayer.WEAK,
        VerifierLayer.EXECUTABLE,
        VerifierLayer.SCIENTIFIC,
        VerifierLayer.FORMAL,
        VerifierLayer.META,
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
