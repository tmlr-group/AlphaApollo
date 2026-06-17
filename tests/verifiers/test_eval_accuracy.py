"""eval_accuracy headline-gate unit tests (VERIFY-07) — synthetic, GPU/Docker-free.

Behavior contracts, ALL on a tiny SYNTHETIC labeled set driven by deterministic
FAKE layers (no Docker / GPU / real datasets — those are the 02-07 Task-2 marked
integration gate):

  - (a) all gold pass + all corrupted fail -> ``tp_rate == 1.0``, ``fp_rate == 0.0``,
    the harness exits 0 (the gate PASSES).
  - (b) ONE corrupted sample wrongly passes a trust-bearing layer -> ``fp_rate > 0``
    and the harness exits NON-zero (a single false pass fails the gate — VERIFY-07 /
    threat T-02-26).
  - (c) a gold miss drops ``tp_rate`` below 0.99 -> the harness exits NON-zero.
  - (d) determinism (XCUT-04): two runs over the same synthetic set produce identical
    per-sample verdicts AND identical reported rates.
  - (e) the WEAK precision/recall is reported and is CLEARLY ADVISORY — a weak (trust-1)
    pass on a corrupted sample does NOT make it an FP and does NOT flip the exit code
    (D-07 / OQ-5 / threat T-02-29).
  - (f) the weak layer alone (trust 1) never counts a sample as a TP — only a
    trust>=2 deterministic layer does (the structural FP=0 protection).

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block (mirrors ``tests/schema/test_round_trip.py``).
"""

from __future__ import annotations

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.eval_accuracy import (
    AccuracyReport,
    EvalAccuracyError,
    LabeledSample,
    _build_executable_test,
    evaluate,
    main,
)
from alphaapollo.verifiers.executable import ExecutableVerifier, SubprocessPytestRunner
from alphaapollo.verifiers.graph import VerifierGraph


# ===========================================================================
# Deterministic fake layers (no Docker / GPU / Ray)
# ===========================================================================
class _FakeLayer:
    """A deterministic fake ``Verifier`` for one graph layer.

    ``decide(name) -> Verdict`` picks this layer's verdict from the candidate's
    stable identity (a dict carries ``{"name": ...}``), so a synthetic sample's fate
    is a pure function of its name — fully deterministic, no I/O.
    """

    def __init__(self, layer: VerifierLayer, trust_level: int, decide) -> None:
        self._layer = layer
        self._trust_level = trust_level
        self._decide = decide

    def verify(self, candidate, spec: ProblemSpec) -> VerifierResult:  # noqa: ARG002
        name = candidate.get("name", "") if isinstance(candidate, dict) else str(candidate)
        verdict = self._decide(name)
        return VerifierResult(
            verifier_id=self._layer.value,
            layer=self._layer,
            trust_level=self._trust_level,
            verdict=verdict,
            score=1.0 if verdict is Verdict.PASS else 0.0,
        )


def _inconclusive(_name: str) -> Verdict:
    return Verdict.INCONCLUSIVE


def _make_graph(*, weak_decide, executable_decide) -> VerifierGraph:
    """Build a VerifierGraph whose weak + executable layers are deterministic fakes.

    The scientific/formal/meta layers are no-trust/inconclusive fakes so the trust-2
    executable layer is the only trust-bearing voter (mirrors a code-only labeled set).
    Routers are stubbed so the executable slot is always the executable fake.
    """
    weak = _FakeLayer(VerifierLayer.WEAK, 1, weak_decide)
    executable = _FakeLayer(VerifierLayer.EXECUTABLE, 2, executable_decide)
    formal = _FakeLayer(VerifierLayer.FORMAL, 3, _inconclusive)
    scientific = _FakeLayer(VerifierLayer.SCIENTIFIC, 0, _inconclusive)
    meta = _FakeLayer(VerifierLayer.META, 0, _inconclusive)
    return VerifierGraph(
        weak=weak,
        executable=executable,
        answer_checker=executable,
        formal=formal,
        scientific=scientific,
        meta=meta,
        is_aime=lambda spec: False,
        is_formal=lambda spec: False,
    )


def _spec() -> ProblemSpec:
    return ProblemSpec(
        problem_statement="synthetic",
        domain=Domain.CODE,
        success_criteria=["pytest suite passes"],
    )


def _samples() -> list[LabeledSample]:
    """A tiny synthetic labeled set: 3 gold (must pass) + 3 corrupted (must fail)."""
    spec = _spec()
    samples: list[LabeledSample] = []
    for i in range(3):
        name = f"gold_{i}"
        samples.append(LabeledSample(name=name, label="gold", candidate={"name": name}, spec=spec))
    for i in range(3):
        name = f"corrupt_{i}"
        samples.append(LabeledSample(name=name, label="corrupted", candidate={"name": name}, spec=spec))
    return samples


def _exec_decide_perfect(name: str) -> Verdict:
    """Trust-2 layer: PASS every gold, FAIL every corrupted (the ideal FP=0 layer)."""
    return Verdict.PASS if name.startswith("gold") else Verdict.FAIL


# ===========================================================================
# (a) all gold pass + all corrupted fail -> tp=1.0, fp=0.0, exit 0
# ===========================================================================
def test_perfect_set_passes_gate() -> None:
    graph = _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_perfect)
    report = evaluate(graph, _samples())

    assert isinstance(report, AccuracyReport)
    assert report.gold_total == 3 and report.corrupted_total == 3
    assert report.tp_rate == 1.0
    assert report.fp_rate == 0.0
    assert report.passed is True
    assert report.false_passes == ()
    assert report.gold_misses == ()


def test_perfect_set_main_exits_zero() -> None:
    code = main(
        [],
        graph_factory=lambda: _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_perfect),
        samples=_samples(),
    )
    assert code == 0


# ===========================================================================
# (b) ONE corrupted sample wrongly passes -> fp>0 and non-zero exit
# ===========================================================================
def _exec_decide_one_false_pass(name: str) -> Verdict:
    """Trust-2 layer that ALSO passes ``corrupt_1`` — a single false pass."""
    if name.startswith("gold") or name == "corrupt_1":
        return Verdict.PASS
    return Verdict.FAIL


def test_single_false_pass_fails_gate() -> None:
    graph = _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_one_false_pass)
    report = evaluate(graph, _samples())

    assert report.fp_rate > 0.0
    assert report.corrupted_passed == 1
    assert report.false_passes == ("corrupt_1",)
    assert report.passed is False


def test_single_false_pass_main_exits_nonzero() -> None:
    code = main(
        [],
        graph_factory=lambda: _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_one_false_pass),
        samples=_samples(),
    )
    assert code != 0


# ===========================================================================
# (c) a gold miss drops tp_rate below 0.99 -> non-zero exit
# ===========================================================================
def _exec_decide_one_gold_miss(name: str) -> Verdict:
    """Trust-2 layer that FAILS ``gold_1`` (a gold miss) and rejects all corrupted."""
    if name == "gold_1" or name.startswith("corrupt"):
        return Verdict.FAIL
    return Verdict.PASS


def test_gold_miss_fails_gate() -> None:
    graph = _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_one_gold_miss)
    report = evaluate(graph, _samples())

    assert report.fp_rate == 0.0  # FP=0 still holds...
    assert report.tp_rate < 0.99  # ...but the TP gate fails (2/3).
    assert report.gold_misses == ("gold_1",)
    assert report.passed is False


# ===========================================================================
# (d) determinism: two runs -> identical verdicts + identical rates (XCUT-04)
# ===========================================================================
def test_determinism_identical_runs() -> None:
    def build() -> AccuracyReport:
        graph = _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_perfect)
        return evaluate(graph, _samples())

    first = build()
    second = build()
    assert first.as_dict() == second.as_dict()
    assert first.tp_rate == second.tp_rate
    assert first.fp_rate == second.fp_rate
    assert first.false_passes == second.false_passes
    assert first.gold_misses == second.gold_misses


# ===========================================================================
# (e) weak precision/recall reported AND advisory — a weak pass never gates
# ===========================================================================
def _weak_decide_passes_a_corrupted(name: str) -> Verdict:
    """Weak (trust-1) layer that PASSES gold AND one corrupted — advisory noise."""
    if name.startswith("gold") or name == "corrupt_0":
        return Verdict.PASS
    return Verdict.FAIL


def test_weak_metrics_reported_and_advisory() -> None:
    # The weak layer passes a corrupted sample, but the trust-2 layer is perfect:
    # the gate must STILL PASS (fp_rate == 0), proving weak is advisory-only.
    graph = _make_graph(
        weak_decide=_weak_decide_passes_a_corrupted,
        executable_decide=_exec_decide_perfect,
    )
    report = evaluate(graph, _samples())

    assert report.weak is not None  # the weak metric is reported...
    assert 0.0 <= report.weak.precision <= 1.0
    assert 0.0 <= report.weak.recall <= 1.0
    # ...and it did NOT flip the gate: the weak pass on corrupt_0 is not an FP.
    assert report.fp_rate == 0.0
    assert report.passed is True
    # the advisory flag is present in the serialized view.
    assert report.as_dict()["weak"]["advisory"] is True


def test_weak_pass_alone_is_not_a_true_positive() -> None:
    # Weak passes everything, but the trust-2 layer fails every gold sample:
    # tp_rate must be 0 (a weak trust-1 pass is NOT a TP — structural FP=0 guard).
    def weak_all_pass(_name: str) -> Verdict:
        return Verdict.PASS

    def exec_all_fail(_name: str) -> Verdict:
        return Verdict.FAIL

    graph = _make_graph(weak_decide=weak_all_pass, executable_decide=exec_all_fail)
    report = evaluate(graph, _samples())

    assert report.tp_rate == 0.0
    assert report.fp_rate == 0.0  # weak passes are never counted as FPs either.
    assert report.passed is False


# ===========================================================================
# (g) fail-loud on a malformed (empty) labeled set
# ===========================================================================
def test_empty_gold_raises() -> None:
    spec = _spec()
    only_corrupted = [LabeledSample(name="c0", label="corrupted", candidate={"name": "c0"}, spec=spec)]
    graph = _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_perfect)
    try:
        evaluate(graph, only_corrupted)
    except EvalAccuracyError as exc:
        assert "gold" in str(exc)
    else:  # pragma: no cover - the raise is the contract
        raise AssertionError("expected EvalAccuracyError on an empty gold set")


# ===========================================================================
# (h) the executable harness wires check() to the dataset entry_point (F4)
# ===========================================================================
def test_build_executable_test_uses_entry_point_not_last_callable() -> None:
    # A HumanEval problem with helpers breaks the old "last callable in dir()" heuristic
    # (it picks a helper → gold false-FAILs / a mutated entry point false-PASSes). The
    # harness must wire check() to the dataset's entry_point (F4).
    module = _build_executable_test(
        check_body="def check(candidate):\n    assert candidate(21) == 42",
        entry_point="solve",
    )
    assert "getattr(_m, 'solve')" in module
    assert "dir(_m)" not in module  # NOT the buggy last-callable fallback


def test_build_executable_test_entry_point_runs_correct_function() -> None:
    # The entry_point 'solve' is NOT the alphabetically-last public callable; the buggy
    # dir()[-1] heuristic would target zzz_last and false-FAIL a correct solution. Real
    # subprocess is used because the F4 bug only manifests when the module actually runs.
    code = (
        "def solve(n):\n"      # entry point (alphabetically before zzz_last)
        "    return n * 2\n"
        "def zzz_last(n):\n"   # buggy dir()[-1] picks this
        "    return 999\n"
    )
    module = _build_executable_test(
        check_body="def check(candidate):\n    assert candidate(21) == 42",
        entry_point="solve",
    )
    result = ExecutableVerifier(SubprocessPytestRunner(timeout=10)).verify(
        {"code": code, "test": module}, _spec()
    )
    assert result.verdict is Verdict.PASS  # solve(21) == 42 is correct


# ===========================================================================
# (i) --jobs parallel scoring is order-preserving / deterministic (XCUT-04)
# ===========================================================================
def test_jobs_parallel_matches_serial() -> None:
    def run(jobs: int):
        graph = _make_graph(weak_decide=_inconclusive, executable_decide=_exec_decide_perfect)
        return evaluate(graph, _samples(), jobs=jobs).as_dict()

    assert run(1) == run(4)


if __name__ == "__main__":  # pragma: no cover - runnable-script entrypoint
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-x", "-q"]))
