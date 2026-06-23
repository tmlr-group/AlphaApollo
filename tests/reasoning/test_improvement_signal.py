"""Task-2 (03-07) GPU-free tests: the D-18b pairwise feedback-driven improvement
evaluator (``alphaapollo.eval.improvement``).

Asserts the load-bearing D-18b/D-18c invariants:

  - ``PairwiseJudge`` is an INJECTED seam (improved|same|worse): tests run GPU-free
    with a ``FakePairwiseJudge``; production binds a coding-agent/strong pairwise LLM
    (only exercised in the Task 3 real checkpoint).
  - ``objective_signals`` computes judge-FREE signals (trust_up / failing_tests_down /
    step_issues_down / distance_to_spec_shrank) from two ``RoundRecord``s.
  - ``round_improved`` combines the pairwise judge verdict AND the objective signals
    per the documented rule (the judge is advisory — one input, NOT the sole arbiter).
  - ``improvement_rate`` returns ``{improvement_rate, by_judge, by_objective,
    n_revise_rounds}`` over a multi-round multi-problem fixture and ``0.0``/0 on the
    zero-revise-transition edge.
  - ADVISORY-not-correctness (D-18c): a "less-wrong-but-still-wrong" pair can be
    ``improved == True`` while ``score_aime`` stays False — improvement_rate is
    orthogonal to correctness (FP≈0 stays the GT oracle's job).
  - the judge compares per-round OUTPUTS via ``store.get_blob(output_ref)`` (no model
    re-run).

GPU/vLLM-free: synthetic ``RoundRecord`` fixtures + a fake ``store`` + a fake judge.
``from __future__ import annotations`` first; flat ``test_*`` funcs.
"""

from __future__ import annotations

from typing import Any

import pytest

from alphaapollo.eval import (
    ImprovementError,
    NullPairwiseJudge,
    PairwiseJudge,
    improvement_rate,
    objective_signals,
    round_improved,
    score_aime,
)
from alphaapollo.reasoning.loop import LoopResult, RoundRecord
from alphaapollo.schema.enums import BranchStatus
from alphaapollo.schema.models import BranchState
from alphaapollo.schema.refs import ArtifactRef


# ===========================================================================
# Fakes
# ===========================================================================
class FakeStore:
    """A fake TrajectoryStore: maps an ArtifactRef.id -> recorded completion bytes.

    The ONLY output source the judge may read (asserts no model re-run, D-18b).
    Records every ``get_blob`` call so a test can assert the judge derefs outputs.
    """

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self._blobs = dict(blobs)
        self.gets: list[str] = []

    def get_blob(self, ref: ArtifactRef) -> bytes:
        self.gets.append(ref.id)
        return self._blobs[ref.id]


class FakePairwiseJudge:
    """A recorded pairwise judge: returns a scripted verdict per call (GPU-free)."""

    def __init__(self, verdicts: list[str]) -> None:
        self._verdicts = list(verdicts)
        self._index = 0
        self.calls: list[dict[str, str]] = []

    def judge(self, *, feedback: str, prev_output: str, next_output: str) -> str:
        self.calls.append(
            {"feedback": feedback, "prev_output": prev_output, "next_output": next_output}
        )
        verdict = self._verdicts[min(self._index, len(self._verdicts) - 1)]
        self._index += 1
        return verdict


def _ref(name: str) -> ArtifactRef:
    return ArtifactRef(id=name, hash="0" * 64)


def _round(
    *,
    idx: int,
    trust: int,
    repairable_failures: list[dict[str, Any]] | None = None,
    extracted: str | int | None = None,
    format_valid: bool = False,
    out: str = "r",
) -> RoundRecord:
    return RoundRecord(
        round_index=idx,
        trust_level=trust,
        repairable_failures=repairable_failures or [],
        extracted=extracted,
        format_valid=format_valid,
        output_ref=_ref(out),
    )


def _weak_fail(feedback: str = "step 2 wrong") -> dict[str, Any]:
    return {"layer": "weak", "details": {"weak_step_feedback": feedback, "wrong_step": 2}}


def _exec_fail(test: str = "test_x") -> dict[str, Any]:
    return {"layer": "executable", "details": {"failing_test": test, "message": "AssertionError"}}


def _loop_result(rounds: list[RoundRecord]) -> LoopResult:
    return LoopResult(
        branch=BranchState(branch_id="b", status=BranchStatus.FAILED),
        final_trust=rounds[-1].trust_level if rounds else 0,
        termination_reason="aime_converged",
        rounds=rounds,
    )


# ===========================================================================
# objective_signals — judge-free trajectory signals (D-18b-ii)
# ===========================================================================
def test_objective_signals_flags_trust_and_issue_drops():
    prev = _round(
        idx=0, trust=0,
        repairable_failures=[_weak_fail(), _weak_fail("step 3 wrong"), _exec_fail()],
        format_valid=False,
    )
    next_ = _round(
        idx=1, trust=1,
        repairable_failures=[_weak_fail()],  # one weak issue (down from 2), no exec fail
        format_valid=True,
    )
    sig = objective_signals(prev, next_)
    assert sig["trust_up"] is True  # 1 > 0
    assert sig["step_issues_down"] is True  # 2 weak -> 1 weak
    assert sig["failing_tests_down"] is True  # 1 exec -> 0 exec
    assert sig["distance_to_spec_shrank"] is True  # format became valid + fewer entries


def test_objective_signals_no_judge_call():
    """objective_signals is pure: it never touches a judge or a store."""
    prev = _round(idx=0, trust=0)
    next_ = _round(idx=1, trust=0)
    sig = objective_signals(prev, next_)  # no judge/store args at all
    assert sig["trust_up"] is False


# ===========================================================================
# round_improved — combine the pairwise judge + objective signals (D-18c)
# ===========================================================================
def test_round_improved_judge_worse_and_no_objective_is_not_improved():
    prev = _round(idx=0, trust=1, repairable_failures=[_weak_fail()], out="p", format_valid=True)
    next_ = _round(idx=1, trust=0, repairable_failures=[_weak_fail(), _weak_fail()], out="n", format_valid=False)
    store = FakeStore({"p": b"prev out", "n": b"next out"})
    judge = FakePairwiseJudge(["worse"])
    res = round_improved(prev, next_, judge=judge, feedback="fix step 2", store=store)
    assert res["improved"] is False
    assert res["judge_verdict"] == "worse"


def test_round_improved_judge_improved_is_improved():
    prev = _round(idx=0, trust=0, repairable_failures=[_weak_fail()], out="p")
    next_ = _round(idx=1, trust=0, repairable_failures=[_weak_fail()], out="n")
    store = FakeStore({"p": b"a", "n": b"b"})
    judge = FakePairwiseJudge(["improved"])
    res = round_improved(prev, next_, judge=judge, feedback="f", store=store)
    assert res["improved"] is True


def test_round_improved_objective_majority_improves_even_if_judge_same():
    """Objective majority improving → improved, even when the judge says 'same'."""
    prev = _round(
        idx=0, trust=0,
        repairable_failures=[_weak_fail(), _weak_fail("s3"), _exec_fail()],
        format_valid=False, out="p",
    )
    next_ = _round(idx=1, trust=2, repairable_failures=[], format_valid=True, out="n")
    store = FakeStore({"p": b"a", "n": b"b"})
    judge = FakePairwiseJudge(["same"])
    res = round_improved(prev, next_, judge=judge, feedback="f", store=store)
    assert res["improved"] is True  # objective majority improved
    assert res["judge_verdict"] == "same"


def test_round_improved_derefs_outputs_via_store_not_model():
    prev = _round(idx=0, trust=0, repairable_failures=[_weak_fail()], out="p")
    next_ = _round(idx=1, trust=0, repairable_failures=[_weak_fail()], out="n")
    store = FakeStore({"p": b"PREV-BYTES", "n": b"NEXT-BYTES"})
    judge = FakePairwiseJudge(["same"])
    round_improved(prev, next_, judge=judge, feedback="f", store=store)
    # The judge received the EXACT per-round outputs the store dereferenced.
    assert store.gets == ["p", "n"]
    assert judge.calls[0]["prev_output"] == "PREV-BYTES"
    assert judge.calls[0]["next_output"] == "NEXT-BYTES"


# ===========================================================================
# improvement_rate — aggregate over revise transitions (D-18b)
# ===========================================================================
def test_improvement_rate_fraction_and_breakdown():
    # problem A: 3 rounds -> 2 transitions (0->1 improved, 1->2 not)
    a = _loop_result([
        _round(idx=0, trust=0, repairable_failures=[_weak_fail()], out="a0"),
        _round(idx=1, trust=1, repairable_failures=[_weak_fail()], out="a1"),
        _round(idx=2, trust=1, repairable_failures=[_weak_fail()], out="a2"),
    ])
    # problem B: 2 rounds -> 1 transition (improved)
    b = _loop_result([
        _round(idx=0, trust=0, repairable_failures=[_weak_fail(), _weak_fail("s3")], out="b0"),
        _round(idx=1, trust=1, repairable_failures=[_weak_fail()], out="b1"),
    ])
    store = FakeStore({k: b"x" for k in ("a0", "a1", "a2", "b0", "b1")})
    # judge verdicts in transition order: A(0->1)=improved, A(1->2)=worse, B(0->1)=same
    judge = FakePairwiseJudge(["improved", "worse", "same"])
    res = improvement_rate([a, b], judge=judge, store=store)
    assert res["n_revise_rounds"] == 3
    # A(0->1): judge improved -> improved.
    # A(1->2): judge worse, trust flat, issues flat -> NOT improved.
    # B(0->1): judge same BUT objective (trust up + step issues down) majority -> improved.
    assert res["improvement_rate"] == pytest.approx(2 / 3)
    assert res["by_judge"] == pytest.approx(1 / 3)  # only A(0->1) judged 'improved'
    assert res["by_objective"] == pytest.approx(1 / 3)  # only B(0->1) objective majority


def test_improvement_rate_zero_revise_transitions_edge():
    """A problem solved/converged at round 0 (single round) -> 0.0 / n==0, not error."""
    solo = _loop_result([_round(idx=0, trust=2, format_valid=True, out="s0")])
    store = FakeStore({"s0": b"x"})
    res = improvement_rate([solo], judge=NullPairwiseJudge(), store=store)
    assert res["improvement_rate"] == 0.0
    assert res["n_revise_rounds"] == 0


# ===========================================================================
# ADVISORY-not-correctness (D-18c): improvement_rate is orthogonal to correctness
# ===========================================================================
def test_improvement_is_orthogonal_to_correctness():
    """A 'less wrong but still wrong' pair can be improved while score_aime is False."""
    prev = _round(idx=0, trust=0, repairable_failures=[_weak_fail(), _weak_fail("s3")], extracted=11, out="p")
    next_ = _round(idx=1, trust=1, repairable_failures=[_weak_fail()], extracted=42, format_valid=True, out="n")
    store = FakeStore({"p": b"a", "n": b"b"})
    judge = FakePairwiseJudge(["improved"])
    res = round_improved(prev, next_, judge=judge, feedback="f", store=store)
    assert res["improved"] is True  # got better given feedback
    # ...yet still WRONG by the GT oracle (gold=96): improvement never certifies correctness.
    assert score_aime(extracted=next_.extracted, gold=96) is False


# ===========================================================================
# NullPairwiseJudge + Protocol seam
# ===========================================================================
def test_null_pairwise_judge_always_same():
    judge = NullPairwiseJudge()
    assert judge.judge(feedback="f", prev_output="a", next_output="b") == "same"
    assert isinstance(judge, PairwiseJudge)  # runtime-checkable Protocol


def test_objective_only_via_null_judge():
    """With NullPairwiseJudge the improvement signal is objective-only and still works."""
    a = _loop_result([
        _round(idx=0, trust=0, repairable_failures=[_weak_fail(), _exec_fail()], out="a0"),
        _round(idx=1, trust=2, repairable_failures=[], format_valid=True, out="a1"),
    ])
    store = FakeStore({"a0": b"x", "a1": b"y"})
    res = improvement_rate([a], judge=NullPairwiseJudge(), store=store)
    # judge says 'same' but objective majority improved -> improved.
    assert res["improvement_rate"] == 1.0
    assert res["by_judge"] == 0.0
    assert res["by_objective"] == 1.0


# ===========================================================================
# F6 regression — improvement_rate over MULTIPLE problems + the shared-backend
# invariant. The fakes above use one in-memory dict keyed by ref.id, so they can
# NEVER express F6 (the operator-seam bug the real headline run surfaced): every
# problem's blobs live in the same dict. These tests use the REAL content-addressed
# ArtifactStore + TrajectoryStore, where each store reads from its OWN root, so a
# cross-problem deref against the wrong backend fails loud — exactly the bug.
# ===========================================================================
def _real_round(store, *, idx, trust, blob, repairable_failures=None, format_valid=False):
    """A RoundRecord whose output_ref resolves to REAL bytes written into ``store``."""
    ref = store.put_blob(blob, type_="completion", created_by="loop")
    return RoundRecord(
        round_index=idx,
        trust_level=trust,
        repairable_failures=repairable_failures if repairable_failures is not None else [_weak_fail()],
        extracted=None,
        format_valid=format_valid,
        output_ref=ref,
    )


def _two_real_problems(store_a, store_b):
    """Two 2-round problems whose blobs are written via ``store_a`` / ``store_b``."""
    a = _loop_result([
        _real_round(store_a, idx=0, trust=0, blob=b"A round0"),
        _real_round(store_a, idx=1, trust=1, blob=b"A round1"),
    ])
    b = _loop_result([
        _real_round(store_b, idx=0, trust=0, blob=b"B round0"),
        _real_round(store_b, idx=1, trust=1, blob=b"B round1"),
    ])
    return a, b


def test_improvement_rate_null_judge_does_not_require_blob_deref(tmp_path):
    """F6 regression (objective-only path): NullPairwiseJudge improvement_rate must NOT
    deref output blobs, so the pre-fix per-problem-backend wiring cannot make it fail loud.

    Before the source hardening, ``round_improved`` dereferenced both outputs
    unconditionally; with problem B's blob in a SEPARATE backend, the deref raised
    ``ValueError: No stored content ...``. The Task-3 real run uses NullPairwiseJudge
    (objective-only), so this is precisely the F6 failure mode. The judge-free objective
    signals (D-18b-ii) read only the RoundRecords, so the result is unchanged.
    """
    from alphaapollo.execution.artifact_store import ArtifactStore
    from alphaapollo.trajectory.store import TrajectoryStore

    art_a = ArtifactStore(tmp_path / "a_art")
    art_b = ArtifactStore(tmp_path / "b_art")  # SEPARATE backend (the pre-fix bug wiring)
    store_a = TrajectoryStore(jsonl_path=tmp_path / "a.jsonl", artifacts=art_a)
    store_b = TrajectoryStore(jsonl_path=tmp_path / "b.jsonl", artifacts=art_b)
    a, b = _two_real_problems(store_a, store_b)

    # deref store points at backend A only — it CANNOT resolve problem B's blobs.
    res = improvement_rate([a, b], judge=NullPairwiseJudge(), store=store_a)
    assert res["n_revise_rounds"] == 2  # one transition per problem, both resolved
    assert res["by_judge"] == 0.0  # null judge contributes nothing


def test_improvement_rate_real_judge_requires_one_shared_backend(tmp_path):
    """F6 regression (real-judge path): a REAL pairwise judge consults each round's output,
    so every problem's blob MUST be resolvable from the single ``store`` — i.e. ONE shared
    artifact backend across all problems (the gate fix). Per-problem backends fail loud.
    """
    from alphaapollo.execution.artifact_store import ArtifactStore
    from alphaapollo.trajectory.store import TrajectoryStore

    # --- per-problem backends -> the real judge's cross-problem deref fails loud (the bug)
    store_a = TrajectoryStore(jsonl_path=tmp_path / "a.jsonl", artifacts=ArtifactStore(tmp_path / "a_art"))
    store_b = TrajectoryStore(jsonl_path=tmp_path / "b.jsonl", artifacts=ArtifactStore(tmp_path / "b_art"))
    a, b = _two_real_problems(store_a, store_b)
    with pytest.raises(ValueError, match="No stored content"):
        improvement_rate([a, b], judge=FakePairwiseJudge(["same", "same"]), store=store_a)

    # --- ONE shared backend -> every round's blob resolves from the single deref store
    shared = ArtifactStore(tmp_path / "shared_art")
    s_a = TrajectoryStore(jsonl_path=tmp_path / "sa.jsonl", artifacts=shared)
    s_b = TrajectoryStore(jsonl_path=tmp_path / "sb.jsonl", artifacts=shared)
    a2, b2 = _two_real_problems(s_a, s_b)
    deref = TrajectoryStore(jsonl_path=tmp_path / "deref.jsonl", artifacts=shared)
    res = improvement_rate([a2, b2], judge=FakePairwiseJudge(["improved", "improved"]), store=deref)
    assert res["n_revise_rounds"] == 2
    assert res["by_judge"] == pytest.approx(1.0)  # both transitions judged 'improved'


def test_round_improved_invalid_verdict_raises_improvement_error():
    """The fail-loud guard: a judge returning an out-of-vocab verdict raises ImprovementError
    (previously imported but never exercised by any test)."""
    prev = _round(idx=0, trust=0, repairable_failures=[_weak_fail()], out="p")
    next_ = _round(idx=1, trust=0, repairable_failures=[_weak_fail()], out="n")
    store = FakeStore({"p": b"a", "n": b"b"})
    judge = FakePairwiseJudge(["definitely-better"])  # not in {improved, same, worse}
    with pytest.raises(ImprovementError, match="expected one of"):
        round_improved(prev, next_, judge=judge, feedback="f", store=store)
