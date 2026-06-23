"""Task-1 (03-07) GPU-free tests: committed HEADLINE.json ledger + the STATISTICAL
XCUT-06 non-regression gate (D-18a) + the eval-layer GT oracle (D-16) +
the ``</think>``-robust AIME solve-rate harness (D-19b).

This asserts the load-bearing TRACK-01 invariants of ``alphaapollo.eval.headline``:

  - ``score_aime`` is the ONLY place ground truth is read for a correctness decision
    (D-16): an exact match of the model's EXTRACTED answer against the AIME gold.
  - ``run_aime_harness`` computes ``solve_rate`` FROM ``score_aime`` (the GT oracle),
    NOT off the verifier verdict — a format-valid-but-WRONG package raises ``fp_rate``
    and does NOT count toward ``solve_rate`` (D-16).
  - The extracted answer is pulled by the per-benchmark ``</think>``-robust
    ``AimeBoxedStrategy`` (D-19b): a ``\\boxed{}`` only inside a ``<think>`` block is
    NEVER scored.
  - ``append_row`` round-trips the committed ledger and REJECTS a row missing the
    new required ``improvement_rate`` key (D-18b) or carrying a bad/extra key.
  - ``check_non_regression`` is the STATISTICAL gate (D-18a): a within-noise 1/30
    wobble does NOT raise, a statistically significant drop DOES — it is NOT a strict
    point ``current >= previous`` gate.

GPU/vLLM-free: a recorded/fake loop + a fake verifier report, no model, no Docker.
``from __future__ import annotations`` first; flat ``test_*`` funcs.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from alphaapollo.eval import (
    HeadlineError,
    HeadlineRegressionError,
    append_row,
    check_non_regression,
    run_aime_harness,
    score_aime,
)
from alphaapollo.reasoning.loop import AimeBoxedStrategy, LoopResult, RoundRecord
from alphaapollo.schema.enums import BranchStatus
from alphaapollo.schema.models import BranchState
from alphaapollo.schema.refs import ArtifactRef


# ===========================================================================
# Fixtures: a fake LoopResult and a fake verifier-format-valid signal
# ===========================================================================
def _ref(name: str) -> ArtifactRef:
    """A minimal valid ArtifactRef (the harness only stores it, never derefs here)."""
    return ArtifactRef(id=name, hash="0" * 64)


def _branch(status: BranchStatus = BranchStatus.FAILED) -> BranchState:
    return BranchState(branch_id="b0", status=status)


def _round(
    *,
    idx: int,
    completion_extracted: str | int | None,
    format_valid: bool,
    trust: int = 0,
) -> RoundRecord:
    return RoundRecord(
        round_index=idx,
        trust_level=trust,
        repairable_failures=[],
        extracted=completion_extracted,
        format_valid=format_valid,
        output_ref=_ref(f"r{idx}"),
    )


def _loop_result(rounds: list[RoundRecord], *, reason: str = "aime_converged") -> LoopResult:
    return LoopResult(
        branch=_branch(),
        final_trust=rounds[-1].trust_level if rounds else 0,
        termination_reason=reason,
        rounds=rounds,
    )


# ===========================================================================
# score_aime — the eval-layer GT oracle (D-16)
# ===========================================================================
def test_score_aime_exact_match_correct_and_wrong():
    assert score_aime(extracted=96, gold=96) is True
    assert score_aime(extracted="96", gold=96) is True  # string-int coercion
    assert score_aime(extracted=42, gold=96) is False
    assert score_aime(extracted=None, gold=96) is False  # no answer -> not solved


# ===========================================================================
# </think>-robust extraction (D-19b)
# ===========================================================================
def test_extract_strategy_is_think_robust():
    """The boxed answer is pulled from AFTER </think>, never from inside <think>."""
    strategy = AimeBoxedStrategy()
    extracted, fmt = strategy.extract_and_validate("<think>maybe 42</think>\n\\boxed{96}")
    assert extracted == 96  # NOT 42 (the think-block scratch value)
    assert fmt is True
    # And the oracle scores against 96, not 42.
    assert score_aime(extracted=extracted, gold=96) is True
    assert score_aime(extracted=extracted, gold=42) is False


def test_harness_extracts_through_strategy_not_naive_regex():
    """run_aime_harness obtains the answer ONLY via the </think>-robust strategy."""
    completion = "<think>maybe 42</think>\n\\boxed{96}"
    problems = [_FakeProblem(gold=96)]

    def build_loop(problem):  # noqa: ARG001
        rounds = [_round(idx=0, completion_extracted=None, format_valid=False)]
        # The harness must re-extract from the raw completion through the strategy,
        # so we stash the raw completion on the round for the strategy to read.
        rounds[0] = _RawRound(idx=0, completion=completion)
        return _loop_result(rounds)

    result = run_aime_harness(
        build_loop=build_loop,
        problems=problems,
        gold_of=lambda p: p.gold,
        extract_strategy=AimeBoxedStrategy(),
        completion_of=lambda r: getattr(r, "completion", ""),
    )
    # Scored against 96 (correct) — NOT 42 from the think block.
    assert result["solve_rate"] == 1.0


# ===========================================================================
# append_row — committed ledger round-trip + schema validation (D-10/D-18b)
# ===========================================================================
def _valid_row(**overrides: Any) -> dict[str, Any]:
    row = {
        "phase": "03",
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "slice": "aime2024",
        "B": "4x4096",
        "solve_rate": 0.47,
        "pass@1_baseline": 0.40,
        "fp_rate": 0.0,
        "improvement_rate": 0.55,
        "date": "2026-06-19",
        "trajectory_refs": {"per_problem_solve": [True, False]},
    }
    row.update(overrides)
    return row


def test_append_row_round_trips(tmp_path: pathlib.Path):
    ledger = tmp_path / "HEADLINE.json"
    ledger.write_text(json.dumps({"rows": []}), encoding="utf-8")
    append_row(_valid_row(), ledger_path=ledger)
    data = json.loads(ledger.read_text(encoding="utf-8"))
    assert len(data["rows"]) == 1
    assert data["rows"][0]["improvement_rate"] == 0.55
    assert data["rows"][0]["model_id"] == "Qwen/Qwen3-4B-Instruct-2507"


def test_append_row_rejects_missing_improvement_rate(tmp_path: pathlib.Path):
    ledger = tmp_path / "HEADLINE.json"
    ledger.write_text(json.dumps({"rows": []}), encoding="utf-8")
    bad = _valid_row()
    del bad["improvement_rate"]  # the new REQUIRED key (D-18b)
    with pytest.raises(HeadlineError):
        append_row(bad, ledger_path=ledger)


def test_append_row_rejects_extra_key(tmp_path: pathlib.Path):
    ledger = tmp_path / "HEADLINE.json"
    ledger.write_text(json.dumps({"rows": []}), encoding="utf-8")
    with pytest.raises(HeadlineError):
        append_row(_valid_row(bogus="x"), ledger_path=ledger)


# ===========================================================================
# check_non_regression — the STATISTICAL gate (D-18a), NOT strict point
# ===========================================================================
def _vec(n_true: int, n_total: int = 30) -> list[bool]:
    return [True] * n_true + [False] * (n_total - n_true)


def _write_two_phase_ledger(
    ledger: pathlib.Path, prev_vec: list[bool], cur_vec: list[bool]
) -> None:
    rows = [
        _valid_row(
            phase="02",
            solve_rate=sum(prev_vec) / len(prev_vec),
            trajectory_refs={"per_problem_solve": prev_vec},
        ),
        _valid_row(
            phase="03",
            solve_rate=sum(cur_vec) / len(cur_vec),
            trajectory_refs={"per_problem_solve": cur_vec},
        ),
    ]
    ledger.write_text(json.dumps({"rows": rows}), encoding="utf-8")


def test_check_non_regression_passes_within_noise_wobble(tmp_path: pathlib.Path):
    """A single problem flipping (14/30 -> 13/30) is within noise — must NOT raise."""
    ledger = tmp_path / "HEADLINE.json"
    prev = _vec(14)
    cur = list(prev)
    cur[0] = False  # one problem flipped: 14 -> 13
    _write_two_phase_ledger(ledger, prev, cur)
    assert check_non_regression(slice="aime2024", ledger_path=ledger) is True


def test_check_non_regression_raises_on_significant_drop(tmp_path: pathlib.Path):
    """A clearly significant drop (25/30 -> 5/30) MUST raise HeadlineRegressionError."""
    ledger = tmp_path / "HEADLINE.json"
    _write_two_phase_ledger(ledger, _vec(25), _vec(5))
    with pytest.raises(HeadlineRegressionError):
        check_non_regression(slice="aime2024", ledger_path=ledger)


def test_check_non_regression_is_not_strict_point(tmp_path: pathlib.Path):
    """NOT a strict current>=previous: a tiny within-noise dip passes (would FAIL a
    strict point gate, since current < previous)."""
    ledger = tmp_path / "HEADLINE.json"
    prev = _vec(15)
    cur = list(prev)
    cur[0] = False  # 15 -> 14, current < previous, but within noise
    _write_two_phase_ledger(ledger, prev, cur)
    # A strict current>=previous would raise here; the statistical gate must not.
    assert check_non_regression(slice="aime2024", ledger_path=ledger) is True


def test_check_non_regression_first_row_establishes_floor(tmp_path: pathlib.Path):
    """A single tracked row (no prior phase) trivially passes (establishes the floor)."""
    ledger = tmp_path / "HEADLINE.json"
    ledger.write_text(
        json.dumps(
            {"rows": [_valid_row(phase="03", trajectory_refs={"per_problem_solve": _vec(14)})]}
        ),
        encoding="utf-8",
    )
    assert check_non_regression(slice="aime2024", ledger_path=ledger) is True


# ===========================================================================
# run_aime_harness — solve_rate provenance is the GT oracle, NOT the verifier (D-16)
# ===========================================================================
class _FakeProblem:
    """A minimal AIME problem carrying its gold (read ONLY by the eval oracle)."""

    def __init__(self, *, gold: int) -> None:
        self.gold = gold


class _RawRound(RoundRecord):
    """A RoundRecord that also carries the raw completion (for strategy re-extract)."""

    def __init__(self, *, idx: int, completion: str) -> None:
        super().__init__(
            round_index=idx,
            trust_level=0,
            repairable_failures=[],
            extracted=None,
            format_valid=False,
            output_ref=_ref(f"r{idx}"),
        )
        self.completion = completion


def test_harness_solve_rate_from_oracle_not_verifier(tmp_path: pathlib.Path):  # noqa: ARG001
    """A package the verifier marked format-valid but whose EXTRACTED answer is WRONG
    must NOT count toward solve_rate AND must raise fp_rate (D-16)."""
    # problem 0: extracted 96, gold 96 -> correct
    # problem 1: extracted 42 (format-valid!), gold 96 -> WRONG -> fp, not a solve
    problems = [_FakeProblem(gold=96), _FakeProblem(gold=96)]
    extracteds = {id(problems[0]): 96, id(problems[1]): 42}

    def build_loop(problem):
        ext = extracteds[id(problem)]
        # Both are format-valid per the verifier (verifier_verified=True), but only
        # problem 0 is actually correct by the GT oracle.
        rounds = [_round(idx=0, completion_extracted=ext, format_valid=True, trust=1)]
        return _loop_result(rounds)

    result = run_aime_harness(
        build_loop=build_loop,
        problems=problems,
        gold_of=lambda p: p.gold,
        verifier_verified_of=lambda r: r.rounds[-1].format_valid,
    )
    assert result["solve_rate"] == 0.5  # only problem 0 (oracle), NOT both
    assert result["fp_rate"] == 0.5  # problem 1: format-valid but wrong
    assert result["per_problem_solve"] == [True, False]


def test_harness_revise_beats_pass_at_1_with_zero_fp():
    """A round-0-fail -> revise-pass fixture: solve_rate > pass@1_baseline, fp_rate==0."""
    problem = _FakeProblem(gold=96)

    def build_loop(p):  # noqa: ARG001
        rounds = [
            _round(idx=0, completion_extracted=42, format_valid=True, trust=0),  # wrong @ round 0
            _round(idx=1, completion_extracted=96, format_valid=True, trust=1),  # correct after revise
        ]
        return _loop_result(rounds)

    result = run_aime_harness(
        build_loop=build_loop,
        problems=[problem],
        gold_of=lambda p: p.gold,
        verifier_verified_of=lambda r: r.rounds[-1].format_valid,
    )
    assert result["solve_rate"] == 1.0  # correct after revise (final round)
    assert result["pass@1_baseline"] == 0.0  # round-0 greedy was wrong
    assert result["solve_rate"] > result["pass@1_baseline"]
    assert result["fp_rate"] == 0.0  # final answer is actually correct
    assert result["per_problem_solve"] == [True]


def test_harness_extract_strategy_is_injectable():
    """The AIME extract is driven by an injectable per-benchmark strategy (D-16 seam)."""
    captured: dict[str, int] = {"calls": 0}

    class _CountingStrategy:
        def extract_and_validate(self, completion: str):
            captured["calls"] += 1
            return AimeBoxedStrategy().extract_and_validate(completion)

    def build_loop(p):  # noqa: ARG001
        return _loop_result([_RawRound(idx=0, completion="\\boxed{96}")])

    result = run_aime_harness(
        build_loop=build_loop,
        problems=[_FakeProblem(gold=96)],
        gold_of=lambda p: p.gold,
        extract_strategy=_CountingStrategy(),
        completion_of=lambda r: getattr(r, "completion", ""),
    )
    assert captured["calls"] >= 1  # the injected strategy was used, not a naive regex
    assert result["solve_rate"] == 1.0
