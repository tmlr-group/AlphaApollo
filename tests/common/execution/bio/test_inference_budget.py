"""Reservation, failure charging, and feasible STATE allocation limits."""

import pytest

from alphaapollo.common.execution.bio.inference_budget import (
    AdaptiveVCBudget,
    AdaptiveVCBudgetLedger,
)


def _ledger(tmp_path, *, total: int = 32, per_candidate: int = 16):
    budget = AdaptiveVCBudget(
        total_candidate_cells=total,
        max_state_calls=3,
        max_cells_per_candidate=per_candidate,
        seed_schedule=(42, 43, 44),
    )
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json",
        budget=budget,
        candidates=("G1", "G2"),
        cells_per_candidate=8,
    )
    ledger.initialize()
    return ledger


def test_ledger_accumulates_seeded_effect_evidence_and_cells(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    first = ledger.reserve("scout", ("G1", "G2"))
    ledger.complete(
        "scout",
        effects={"G1": 1.0, "G2": 3.0},
        predicted_cells_artifact_id="matrix-1",
        evidence_artifact_id="evidence-1",
        elapsed_ms=10,
    )
    second = ledger.reserve("focused", ("G1",))
    snapshot = ledger.complete(
        "focused",
        effects={"G1": 3.0},
        predicted_cells_artifact_id="matrix-2",
        evidence_artifact_id="evidence-2",
        elapsed_ms=20,
    )

    assert (first["seed"], second["seed"]) == (42, 43)
    assert snapshot["evidence"]["G1"] == {
        "effect_mean": 2.0,
        "effect_std": 1.0,
        "observations": 2,
        "sampled_cells": 16,
    }
    assert snapshot["budget"]["used_candidate_cells"] == 24
    assert snapshot["budget"]["remaining_candidate_cells"] == 8


def test_ledger_charges_failed_calls_and_blocks_budget_overrun(tmp_path) -> None:
    ledger = _ledger(tmp_path, total=24, per_candidate=8)
    ledger.reserve("scout", ("G1", "G2"))
    ledger.fail("scout")

    with pytest.raises(RuntimeError, match="per-candidate"):
        ledger.reserve("retry", ("G1",))
    assert ledger.snapshot()["budget"]["used_candidate_cells"] == 16


def test_budget_requires_one_unique_seed_per_call() -> None:
    with pytest.raises(ValueError, match="unique"):
        AdaptiveVCBudget(
            total_candidate_cells=16,
            max_state_calls=2,
            max_cells_per_candidate=8,
            seed_schedule=(42, 42),
        )


@pytest.mark.parametrize(
    "total,cap,max_calls,expected",
    [(40, 16, 3, 2), (23, 16, 3, 0), (40, 15, 3, 0), (40, 16, 1, 0)],
)
def test_snapshot_reports_affordable_batches_after_charged_scout(
    tmp_path, total, cap, max_calls, expected
):
    budget = AdaptiveVCBudget(total, max_calls, cap, tuple(range(max_calls)), call_policy="up_to")
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json", budget=budget, candidates=("G1", "G2"), cells_per_candidate=8
    )
    ledger.initialize()
    ledger.reserve("scout", ("G1", "G2"))
    ledger.fail("scout")  # Failed/reserved work consumes capacity even without an observation.
    visible = ledger.snapshot()["budget"]
    assert visible["remaining_cells_by_candidate"] == {"G1": cap - 8, "G2": cap - 8}
    assert visible["eligible_candidate_ids"] == (["G1", "G2"] if cap >= 16 else [])
    assert visible["max_candidates_next_call"] == expected
    if expected:
        ledger.reserve("followup", ("G1", "G2")[:expected])
    else:
        with pytest.raises(RuntimeError, match="budget.*exhausted"):
            ledger.reserve("followup", ("G1",))


def test_exact_policy_cannot_pool_unusable_per_candidate_cell_remainders():
    with pytest.raises(ValueError, match="per-candidate caps"):
        AdaptiveVCBudget(100, 2, 15, (42, 43)).validate_episode(
            candidates=("G1", "G2"), cells_per_candidate=8, state_rounds=2
        )


def test_up_to_needs_only_scout_capacity_but_enforces_cell_budget(tmp_path):
    budget = AdaptiveVCBudget(16, 3, 8, (42, 43, 44), call_policy="up_to")
    budget.validate_episode(candidates=("G1", "G2"), cells_per_candidate=8, state_rounds=3)
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json", budget=budget, candidates=("G1", "G2"), cells_per_candidate=8
    )
    ledger.initialize()
    ledger.reserve("scout", ("G1", "G2"))
    ledger.complete(
        "scout",
        effects={"G1": -1.0, "G2": 0.1},
        predicted_cells_artifact_id="matrix",
        evidence_artifact_id="evidence",
        elapsed_ms=1,
    )
    assert ledger.validate_completion()["budget"]["remaining_state_calls"] == 2
    with pytest.raises(RuntimeError, match="candidate-cell budget"):
        ledger.reserve("extra", ("G2",))
    assert ledger.snapshot()["budget"]["used_state_calls"] == 1
    with pytest.raises(ValueError, match="scout plus one batch"):
        AdaptiveVCBudget(16, 3, 8, (42, 43, 44)).validate_episode(
            candidates=("G1", "G2"), cells_per_candidate=8, state_rounds=3
        )
