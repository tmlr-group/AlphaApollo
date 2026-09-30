"""Budget contracts for adaptive STATE evidence acquisition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from alphaapollo.common.execution import ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio.evolution import RankingStrategy, RevisionEvaluation
from alphaapollo.common.execution.tools.bio import PREDICTED_CELLS_ARTIFACT_TYPE, StatePrediction
from alphaapollo.common.grader.bio import load_packaged_bio_grading_config
from alphaapollo.data_preprocess.bio import PreparedGeneDiscovery
from examples.bio._adaptive_vc import predictor as adaptive_vc
from examples.bio._gene_discovery import run as gene_discovery
from examples.bio._gene_discovery.run import _adaptive_round_records
from examples.bio.adaptive_vc import (
    AdaptiveVCBudget,
    AdaptiveVCBudgetLedger,
    create_adaptive_state_executor,
)
from examples.bio.agent import AgentProposalTrace, AgentToolEvidence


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


def test_packaged_budget_leaves_room_for_agent_selected_state(tmp_path):
    import yaml

    config = yaml.safe_load(Path("examples/bio/configs/gene_discovery.yaml").read_text())
    raw = config["inference_budget"]
    budget = AdaptiveVCBudget(**{**raw, "seed_schedule": tuple(raw["seed_schedule"])})
    quantum = config["inputs"]["cells_per_perturbation"]
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json",
        budget=budget,
        candidates=("G1", "G2"),
        cells_per_candidate=quantum,
    )
    ledger.initialize()
    ledger.reserve("scout", ("G1", "G2"))
    assert ledger.snapshot()["budget"]["max_candidates_next_call"] == 2
    ledger.reserve("agent", ("G2",))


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


@pytest.mark.parametrize("call_policy", ["exact", "up_to"])
@pytest.mark.parametrize("target_scoring", [False, True])
def test_adaptive_executor_charges_the_real_state_predictor_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_scoring: bool, call_policy: str
) -> None:
    store_path = tmp_path / "artifacts"
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    basal.write_bytes(b"basal")
    candidates.write_text("perturbation\tnum_cells\nG1\t8\nG2\t8\n", encoding="utf-8")
    budget = AdaptiveVCBudget(32, 2, 16, (42, 43), call_policy=call_policy)
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json",
        budget=budget,
        candidates=("G1", "G2"),
        cells_per_candidate=8,
    )
    ledger.initialize()

    class FakeSandboxedVCPredictor:
        def __init__(self, *, artifact_store, basal_path, seed, **_):
            self._store = artifact_store
            self._seed = seed
            self.basal_artifact = self._store.ref(
                self._store.put_file(
                    basal_path,
                    type_="application/x-anndata+h5ad",
                    created_by="test",
                )
            )

        def __call__(self, *, candidate_ids, **_):
            matrix = self._store.ref(
                self._store.put(
                    b"matrix",
                    type_=PREDICTED_CELLS_ARTIFACT_TYPE,
                    created_by="test",
                )
            )
            evidence = self._store.ref(
                self._store.put(b"{}", type_="application/json", created_by="test")
            )
            digest = f"sha256:{'a' * 64}"
            return StatePrediction(
                data={"effects": {gene: float(self._seed) for gene in candidate_ids}},
                predicted_cells=matrix,
                sandbox_receipt={
                    "image_digest": digest,
                    "policy_digest": digest,
                    "request_digest": digest,
                    "output_digest": digest,
                    "exit_code": 0,
                    "timed_out": False,
                    "duration_ms": 7,
                    "cost_usd": None,
                    "cost_unavailable": True,
                },
                sandbox_evidence_artifact=evidence,
            )

    monkeypatch.setattr(adaptive_vc, "SandboxedVCPredictor", FakeSandboxedVCPredictor)
    binding = (
        Path(__file__).resolve().parents[3]
        / "alphaapollo/configs/bio/state/models/state-fewshot-k562.yaml"
    )
    target_mapping = None
    if target_scoring:
        from alphaapollo.data_preprocess.bio import target_scoring as scoring

        axis = adaptive_vc.load_state_public_mapping(
            adaptive_vc.load_state_model_binding(binding).model_spec
        ).gene_axis
        target_mapping = {
            "schema_version": 2,
            "feature_ids": list(axis),
            "coefficients": [1.0] * len(axis),
            "intercept": 0.0,
            "phenotype": "target",
            "checkpoint_sha256": adaptive_vc.load_state_model_binding(binding).checkpoint_sha256,
        }
        target_mapping["digest"] = hashlib.sha256(
            json.dumps(
                target_mapping, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        monkeypatch.setattr(
            scoring, "score_matrix", lambda *args, **kwargs: {"G1": -3.0, "G2": 1.0}
        )
    executor = create_adaptive_state_executor(
        {
            "target_mapping": target_mapping,
            "candidates": ["G1", "G2"],
            "basal_path": str(basal),
            "candidate_tsv": str(candidates),
            "binding_path": str(binding),
            "gpu": "6",
            "cells_per_candidate": 8,
            "artifact_store": str(store_path),
            "budget_ledger": str(ledger.path),
            "budget": {
                "total_candidate_cells": 32,
                "max_state_calls": 2,
                "max_cells_per_candidate": 16,
                "seed_schedule": [42, 43],
                "call_policy": call_policy,
            },
        }
    )
    response = executor.execute(
        ToolRequest(
            call_id="scout",
            tool_id="state_predict",
            arguments={"candidate_ids": ["G1", "G2"]},
        ),
        ExecutionContext(session_id="test"),
    )

    assert response.exit_code == 0, response.stderr
    result = json.loads(response.stdout)["result"]
    assert result["allocation"] == {
        "call_index": 0,
        "seed": 42,
        "cells_per_candidate": 8,
        "candidate_cells": 16,
    }
    assert ledger.snapshot()["calls"][0]["status"] == "completed"
    expected_effects = {"G1": -3.0, "G2": 1.0} if target_scoring else {"G1": 42.0, "G2": 42.0}
    assert ledger.snapshot()["calls"][0]["effects"] == expected_effects
    assert result["cumulative_evidence"] == ledger.snapshot()["evidence"]
    executor.execute(
        ToolRequest(
            call_id="second", tool_id="state_predict", arguments={"candidate_ids": ["G1", "G2"]}
        ),
        ExecutionContext(session_id="test"),
    )
    before = ledger.snapshot()
    refused = executor.execute(
        ToolRequest(
            call_id="over-budget", tool_id="state_predict", arguments={"candidate_ids": ["G1"]}
        ),
        ExecutionContext(session_id="test"),
    )
    assert refused.exit_code == 2
    assert json.loads(refused.stderr)["error"]["code"] == "state_budget_exceeded"
    assert ledger.snapshot() == before
    if target_scoring:
        assert result["global_abs_effects"] == {"G1": 42.0, "G2": 42.0}
        assert result["score_direction"] == "higher_is_better"


def test_adaptive_rounds_withhold_metrics_until_the_final_ranking() -> None:
    seed = RankingStrategy(strategy_id="seed", ranking=("G1", "G2"), revision=0)
    final = RankingStrategy(
        strategy_id="final",
        ranking=("G2", "G1"),
        parent_id="seed",
        revision=1,
        state_evidence_refs=("evidence",),
    )
    evaluation = RevisionEvaluation(
        recall_at_budget=1.0,
        recall_at_fdr=0.5,
        cost=1.0,
        ranking_ref="ranking",
        state_evidence_refs=("evidence",),
        sandboxed=True,
    )

    records = _adaptive_round_records((seed, final), (), evaluation)

    assert records[0]["metrics"] == {}
    assert records[0]["reason"] == "evaluation withheld"
    assert records[1]["metrics"] == {
        "recall_at_budget": 1.0,
        "recall_at_fdr": 0.5,
    }


@pytest.mark.parametrize(
    "state_rounds,completion", [(1, "complete"), (3, "complete"), (3, "early"), (3, "failed")]
)
@pytest.mark.parametrize("call_policy", ["exact", "up_to"])
def test_adaptive_harness_evaluates_scout_and_final_in_one_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state_rounds: int,
    completion: str,
    call_policy: str,
) -> None:
    state_output = tmp_path / "state.h5ad"
    state_output.write_bytes(b"state")
    prepared = PreparedGeneDiscovery(
        candidates=("G1", "G2"),
        effects={"G1": 0.1, "G2": 0.9},
        labels={"G1": False, "G2": True},
        checkpoint_sha256="a" * 64,
        state_image_reference="localhost/state@sha256:" + "b" * 64,
        state_image_digest="sha256:" + "b" * 64,
        state_output_sha256=hashlib.sha256(b"state").hexdigest(),
        train_count=0,
        calibration_r2=0.0,
        state_output=state_output,
    )
    budget = AdaptiveVCBudget(
        64, state_rounds, 32, tuple(range(42, 42 + state_rounds)), call_policy=call_policy
    )
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json",
        budget=budget,
        candidates=prepared.candidates,
        cells_per_candidate=8,
    )
    ledger.initialize()
    ledger.reserve("scout", prepared.candidates)
    ledger.complete(
        "scout",
        effects=prepared.effects,
        predicted_cells_artifact_id="matrix-scout",
        evidence_artifact_id="evidence-scout",
        elapsed_ms=1,
    )

    class FakeProposer:
        def __init__(self, _runtime, *, trace_sink, proposal_top_k, task_context, **_):
            assert proposal_top_k == 1  # ceil(2 * 0.05), not a hard-coded top ten.
            assert task_context["state_call_policy"] == call_policy
            assert task_context["state_execution_mode"] == "fresh_inference"
            self._trace_sink = trace_sink

        def __call__(self, context):
            for index in range(1, state_rounds if completion != "early" else 1):
                ledger.reserve(f"agent:{index}", ("G2",))
                if completion == "failed":
                    ledger.fail(f"agent:{index}")
                    continue
                ledger.complete(
                    f"agent:{index}",
                    effects={"G2": 1.1},
                    predicted_cells_artifact_id=f"matrix-{index}",
                    evidence_artifact_id=f"evidence-{index}",
                    elapsed_ms=2,
                )
            strategy = RankingStrategy(
                strategy_id="adaptive-final",
                ranking=("G2", "G1"),
                parent_id=context.accepted_head.strategy_id,
                revision=1,
                state_evidence_refs=("evidence-scout", "evidence-agent"),
            )
            self._trace_sink(
                AgentProposalTrace(
                    task_id="agent-task",
                    strategy_id=strategy.strategy_id,
                    rationale="G2 retains the lead.",
                    tool_evidence=tuple(
                        AgentToolEvidence(str(i), "artifact_get", {}, "analysis") for i in range(20)
                    )
                    + tuple(
                        AgentToolEvidence(
                            str(i), "state_predict", {"candidate_ids": ["G2"]}, "result"
                        )
                        for i in range(1, state_rounds if completion != "early" else 1)
                    ),
                    termination_reason="final",
                )
            )
            return strategy

    calls = []

    def evaluator(request):
        calls.append(request)
        assert set(request["submissions"]) == {
            "vc_scout",
            "agent_adaptive",
            "state_accumulated_auto",
        }
        return {
            "schema_version": 1,
            "aggregates": {
                "state_accumulated_auto": {"recall_at_budget": 0.0, "recall_at_fdr": 0.0},
                "vc_scout": {"recall_at_budget": 0.0, "recall_at_fdr": 0.0},
                "agent_adaptive": {"recall_at_budget": 1.0, "recall_at_fdr": 1.0},
            },
        }

    monkeypatch.setattr(gene_discovery, "ExternalAgentRankingProposer", FakeProposer)

    def execute():
        return gene_discovery._run_adaptive_prepared_demo(
            prepared,
            run_dir=tmp_path / "run",
            runtime=object(),
            evaluator=evaluator,
            ledger=ledger,
            rounds=state_rounds,
            model="test-model",
            thinking="high",
            grading=load_packaged_bio_grading_config(),
            config_digest="config",
        )

    if completion == "failed" or (completion == "early" and call_policy == "exact"):
        with pytest.raises(RuntimeError, match="STATE forward rounds did not complete"):
            execute()
        assert calls == []
        return
    payload = execute()
    assert len(calls) == 1
    assert payload["comparison"]["delta"]["recall_at_budget"] == 1.0
    assert payload["provenance"]["evaluation_calls_during_episode"] == 0
    assert payload["provenance"]["final_evaluation_calls"] == 1

    completed = 1 if completion == "early" else state_rounds
    assert payload["runtime"]["state_rounds_completed"] == completed
    assert payload["runtime"]["state_call_policy"] == call_policy
    assert payload["runtime"]["stopped_before_call_limit"] == (completed < state_rounds)
    assert payload["runtime"]["agent_sessions"] == 1
