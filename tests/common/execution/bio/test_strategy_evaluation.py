"""Bio scientific strategy execution tests."""

from __future__ import annotations

import json
from collections import deque
from typing import Any

import pytest

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.bio.evolution import RankingStrategy, StateEvolutionRunner
from alphaapollo.common.execution.bio.strategy_evaluation import (
    ScientificToolExecutionError,
    StateScientificToolClient,
)
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)


class StateBackend:
    def __init__(self, predicted_cells: ArtifactRef) -> None:
        self.rankings: list[tuple[str, ...]] = []
        self.predicted_cells = predicted_cells

    def __call__(self, **kwargs: Any) -> StatePrediction:
        candidates = kwargs["candidate_ids"]
        self.rankings.append(candidates)
        return StatePrediction(
            data={
                "effects": {candidate: index + 0.5 for index, candidate in enumerate(candidates)}
            },
            predicted_cells=self.predicted_cells,
        )


class ValidationSandbox:
    def __init__(self, metrics: dict[tuple[str, ...], tuple[float, float]]) -> None:
        self.metrics = metrics
        self.rankings: list[tuple[str, ...]] = []

    def __call__(self, *, ranking: tuple[str, ...]) -> dict[str, Any]:
        self.rankings.append(ranking)
        budget, fdr = self.metrics[ranking]
        return {
            "recall_at_budget": budget,
            "recall_at_fdr": fdr,
            "evaluation_receipt_digest": f"receipt-{len(self.rankings)}",
            "sandboxed": True,
            "labels": {"must": "not escape"},
        }


def setup_client(tmp_path, metrics, *, state_backend=None):
    store = ArtifactStore(tmp_path / "artifacts")
    basal = store.put(b'{"cells":[[0.0,1.0]]}', type_="application/json", created_by="test")
    predicted_cells = store.ref(
        store.put(
            b"constructed-h5ad-fixture",
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    state = state_backend or StateBackend(predicted_cells)
    validator = ValidationSandbox(metrics)
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=state,
        benchmark_validator=validator,
        state_revision="state@frozen",
        benchmark_revision="benchmark@frozen",
        frozen_candidate_ids=("a", "b", "c"),
        granted_artifacts=(store.ref(basal),),
    )
    client = StateScientificToolClient(
        executor=executor,
        artifact_store=store,
        basal_artifact_id=basal.id,
        candidate_ids=("a", "b", "c"),
        session_id="run-1",
    )
    return store, state, validator, client


def artifact_json(store: ArtifactStore, digest: str):
    return json.loads(store.get(ArtifactRef(id=digest, hash=digest)))


def test_each_proposal_ranking_reaches_sandbox_and_has_state_lineage(tmp_path):
    first = ("a", "b", "c")
    second = ("c", "a", "b")
    store, state, validator, client = setup_client(
        tmp_path, {first: (0.4, 0.7), second: (0.6, 0.7)}
    )

    seed_eval = client.evaluate(RankingStrategy(strategy_id="s0", ranking=first, revision=0))
    revised_eval = client.evaluate(
        RankingStrategy(strategy_id="s1", ranking=second, parent_id="s0", revision=1)
    )

    assert state.rankings == [first, first]
    assert validator.rankings == [first, second]
    assert seed_eval.ranking_ref != revised_eval.ranking_ref
    ranking_payload = artifact_json(store, revised_eval.ranking_ref)
    assert ranking_payload["data"]["ranking"] == list(second)
    analysis_id = ranking_payload["provenance"]["input_artifact_ids"][0]
    assert analysis_id == revised_eval.state_evidence_refs[1]
    analysis = artifact_json(store, analysis_id)
    assert analysis["kind"] == "response_analysis"
    assert analysis["provenance"]["input_artifact_ids"] == [revised_eval.state_evidence_refs[0]]
    validation = artifact_json(store, revised_eval.state_evidence_refs[2])
    assert validation["kind"] == "validation_aggregate"
    assert validation["provenance"]["input_artifact_ids"] == [revised_eval.ranking_ref]
    assert "labels" not in validation["data"]


def test_aggregate_results_drive_runner_accept_and_reject(tmp_path):
    seed = RankingStrategy(strategy_id="s0", ranking=("a", "b", "c"), revision=0)
    accepted = RankingStrategy(
        strategy_id="s1", ranking=("b", "a", "c"), parent_id="s0", revision=1
    )
    rejected = RankingStrategy(
        strategy_id="s2", ranking=("c", "a", "b"), parent_id="s1", revision=2
    )
    _, _, _, client = setup_client(
        tmp_path,
        {
            seed.ranking: (0.4, 0.7),
            accepted.ranking: (0.6, 0.7),
            rejected.ranking: (0.7, 0.2),
        },
    )
    proposals = deque((accepted, rejected))
    runner = StateEvolutionRunner(
        candidates=seed.ranking,
        proposer=lambda _: proposals.popleft(),
        scientific_client=client,
        event_log=tmp_path / "events.jsonl",
        artifact_store=ArtifactStore(tmp_path / "events"),
    )

    assert runner.seed(seed).accepted
    assert runner.evolve().accepted
    assert not runner.evolve().accepted
    assert runner.state.head == accepted


def test_scientific_tool_error_fails_loud_without_backend_details(tmp_path):
    class FailingState:
        def __call__(self, **kwargs):
            raise RuntimeError("hidden /final/test/path")

    _, _, _, client = setup_client(
        tmp_path, {("a", "b", "c"): (0.1, 0.1)}, state_backend=FailingState()
    )
    with pytest.raises(ScientificToolExecutionError) as raised:
        client.evaluate(RankingStrategy(strategy_id="s0", ranking=("a", "b", "c"), revision=0))
    assert raised.value.tool_id == "state_predict"
    assert raised.value.code == "backend_failure"
    assert "final" not in str(raised.value)


def test_incomplete_strategy_is_rejected_before_any_tool_call(tmp_path):
    _, state, validator, client = setup_client(tmp_path, {("a", "b", "c"): (0.1, 0.1)})
    with pytest.raises(ValueError, match="complete frozen"):
        client.evaluate(RankingStrategy(strategy_id="s0", ranking=("a", "b"), revision=0))
    assert state.rankings == []
    assert validator.rankings == []
