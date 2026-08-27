"""Opt-in real Mem0/Chroma persistence test with no remote LLM calls."""

from __future__ import annotations

import json
import os

import pytest

from alphaapollo.common.execution.bio.evolution import (
    AggregateObservation,
    EvolutionResult,
    EvolutionRunState,
    ProposalContext,
    RankingStrategy,
    RevisionEvaluation,
)
from alphaapollo.evolving.memory import (
    DEFAULT_MEMORY_BACKENDS,
    MemoryMode,
    MemoryScope,
)
from alphaapollo.workflows.bio_memory import BioMemoryConfig, BioMemorySession


def test_real_mem0_persists_exact_entry_across_instances(tmp_path) -> None:
    pytest.importorskip("mem0")
    model = os.environ.get("ALPHAAPOLLO_MEM0_EMBED_MODEL")
    if not model:
        pytest.skip("set ALPHAAPOLLO_MEM0_EMBED_MODEL to run the real Mem0 test")
    config = {
        "llm": {
            "provider": "openai",
            "config": {"model": "unused-infer-false", "api_key": "not-used"},
        },
        "embedder": {"provider": "huggingface", "config": {"model": model}},
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": "alphaapollo_bio_test",
                "path": str(tmp_path / "chroma"),
            },
        },
        "history_db_path": str(tmp_path / "history.db"),
        "version": "v1.1",
    }
    memory_config = BioMemoryConfig(
        task_id="gene",
        run_id="run-1",
        journal_path=tmp_path / "reasoning-memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.PERSISTENT,
        persistent_backend="mem0",
        persistent_config=config,
    )
    strategy = RankingStrategy(
        strategy_id="seed",
        ranking=("G1", "G2"),
        revision=0,
        rationale="Test G1 in the fixed proposal budget.",
        state_evidence_refs=("state-artifact",),
    )
    evaluation = RevisionEvaluation(
        recall_at_budget=0.25,
        recall_at_fdr=0.5,
        cost=1.0,
        ranking_ref="ranking-artifact",
        state_evidence_refs=("state-artifact",),
    )
    observation = AggregateObservation(
        strategy_id="seed",
        recall_at_budget=0.25,
        recall_at_fdr=0.5,
        cost=1.0,
        accepted=True,
        ranking=strategy.ranking,
    )
    state = EvolutionRunState(
        run_id="run-1",
        candidates=strategy.ranking,
        head=strategy,
        head_evaluation=evaluation,
        aggregate_history=(observation,),
    )

    BioMemorySession(memory_config).observe(
        EvolutionResult(
            state=state,
            accepted=True,
            candidate=strategy,
            evaluation=evaluation,
            reason="seed accepted",
            event_artifact_refs=("event-artifact",),
        )
    )
    recalled = BioMemorySession(memory_config).recall(
        ProposalContext(accepted_head=strategy, aggregate_history=(observation,))
    )
    fresh = DEFAULT_MEMORY_BACKENDS.build("mem0", config)
    scope = MemoryScope(namespace_id="alphaapollo-bio", task_id="gene", run_id="run-1")
    persistent_entries = fresh.query("G1 fixed proposal budget", reader=scope)

    assert recalled[0]["decision"] == "accepted"
    assert json.loads(persistent_entries[0].content)["tested_budget_prefix"] == ["G1"]
    assert (
        fresh.query(
            "G1 fixed proposal budget",
            reader=scope.model_copy(update={"run_id": "run-2"}),
        )
        == ()
    )
