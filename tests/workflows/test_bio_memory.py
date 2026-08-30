"""Bio memory records preserve reasoning evidence without storing logs."""

from __future__ import annotations

import json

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
    MemoryBackendRegistry,
    MemoryEntry,
    MemoryKind,
    MemoryMode,
    MemoryProvenance,
    MemoryScope,
    WorkingMemory,
    canonical_entry_id,
)
from alphaapollo.workflows.bio_memory import BioMemoryConfig, BioMemorySession


def _strategy(name: str, ranking: tuple[str, ...], revision: int = 0) -> RankingStrategy:
    return RankingStrategy(
        strategy_id=name,
        ranking=ranking,
        parent_id=None if revision == 0 else "seed",
        revision=revision,
        rationale="Move G2 into the fixed budget to test stronger VC evidence.",
        state_evidence_refs=("state-artifact",),
    )


def _evaluation(budget: float, fdr: float) -> RevisionEvaluation:
    return RevisionEvaluation(
        recall_at_budget=budget,
        recall_at_fdr=fdr,
        cost=1.0,
        ranking_ref="ranking-artifact",
        state_evidence_refs=("state-artifact",),
    )


def _accepted_result() -> tuple[EvolutionResult, RankingStrategy]:
    seed = _strategy("seed", ("G1", "G2"))
    candidate = _strategy("revision", ("G2", "G1"), revision=1)
    observations = (
        AggregateObservation(
            strategy_id="seed",
            recall_at_budget=0.4,
            recall_at_fdr=0.7,
            cost=1.0,
            accepted=True,
            ranking=seed.ranking,
        ),
        AggregateObservation(
            strategy_id="revision",
            recall_at_budget=0.6,
            recall_at_fdr=0.7,
            cost=1.0,
            accepted=True,
            ranking=candidate.ranking,
        ),
    )
    state = EvolutionRunState(
        run_id="run-1",
        candidates=("G1", "G2"),
        head=candidate,
        head_evaluation=_evaluation(0.6, 0.7),
        aggregate_history=observations,
        attempted_revisions=1,
    )
    return (
        EvolutionResult(
            state=state,
            accepted=True,
            candidate=candidate,
            evaluation=_evaluation(0.6, 0.7),
            reason="accepted",
            event_artifact_refs=("event-artifact",),
        ),
        candidate,
    )


def test_off_mode_has_no_recall_or_side_effects(tmp_path) -> None:
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.OFF,
    )
    session = BioMemorySession(config)
    result, candidate = _accepted_result()

    session.observe(result)

    assert session.recall(ProposalContext(accepted_head=candidate)) == ()
    assert not config.journal_path.exists()


def test_bio_session_stores_verified_reasoning_and_recalls_after_restart(tmp_path) -> None:
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.WORKING,
    )
    session = BioMemorySession(config)
    result, candidate = _accepted_result()
    session.observe(result)

    records = BioMemorySession(config).recall(
        ProposalContext(accepted_head=candidate, aggregate_history=result.state.aggregate_history)
    )

    assert len(records) == 1
    record = records[0]
    assert record["model_hypothesis"].startswith("Move G2")
    assert record["verified_observation"]["delta_recall_at_budget"] == pytest.approx(0.2)
    assert record["tested_budget_prefix"] == ["G2"]
    assert record["decision"] == "accepted"
    serialized = config.journal_path.read_text(encoding="utf-8")
    assert "write_intent" in serialized and "write_committed" in serialized
    assert '"kind":"memory_retrieve"' in serialized
    assert '"tiers":["semantic"]' in serialized
    assert "tool_calls" not in serialized
    assert "provider_telemetry" not in serialized


def test_persistent_mode_uses_a_registered_non_mem0_provider(tmp_path) -> None:
    captured: dict[str, object] = {}
    registry = MemoryBackendRegistry()

    def build_example(config):
        captured["config"] = dict(config)
        backend = WorkingMemory()
        captured["backend"] = backend
        return backend

    registry.register("example-framework", build_example)
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.PERSISTENT,
        persistent_backend="example-framework",
        persistent_config={"endpoint": "memory.example"},
    )
    session = BioMemorySession(config, backends=registry)
    result, candidate = _accepted_result()

    session.observe(result)

    assert captured["config"] == {"endpoint": "memory.example"}
    assert session.recall(ProposalContext(accepted_head=candidate))[0]["decision"] == "accepted"


def test_working_mode_preserves_shared_memory_injection_contract(tmp_path) -> None:
    class CustomSharedMemory:
        def __init__(self) -> None:
            self.entries: list[MemoryEntry] = []

        def write(self, entry: MemoryEntry) -> str:
            self.entries.append(entry)
            return canonical_entry_id(entry)

        def query(self, query, *, reader, top_k=5):
            del query
            return tuple(entry for entry in self.entries if entry.visible_to(reader))[:top_k]

        def dedup(self, entry, *, threshold=0.95):
            del threshold
            entry_id = canonical_entry_id(entry)
            return any(canonical_entry_id(stored) == entry_id for stored in self.entries)

    memory = CustomSharedMemory()
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.WORKING,
    )
    session = BioMemorySession(config, memory=memory)
    result, candidate = _accepted_result()

    session.observe(result)

    assert len(memory.entries) == 1
    assert session.recall(ProposalContext(accepted_head=candidate))[0]["decision"] == "accepted"


@pytest.mark.parametrize("mode", [MemoryMode.OFF, MemoryMode.WORKING])
def test_nonpersistent_modes_reject_backend_configuration(tmp_path, mode) -> None:
    with pytest.raises(ValueError, match="requires mode='persistent'"):
        BioMemoryConfig(
            task_id="gene-task",
            run_id="run-1",
            journal_path=tmp_path / "memory.jsonl",
            discovery_budget_count=1,
            mode=mode,
            persistent_backend="mem0",
            persistent_config={},
        )


def test_persistent_mode_requires_provider_and_config(tmp_path) -> None:
    with pytest.raises(ValueError, match="requires persistent_backend"):
        BioMemoryConfig(
            task_id="gene-task",
            run_id="run-1",
            journal_path=tmp_path / "memory.jsonl",
            discovery_budget_count=1,
            mode=MemoryMode.PERSISTENT,
        )


def test_bio_session_does_not_store_failed_unverified_attempt(tmp_path) -> None:
    session = BioMemorySession(
        BioMemoryConfig(
            task_id="gene-task",
            run_id="run-1",
            journal_path=tmp_path / "memory.jsonl",
            discovery_budget_count=1,
            mode=MemoryMode.WORKING,
        )
    )
    empty = EvolutionRunState(run_id="run-1", candidates=("G1",))

    session.observe(
        EvolutionResult(
            state=empty,
            accepted=False,
            reason="revision evaluation failed",
            event_artifact_refs=("failed-event",),
        )
    )

    assert not (tmp_path / "memory.jsonl").exists()


def test_bio_session_replays_exact_write_instead_of_similarity_dedup(tmp_path) -> None:
    class CountingMemory(WorkingMemory):
        writes = 0

        def write(self, entry: MemoryEntry) -> str:
            self.writes += 1
            return super().write(entry)

    memory = CountingMemory()
    entry = MemoryEntry(
        kind=MemoryKind.RESULT,
        content='{"decision":"rejected"}',
        scope=MemoryScope(namespace_id="alphaapollo-bio", task_id="gene-task", run_id="run-1"),
        provenance=MemoryProvenance(actor_id="coordinator", source_event_id="event-1"),
    )
    memory.write(entry)  # Simulate an effect completed before commit was journaled.
    entry_id = canonical_entry_id(entry)
    journal = tmp_path / "memory.jsonl"
    journal.write_text(
        json.dumps(
            {
                "version": 1,
                "run_id": "run-1",
                "kind": "write_intent",
                "entry_id": entry_id,
                "entry": entry.model_dump(mode="json"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    before = memory.writes

    BioMemorySession(
        BioMemoryConfig(
            task_id="gene-task",
            run_id="run-1",
            journal_path=journal,
            discovery_budget_count=1,
            mode=MemoryMode.WORKING,
        ),
        memory=memory,
    )

    assert memory.writes == before + 1
    assert "write_committed" in journal.read_text(encoding="utf-8")


def test_bio_journal_recovery_isolated_by_run_id(tmp_path) -> None:
    journal = tmp_path / "memory.jsonl"
    first = BioMemorySession(
        BioMemoryConfig(
            task_id="gene-task",
            run_id="run-1",
            journal_path=journal,
            discovery_budget_count=1,
            mode=MemoryMode.WORKING,
            profile="full",
        )
    )
    result, candidate = _accepted_result()
    first.observe(result)
    first.sync_scratchpad("run-one notes", source_event_id="proposal-1")

    second = BioMemorySession(
        BioMemoryConfig(
            task_id="gene-task",
            run_id="run-2",
            journal_path=journal,
            discovery_budget_count=1,
            mode=MemoryMode.WORKING,
            profile="full",
        )
    )
    recalled = second.recall(ProposalContext(accepted_head=candidate))

    assert not [item for item in recalled if item.get("domain") == "bio_ranking"]
    assert recalled[-1]["domain"] == "branch_scratchpad"
    assert recalled[-1]["content"] == ""


def test_bio_observe_uses_ranking_artifact_when_event_ref_is_absent(tmp_path) -> None:
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.WORKING,
    )
    result, _ = _accepted_result()

    BioMemorySession(config).observe(result.model_copy(update={"event_artifact_refs": ()}))

    intent = next(
        json.loads(line)
        for line in config.journal_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "write_intent"
    )
    assert intent["entry"]["provenance"]["source_event_id"] == "ranking-artifact"


def test_bio_full_profile_recalls_lexical_result_and_scratchpad_after_restart(tmp_path) -> None:
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.WORKING,
        profile="full",
    )
    session = BioMemorySession(config)
    result, candidate = _accepted_result()
    session.observe(result)
    session.sync_scratchpad(
        "## Next experiment\nKeep G2 and test disjoint candidates",
        source_event_id="proposal-1",
    )

    recalled = BioMemorySession(config).recall(
        ProposalContext(accepted_head=candidate, aggregate_history=result.state.aggregate_history)
    )

    result_records = [item for item in recalled if item.get("domain") == "bio_ranking"]
    scratchpads = [item for item in recalled if item.get("domain") == "branch_scratchpad"]
    assert result_records[0]["tested_budget_prefix"] == ["G2"]
    assert scratchpads[0]["content"].endswith("test disjoint candidates")
    assert "scratchpad_update" in config.journal_path.read_text(encoding="utf-8")


def test_bio_recovery_ignores_only_a_torn_final_journal_record(tmp_path) -> None:
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.WORKING,
        profile="full",
    )
    session = BioMemorySession(config)
    session.sync_scratchpad("durable notes", source_event_id="proposal-1")
    with config.journal_path.open("ab") as handle:
        handle.write(b'{"version":1,"kind":')

    recovered = BioMemorySession(config)

    _, candidate = _accepted_result()
    assert (
        recovered.recall(ProposalContext(accepted_head=candidate))[-1]["content"] == "durable notes"
    )


def test_bio_recovery_rejects_corruption_before_the_final_record(tmp_path) -> None:
    journal = tmp_path / "memory.jsonl"
    journal.write_text(
        '{"version":1,"kind":"memory_retrieve"}\nnot-json\n'
        '{"version":1,"kind":"memory_retrieve"}\n',
        encoding="utf-8",
    )
    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=journal,
        discovery_budget_count=1,
        mode=MemoryMode.WORKING,
    )

    # The shared engine reports mid-journal corruption as RuntimeError; only
    # the error type changed with the facade migration, not the behavior.
    with pytest.raises(RuntimeError, match="line 2"):
        BioMemorySession(config)


def test_bio_adapter_projects_byte_identical_entries_to_the_session(tmp_path) -> None:
    """The adapter must be a pure relocation of the session's projection.

    Same EvolutionResult, same scope coordinates — the adapter's entry must
    carry the same canonical id as the entry the session journals, so the
    facade migration cannot silently change what Bio remembers.
    """

    config = BioMemoryConfig(
        task_id="gene-task",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
        discovery_budget_count=1,
        mode=MemoryMode.WORKING,
    )
    session = BioMemorySession(config)
    result, _candidate = _accepted_result()

    session.observe(result)
    intent = next(
        json.loads(line)
        for line in config.journal_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "write_intent"
    )

    stored = MemoryEntry.model_validate_json(json.dumps(intent["entry"]))
    expected_record = {
        "schema_version": 1,
        "domain": "bio_ranking",
        "objective": (
            "Improve Recall@Budget while preserving Recall@FDR using only gold-free "
            "virtual-cell evidence."
        ),
        "round": 1,
        "model_hypothesis": "Move G2 into the fixed budget to test stronger VC evidence.",
        "tested_budget_prefix": ["G2"],
        "moved_into_budget": ["G2"],
        "moved_out_of_budget": ["G1"],
        "verified_observation": {
            "recall_at_budget": 0.6,
            "recall_at_fdr": 0.7,
            "cost": 1.0,
            "delta_recall_at_budget": 0.6 - 0.4,
            "delta_recall_at_fdr": 0.0,
        },
        "decision": "accepted",
        "decision_reason": "accepted",
        "implication": (
            "Retain this tested prefix as the new head; use its verified gains as the "
            "baseline for the next controlled revision."
        ),
        "artifact_refs": ["ranking-artifact", "state-artifact", "event-artifact"],
    }
    expected = MemoryEntry(
        kind=MemoryKind.RESULT,
        content=json.dumps(expected_record, ensure_ascii=False, separators=(",", ":")),
        scope=MemoryScope(
            namespace_id="alphaapollo-bio",
            task_id="gene-task",
            run_id="run-1",
        ),
        provenance=MemoryProvenance(
            actor_id="bio-evolution-coordinator",
            source_event_id="event-artifact",
            artifact_ids=("ranking-artifact", "state-artifact", "event-artifact"),
        ),
    )

    assert stored == expected
    assert intent["entry_id"] == canonical_entry_id(expected)


def test_bio_adapter_fails_closed_on_incomplete_results() -> None:
    from alphaapollo.workflows.bio_memory import _BIO_OBJECTIVE, BioMemoryAdapter
    from alphaapollo.workflows.memory_adapter import WorkflowMemoryContext
    from alphaapollo.workflows.records import WorkflowInput

    adapter = BioMemoryAdapter(namespace_id="alphaapollo-bio", discovery_budget_count=1)
    context = WorkflowMemoryContext(
        workflow_name="bio",
        run_id="run-1",
        workflow_input=WorkflowInput(input_id="gene-task", problem=_BIO_OBJECTIVE),
        branch_index=0,
        step_id="evolve",
    )
    scope = adapter.scope(context=context)

    assert adapter.project_output("not an EvolutionResult", context=context, scope=scope) is None
    empty = EvolutionRunState(run_id="run-1", candidates=("G1",))
    unevaluated = EvolutionResult(state=empty, accepted=False, reason="failed")
    assert adapter.project_output(unevaluated, context=context, scope=scope) is None


def test_bio_cross_run_requires_persistent_mode(tmp_path) -> None:
    with pytest.raises(ValueError, match="cross_run"):
        BioMemoryConfig(
            task_id="gene-task",
            run_id="run-1",
            journal_path=tmp_path / "memory.jsonl",
            discovery_budget_count=1,
            mode=MemoryMode.WORKING,
            cross_run=True,
        )


def test_bio_cross_run_recall_via_the_facade(tmp_path) -> None:
    """#340: a second Bio run recalls the first run's verified outcome."""

    store = WorkingMemory()
    registry = MemoryBackendRegistry()
    registry.register("example-framework", lambda config: store)

    def config_for(run_id: str) -> BioMemoryConfig:
        return BioMemoryConfig(
            task_id="gene-task",
            run_id=run_id,
            journal_path=tmp_path / f"memory-{run_id}.jsonl",
            discovery_budget_count=1,
            mode=MemoryMode.PERSISTENT,
            cross_run=True,
            persistent_backend="example-framework",
            persistent_config={},
        )

    first = BioMemorySession(config_for("run-1"), backends=registry)
    result, candidate = _accepted_result()
    first.observe(result)

    second = BioMemorySession(config_for("run-2"), backends=registry)
    recalled = second.recall(ProposalContext(accepted_head=candidate))

    assert recalled and recalled[0]["decision"] == "accepted"
