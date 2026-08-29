"""Bio evolution execution contract tests."""

from __future__ import annotations

import json
from collections import deque

import pytest
from pydantic import ValidationError

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.bio.evolution import (
    RankingStrategy,
    RevisionEvaluation,
    StateEvolutionRunner,
)


def strategy(name: str, ranking: tuple[str, ...], parent: str | None = None, rev: int = 0):
    return RankingStrategy(strategy_id=name, ranking=ranking, parent_id=parent, revision=rev)


def evaluation(budget: float, fdr: float, cost: float = 1.0):
    return RevisionEvaluation(
        recall_at_budget=budget,
        recall_at_fdr=fdr,
        cost=cost,
        ranking_ref=f"ranking-{budget}-{fdr}",
        state_evidence_refs=(f"state-{budget}-{fdr}",),
    )


class Client:
    sandboxed = True

    def __init__(self, results):
        self.results = deque(results)

    def evaluate(self, candidate):
        result = self.results.popleft()
        if isinstance(result, Exception):
            raise result
        return result


def runner(tmp_path, proposals, results, **kwargs):
    queue = deque(proposals)
    seen = []

    def propose(context):
        seen.append(context)
        value = queue.popleft()
        if isinstance(value, Exception):
            raise value
        return value

    instance = StateEvolutionRunner(
        candidates=("a", "b", "c"),
        proposer=propose,
        scientific_client=Client(results),
        event_log=tmp_path / "events.jsonl",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        **kwargs,
    )
    return instance, seen


def test_models_are_strict_frozen_and_require_state_evidence():
    item = strategy("s0", ("a", "b"))
    with pytest.raises(ValidationError):
        item.strategy_id = "changed"
    with pytest.raises(ValidationError):
        RankingStrategy(strategy_id="dup", ranking=("a", "a"), revision=0)
    with pytest.raises(ValidationError):
        RevisionEvaluation(
            recall_at_budget=0.1,
            recall_at_fdr=0.2,
            cost=1.0,
            ranking_ref="ranking",
            state_evidence_refs=(),
        )
    with pytest.raises(ValidationError):
        evaluation(0.1, 0.2, cost=float("inf"))


def test_seed_accept_and_revision_lineage(tmp_path):
    seed = strategy("s0", ("a", "b", "c"))
    revision = strategy("s1", ("b", "a", "c"), "s0", 1)
    run, seen = runner(tmp_path, [revision], [evaluation(0.4, 0.6), evaluation(0.5, 0.6)])
    assert run.seed(seed).accepted
    result = run.evolve(gold_free_artifact_refs=("state-summary",))
    assert result.accepted
    assert result.state.head == revision
    assert seen[0].accepted_head == seed
    assert seen[0].gold_free_artifact_refs == (
        "state-0.4-0.6",
        "state-summary",
    )
    assert seen[0].aggregate_history[0].ranking == seed.ranking
    assert not hasattr(seen[0], "candidate_labels")


def test_result_observer_sees_only_durable_evaluated_results(tmp_path):
    observed = []
    seed = strategy("s0", ("a", "b", "c"))
    revision = strategy("s1", ("b", "a", "c"), "s0", 1)
    run, _ = runner(
        tmp_path,
        [revision],
        [evaluation(0.4, 0.6), evaluation(0.5, 0.6)],
        result_observer=observed.append,
    )

    run.seed(seed)
    run.evolve()

    assert [item.candidate.strategy_id for item in observed] == ["s0", "s1"]
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2


def test_result_observer_failure_does_not_destroy_completed_evaluation(tmp_path):
    seed = strategy("s0", ("a", "b", "c"))

    def fail_observer(_result):
        raise RuntimeError("memory unavailable")

    run, _ = runner(
        tmp_path,
        [],
        [evaluation(0.4, 0.6)],
        result_observer=fail_observer,
    )

    with pytest.warns(RuntimeWarning, match="result observer failed"):
        result = run.seed(seed)

    assert result.accepted
    assert run.state.head == seed
    assert json.loads((tmp_path / "events.jsonl").read_text())["kind"] == "seeded"


def test_reject_and_failure_do_not_move_head(tmp_path):
    seed = strategy("s0", ("a", "b", "c"))
    rejected = strategy("s1", ("b", "a", "c"), "s0", 1)
    run, seen = runner(
        tmp_path,
        [rejected, RuntimeError("proposal unavailable")],
        [evaluation(0.5, 0.7), evaluation(0.4, 0.7)],
    )
    run.seed(seed)
    assert not run.evolve().accepted
    assert run.state.head == seed
    assert run.state.aggregate_history[-1].ranking == rejected.ranking
    failed = run.evolve()
    assert not failed.accepted
    assert run.state.head == seed
    assert run.state.attempted_revisions == 2
    assert seen[-1].aggregate_history[-1].ranking == rejected.ranking


def test_scientific_failure_text_never_enters_result_or_event_log(tmp_path):
    seed = strategy("s0", ("a", "b", "c"))
    revision = strategy("s1", ("b", "a", "c"), "s0", 1)
    run, _ = runner(
        tmp_path,
        [revision],
        [evaluation(0.5, 0.7), RuntimeError("hidden-label-canary /private/labels")],
    )
    run.seed(seed)
    result = run.evolve()
    assert result.reason == "revision evaluation failed"
    assert "hidden-label-canary" not in (tmp_path / "events.jsonl").read_text()


def test_fdr_guardrail_and_cost_tiebreak(tmp_path):
    seed = strategy("s0", ("a", "b", "c"))
    guarded = strategy("s1", ("b", "a", "c"), "s0", 1)
    cheap_tie = strategy("s2", ("c", "a", "b"), "s0", 1)
    run, _ = runner(
        tmp_path,
        [guarded, cheap_tie],
        [evaluation(0.5, 0.8, 2.0), evaluation(0.6, 0.6), evaluation(0.5, 0.8, 1.0)],
        fdr_guardrail_tolerance=0.1,
    )
    run.seed(seed)
    assert not run.evolve().accepted
    assert run.evolve().accepted
    assert run.state.head == cheap_tie


def test_resume_replay_lock_and_content_addressed_events(tmp_path):
    seed = strategy("s0", ("a", "b", "c"))
    revision = strategy("s1", ("b", "a", "c"), "s0", 1)
    run, _ = runner(tmp_path, [revision], [evaluation(0.3, 0.5), evaluation(0.4, 0.5)])
    run.seed(seed)
    run.evolve()
    run.lock()

    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [event["kind"] for event in events] == ["seeded", "revision", "locked"]
    for event in events:
        digest = event["artifact_hash"]
        assert (tmp_path / "artifacts" / digest[:2] / digest).is_file()

    resumed, _ = runner(tmp_path, [], [], run_id=run.state.run_id)
    assert resumed.state.head == revision
    assert resumed.state.locked
    with pytest.raises(RuntimeError, match="locked"):
        resumed.evolve()


def test_replay_rejects_an_event_changed_without_its_content_digest(tmp_path):
    seed = strategy("s0", ("a", "b", "c"))
    run, _ = runner(tmp_path, [], [evaluation(0.3, 0.5)])
    run.seed(seed)

    event_log = tmp_path / "events.jsonl"
    event = json.loads(event_log.read_text())
    event["strategy"]["ranking"] = ["c", "b", "a"]
    event_log.write_text(json.dumps(event) + "\n")

    with pytest.raises(ValueError, match="invalid evolution event at line 1"):
        StateEvolutionRunner.replay(event_log)


def test_unsandboxed_client_and_incomplete_ranking_are_refused(tmp_path):
    class Unsafe(Client):
        sandboxed = False

    with pytest.raises(ValueError, match="sandboxed"):
        StateEvolutionRunner(
            candidates=("a",),
            proposer=lambda _: strategy("s0", ("a",)),
            scientific_client=Unsafe([]),
            event_log=tmp_path / "events.jsonl",
            artifact_store=ArtifactStore(tmp_path / "artifacts"),
        )

    run, _ = runner(tmp_path, [], [])
    with pytest.raises(ValueError, match="every candidate"):
        run.seed(strategy("s0", ("a", "b")))
