"""Gold-free, STATE-backed ranking evolution owned by Bio execution.

The proposer never receives candidate labels.  A separately injected scientific
tool client evaluates complete rankings in a sandbox and returns aggregates plus
artifact references only.  This separation is intentional: final-test evaluation
does not belong in this runner (or in an agent tool grant).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from alphaapollo.common.execution import ArtifactStore

_FROZEN = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class RankingStrategy(BaseModel):
    """One immutable, complete candidate ranking proposed for evaluation."""

    model_config = _FROZEN

    strategy_id: str
    ranking: tuple[str, ...]
    parent_id: str | None = None
    revision: int = Field(ge=0)
    rationale: str = ""
    state_evidence_refs: tuple[str, ...] = ()

    @field_validator("strategy_id")
    @classmethod
    def _nonempty_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("strategy_id must be non-empty")
        return value

    @field_validator("ranking")
    @classmethod
    def _valid_ranking(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("ranking must be non-empty")
        if any(not item.strip() for item in value):
            raise ValueError("ranking candidates must be non-empty strings")
        if len(value) != len(set(value)):
            raise ValueError("ranking must not contain duplicate candidates")
        return value

    @model_validator(mode="after")
    def _valid_lineage(self) -> RankingStrategy:
        if self.parent_id == self.strategy_id:
            raise ValueError("a strategy cannot be its own parent")
        if self.revision == 0 and self.parent_id is not None:
            raise ValueError("revision zero cannot have a parent")
        if self.revision > 0 and self.parent_id is None:
            raise ValueError("a non-seed strategy must have a parent")
        return self


class RevisionEvaluation(BaseModel):
    """Sandbox-produced, label-free evaluation result visible to evolution."""

    model_config = _FROZEN

    recall_at_budget: float = Field(ge=0.0, le=1.0)
    recall_at_fdr: float = Field(ge=0.0, le=1.0)
    cost: float = Field(ge=0.0)
    ranking_ref: str
    state_evidence_refs: tuple[str, ...]
    aggregate_metrics: Mapping[str, float] = Field(default_factory=dict)
    sandboxed: Literal[True] = True

    @field_validator("ranking_ref")
    @classmethod
    def _ranking_ref_is_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ranking_ref must be non-empty")
        return value

    @field_validator("state_evidence_refs")
    @classmethod
    def _evidence_is_present(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or any(not ref.strip() for ref in value):
            raise ValueError("STATE evaluation must provide non-empty evidence references")
        return value

    @field_validator("aggregate_metrics")
    @classmethod
    def _finite_aggregates(cls, value: Mapping[str, float]) -> Mapping[str, float]:
        copied = dict(value)
        if any(not key.strip() or not math.isfinite(metric) for key, metric in copied.items()):
            raise ValueError("aggregate metrics require non-empty names and finite values")
        return copied


class AggregateObservation(BaseModel):
    """One label-free tested ranking and its aggregate evaluation."""

    model_config = _FROZEN

    strategy_id: str
    recall_at_budget: float
    recall_at_fdr: float
    cost: float
    accepted: bool
    ranking: tuple[str, ...] = ()

    @field_validator("ranking")
    @classmethod
    def _valid_observed_ranking(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)) or any(not item.strip() for item in value):
            raise ValueError("observed ranking candidates must be unique non-empty strings")
        return value


class ProposalContext(BaseModel):
    """Gold-free proposer input; tested rankings are visible but labels are absent."""

    model_config = _FROZEN

    accepted_head: RankingStrategy
    attempt_index: int = Field(default=1, ge=1)
    gold_free_artifact_refs: tuple[str, ...] = ()
    aggregate_history: tuple[AggregateObservation, ...] = ()


class EvolutionRunState(BaseModel):
    """Replayable state derived solely from the append-only event stream."""

    model_config = _FROZEN

    run_id: str
    candidates: tuple[str, ...]
    head: RankingStrategy | None = None
    head_evaluation: RevisionEvaluation | None = None
    aggregate_history: tuple[AggregateObservation, ...] = ()
    attempted_revisions: int = Field(default=0, ge=0)
    locked: bool = False


class EvolutionResult(BaseModel):
    model_config = _FROZEN

    state: EvolutionRunState
    accepted: bool
    candidate: RankingStrategy | None = None
    evaluation: RevisionEvaluation | None = None
    reason: str
    event_artifact_refs: tuple[str, ...] = ()


@runtime_checkable
class ScientificToolClient(Protocol):
    """Trusted adapter whose implementation executes STATE inside a sandbox."""

    sandboxed: bool

    def evaluate(self, strategy: RankingStrategy) -> RevisionEvaluation: ...


Proposer = Callable[[ProposalContext], RankingStrategy]


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


class StateEvolutionRunner:
    """Evaluate and conditionally advance a lineage of ranking strategies."""

    def __init__(
        self,
        *,
        candidates: Sequence[str],
        proposer: Proposer,
        scientific_client: ScientificToolClient,
        event_log: Path,
        artifact_store: ArtifactStore,
        fdr_guardrail_tolerance: float = 0.0,
        run_id: str | None = None,
        result_observer: Callable[[EvolutionResult], None] | None = None,
    ) -> None:
        canonical = tuple(candidates)
        if not canonical or len(canonical) != len(set(canonical)):
            raise ValueError("candidates must be non-empty and unique")
        if any(not item.strip() for item in canonical):
            raise ValueError("candidates must contain non-empty strings")
        if not 0.0 <= fdr_guardrail_tolerance <= 1.0:
            raise ValueError("fdr_guardrail_tolerance must be between zero and one")
        # Evaluation is never silently downgraded to an in-process/non-sandbox path.
        if getattr(scientific_client, "sandboxed", None) is not True:
            raise ValueError("scientific_client must declare sandboxed=True")
        if not callable(getattr(scientific_client, "evaluate", None)):
            raise TypeError("scientific_client must provide evaluate(strategy)")

        self._candidates = canonical
        self._proposer = proposer
        self._client = scientific_client
        self._event_log = Path(event_log)
        self._artifacts = artifact_store
        self._tolerance = fdr_guardrail_tolerance
        self._run_id = run_id or uuid.uuid4().hex
        self._result_observer = result_observer
        self._state = EvolutionRunState(run_id=self._run_id, candidates=canonical)
        if self._event_log.exists() and self._event_log.stat().st_size:
            replayed = self.replay(self._event_log)
            if replayed.candidates != canonical:
                raise ValueError("resume candidates do not match the event log")
            if run_id is not None and replayed.run_id != run_id:
                raise ValueError("run_id does not match the event log")
            self._run_id = replayed.run_id
            self._state = replayed

    @property
    def state(self) -> EvolutionRunState:
        return self._state

    def _observed(self, result: EvolutionResult) -> EvolutionResult:
        """Notify after the evolution event and state transition are durable."""

        if self._result_observer is not None:
            try:
                self._result_observer(result)
            except Exception as exc:  # noqa: BLE001 - optional observer cannot erase evaluation
                warnings.warn(
                    "result observer failed after the evaluation was durably recorded "
                    f"({type(exc).__name__}); the evaluation result remains valid",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return result

    def _validate_complete(self, strategy: RankingStrategy) -> None:
        if len(strategy.ranking) != len(self._candidates) or set(strategy.ranking) != set(
            self._candidates
        ):
            raise ValueError("strategy ranking must contain every candidate exactly once")

    def _evaluate(self, strategy: RankingStrategy) -> RevisionEvaluation:
        raw = self._client.evaluate(strategy)
        evaluation = (
            raw
            if isinstance(raw, RevisionEvaluation)
            else RevisionEvaluation.model_validate(raw, strict=True)
        )
        if evaluation.sandboxed is not True:  # defensive even though Literal enforces it
            raise ValueError("scientific evaluation was not sandboxed")
        return evaluation

    def _append_event(self, kind: str, payload: Mapping[str, Any]) -> str:
        event = {"version": 1, "run_id": self._run_id, "kind": kind, **dict(payload)}
        content = _json_bytes(event)
        artifact = self._artifacts.put(
            content, type_="bio.evolution.event+json", created_by="state-evolution-runner"
        )
        event["artifact_hash"] = artifact.hash
        self._event_log.parent.mkdir(parents=True, exist_ok=True)
        with self._event_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return artifact.hash or artifact.id

    def seed(self, strategy: RankingStrategy) -> EvolutionResult:
        if self._state.locked:
            raise RuntimeError("evolution run is locked")
        if self._state.head is not None:
            raise RuntimeError("evolution run is already seeded")
        self._validate_complete(strategy)
        if strategy.revision != 0 or strategy.parent_id is not None:
            raise ValueError("seed must have revision=0 and no parent")
        try:
            evaluation = self._evaluate(strategy)
        except Exception:
            ref = self._append_event(
                "failed",
                {
                    "phase": "seed",
                    "strategy": strategy.model_dump(mode="json"),
                    "error_code": "scientific_evaluation_failed",
                },
            )
            return EvolutionResult(
                state=self._state,
                accepted=False,
                candidate=strategy,
                reason="seed evaluation failed",
                event_artifact_refs=(ref,),
            )
        observation = AggregateObservation(
            strategy_id=strategy.strategy_id,
            recall_at_budget=evaluation.recall_at_budget,
            recall_at_fdr=evaluation.recall_at_fdr,
            cost=evaluation.cost,
            accepted=True,
            ranking=strategy.ranking,
        )
        ref = self._append_event(
            "seeded",
            {
                "candidates": list(self._candidates),
                "strategy": strategy.model_dump(mode="json"),
                "evaluation": evaluation.model_dump(mode="json"),
            },
        )
        self._state = EvolutionRunState(
            run_id=self._run_id,
            candidates=self._candidates,
            head=strategy,
            head_evaluation=evaluation,
            aggregate_history=(observation,),
            attempted_revisions=0,
        )
        return self._observed(
            EvolutionResult(
                state=self._state,
                accepted=True,
                candidate=strategy,
                evaluation=evaluation,
                reason="seed accepted",
                event_artifact_refs=(ref,),
            )
        )

    def evolve(self, *, gold_free_artifact_refs: Sequence[str] = ()) -> EvolutionResult:
        if self._state.locked:
            raise RuntimeError("evolution run is locked")
        if self._state.head is None or self._state.head_evaluation is None:
            raise RuntimeError("seed must be accepted before evolution")
        head = self._state.head
        # The next proposer must be able to inspect the accepted revision's
        # STATE/analysis artifacts. Preserve order while removing duplicate
        # caller-supplied references.
        proposer_refs = tuple(
            dict.fromkeys(
                (*self._state.head_evaluation.state_evidence_refs, *gold_free_artifact_refs)
            )
        )
        context = ProposalContext(
            accepted_head=head,
            attempt_index=self._state.attempted_revisions + 1,
            gold_free_artifact_refs=proposer_refs,
            aggregate_history=self._state.aggregate_history,
        )
        try:
            proposed = self._proposer(context)
            candidate = (
                proposed
                if isinstance(proposed, RankingStrategy)
                else RankingStrategy.model_validate(proposed, strict=True)
            )
            self._validate_complete(candidate)
            if candidate.parent_id != head.strategy_id:
                raise ValueError("candidate parent_id must identify the accepted head")
            if candidate.revision != head.revision + 1:
                raise ValueError("candidate revision must advance the accepted head by one")
        except Exception:
            ref = self._append_event(
                "failed",
                {
                    "phase": "revision",
                    "head_id": head.strategy_id,
                    "attempt": self._state.attempted_revisions + 1,
                    "error_code": "proposal_failed",
                },
            )
            self._state = self._state.model_copy(
                update={"attempted_revisions": self._state.attempted_revisions + 1}
            )
            return EvolutionResult(
                state=self._state,
                accepted=False,
                reason="revision proposal failed",
                event_artifact_refs=(ref,),
            )

        try:
            evaluation = self._evaluate(candidate)
        except Exception:
            # Evaluator errors may originate next to hidden labels. Never put
            # exception text into the trajectory or the next proposer context.
            ref = self._append_event(
                "failed",
                {
                    "phase": "revision",
                    "head_id": head.strategy_id,
                    "attempt": self._state.attempted_revisions + 1,
                    "error_code": "scientific_evaluation_failed",
                },
            )
            self._state = self._state.model_copy(
                update={"attempted_revisions": self._state.attempted_revisions + 1}
            )
            return EvolutionResult(
                state=self._state,
                accepted=False,
                candidate=candidate,
                reason="revision evaluation failed",
                event_artifact_refs=(ref,),
            )

        baseline = self._state.head_evaluation
        guardrail_ok = evaluation.recall_at_fdr >= baseline.recall_at_fdr - self._tolerance
        primary_better = evaluation.recall_at_budget > baseline.recall_at_budget
        primary_tied = evaluation.recall_at_budget == baseline.recall_at_budget
        cheaper_tie = primary_tied and evaluation.cost < baseline.cost
        accepted = guardrail_ok and (primary_better or cheaper_tie)
        observation = AggregateObservation(
            strategy_id=candidate.strategy_id,
            recall_at_budget=evaluation.recall_at_budget,
            recall_at_fdr=evaluation.recall_at_fdr,
            cost=evaluation.cost,
            accepted=accepted,
            ranking=candidate.ranking,
        )
        reason = (
            "accepted"
            if accepted
            else "rejected: Recall@FDR guardrail"
            if not guardrail_ok
            else "rejected: Recall@Budget did not improve (cost breaks exact ties)"
        )
        ref = self._append_event(
            "revision",
            {
                "strategy": candidate.model_dump(mode="json"),
                "evaluation": evaluation.model_dump(mode="json"),
                "accepted": accepted,
                "reason": reason,
            },
        )
        updates: dict[str, Any] = {
            "aggregate_history": (*self._state.aggregate_history, observation),
            "attempted_revisions": self._state.attempted_revisions + 1,
        }
        if accepted:
            updates.update(head=candidate, head_evaluation=evaluation)
        self._state = self._state.model_copy(update=updates)
        return self._observed(
            EvolutionResult(
                state=self._state,
                accepted=accepted,
                candidate=candidate,
                evaluation=evaluation,
                reason=reason,
                event_artifact_refs=(ref,),
            )
        )

    def lock(self) -> EvolutionRunState:
        if not self._state.locked:
            self._append_event("locked", {})
            self._state = self._state.model_copy(update={"locked": True})
        return self._state

    @staticmethod
    def replay(event_log: Path) -> EvolutionRunState:
        state: EvolutionRunState | None = None
        for line_number, line in enumerate(Path(event_log).read_text().splitlines(), start=1):
            try:
                event = json.loads(line)
                artifact_hash = event["artifact_hash"]
                unsigned_event = {
                    key: value for key, value in event.items() if key != "artifact_hash"
                }
                expected_hash = hashlib.sha256(_json_bytes(unsigned_event)).hexdigest()
                if artifact_hash != expected_hash:
                    raise ValueError("event digest does not match its content")
                if event["version"] != 1:
                    raise ValueError("unsupported evolution event version")
                kind = event["kind"]
                run_id = event["run_id"]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid evolution event at line {line_number}") from exc
            if state is not None and run_id != state.run_id:
                raise ValueError("event log contains multiple run ids")
            if kind == "seeded":
                if state is not None:
                    raise ValueError("event log contains multiple seed events")
                # Strict tuple fields accept JSON arrays through Pydantic's JSON
                # boundary, while still rejecting Python lists supplied by callers.
                strategy = RankingStrategy.model_validate_json(json.dumps(event["strategy"]))
                evaluation = RevisionEvaluation.model_validate_json(json.dumps(event["evaluation"]))
                obs = AggregateObservation(
                    strategy_id=strategy.strategy_id,
                    recall_at_budget=evaluation.recall_at_budget,
                    recall_at_fdr=evaluation.recall_at_fdr,
                    cost=evaluation.cost,
                    accepted=True,
                    ranking=strategy.ranking,
                )
                state = EvolutionRunState(
                    run_id=run_id,
                    candidates=tuple(event["candidates"]),
                    head=strategy,
                    head_evaluation=evaluation,
                    aggregate_history=(obs,),
                )
            elif kind == "revision":
                if state is None or state.locked:
                    raise ValueError("revision event appears before seed or after lock")
                strategy = RankingStrategy.model_validate_json(json.dumps(event["strategy"]))
                evaluation = RevisionEvaluation.model_validate_json(json.dumps(event["evaluation"]))
                accepted = bool(event["accepted"])
                obs = AggregateObservation(
                    strategy_id=strategy.strategy_id,
                    recall_at_budget=evaluation.recall_at_budget,
                    recall_at_fdr=evaluation.recall_at_fdr,
                    cost=evaluation.cost,
                    accepted=accepted,
                    ranking=strategy.ranking,
                )
                updates: dict[str, Any] = {
                    "attempted_revisions": state.attempted_revisions + 1,
                    "aggregate_history": (*state.aggregate_history, obs),
                }
                if accepted:
                    if strategy.parent_id != state.head.strategy_id:  # type: ignore[union-attr]
                        raise ValueError("accepted revision has invalid lineage")
                    updates.update(head=strategy, head_evaluation=evaluation)
                state = state.model_copy(update=updates)
            elif kind == "failed":
                if event.get("phase") == "revision":
                    if state is None or state.locked:
                        raise ValueError("failed revision appears before seed or after lock")
                    state = state.model_copy(
                        update={"attempted_revisions": state.attempted_revisions + 1}
                    )
            elif kind == "locked":
                if state is None:
                    raise ValueError("lock appears before seed")
                state = state.model_copy(update={"locked": True})
            else:
                raise ValueError(f"unknown evolution event kind {kind!r}")
        if state is None:
            raise ValueError("event log has no accepted seed")
        return state


def run_state_evolution(
    *,
    runner: StateEvolutionRunner,
    seed: RankingStrategy,
    rounds: int,
    gold_free_artifact_refs: Sequence[str] = (),
    lock: bool = True,
) -> EvolutionRunState:
    """Convenience driver for a bounded STATE evolution run."""
    if rounds < 0:
        raise ValueError("rounds must be non-negative")
    if runner.state.head is None:
        seeded = runner.seed(seed)
        if not seeded.accepted:
            return runner.state
    for _ in range(rounds):
        runner.evolve(gold_free_artifact_refs=gold_free_artifact_refs)
    if lock:
        runner.lock()
    return runner.state


__all__ = [
    "AggregateObservation",
    "EvolutionResult",
    "EvolutionRunState",
    "ProposalContext",
    "RankingStrategy",
    "RevisionEvaluation",
    "ScientificToolClient",
    "StateEvolutionRunner",
    "run_state_evolution",
]
