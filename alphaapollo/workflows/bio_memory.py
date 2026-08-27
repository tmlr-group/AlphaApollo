"""Reasoning-oriented memory for verified Apollo-Bio ranking experiments.

The external model may propose a hypothesis, but only this coordinator writes
memory after the sandbox evaluator has returned an aggregate result. Raw model
turns, tool logs, hidden labels, and telemetry are deliberately excluded.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.common.execution.bio.evolution import EvolutionResult, ProposalContext
from alphaapollo.evolving.memory import (
    DEFAULT_MEMORY_BACKENDS,
    MemoryBackendRegistry,
    MemoryEntry,
    MemoryKind,
    MemoryLifetime,
    MemoryMode,
    MemoryProvenance,
    MemoryScope,
    SharedMemory,
    TieredMemory,
    canonical_entry_id,
)
from alphaapollo.evolving.memory.scratchpad import SCRATCHPAD_FILE_CAP, bounded_scratchpad
from alphaapollo.evolving.memory_profile import NAMED_PROFILES, MemoryProfile
from alphaapollo.workflows._memory_journal import JournalDecodeError, read_journal_records
from alphaapollo.workflows.memory_adapter import WorkflowMemoryContext

_FROZEN = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class BioMemoryConfig(BaseModel):
    """Explicit opt-in settings; default Bio runs remain memory-free."""

    model_config = _FROZEN

    namespace_id: str = "alphaapollo-bio"
    task_id: str
    run_id: str
    journal_path: Path
    top_k: int = Field(default=5, ge=1, le=20)
    history_window: int = Field(default=2, ge=0, le=15)
    discovery_budget_count: int = Field(ge=1)
    mode: MemoryMode = MemoryMode.OFF
    profile: str = "semantic"
    persistent_backend: str | None = None
    persistent_config: Mapping[str, Any] | None = None

    @model_validator(mode="after")
    def _mode_owns_backend_configuration(self) -> BioMemoryConfig:
        configured = self.persistent_backend is not None or self.persistent_config is not None
        if self.mode is not MemoryMode.PERSISTENT and configured:
            raise ValueError("persistent backend configuration requires mode='persistent'")
        if self.mode is MemoryMode.PERSISTENT:
            if not self.persistent_backend or not self.persistent_backend.strip():
                raise ValueError("mode='persistent' requires persistent_backend")
            if self.persistent_config is None:
                raise ValueError("mode='persistent' requires persistent_config")
        if self.profile not in NAMED_PROFILES or self.profile == "off":
            raise ValueError(
                f"profile must be one of {sorted(name for name in NAMED_PROFILES if name != 'off')}"
            )
        return self

    @property
    def resolved_profile(self) -> MemoryProfile:
        return NAMED_PROFILES[self.profile]


class BioReasoningRecord(BaseModel):
    """Compact unit selected for future reasoning rather than replay/debugging."""

    model_config = _FROZEN

    schema_version: Literal[1] = 1
    domain: Literal["bio_ranking"] = "bio_ranking"
    objective: str
    round: int = Field(ge=0)
    model_hypothesis: str
    tested_budget_prefix: tuple[str, ...]
    moved_into_budget: tuple[str, ...]
    moved_out_of_budget: tuple[str, ...]
    verified_observation: Mapping[str, float]
    decision: Literal["accepted", "rejected"]
    decision_reason: str
    implication: str
    artifact_refs: tuple[str, ...]


class BioMemorySession:
    """Recall scoped evidence and persist only coordinator-verified outcomes."""

    def __init__(
        self,
        config: BioMemoryConfig,
        *,
        memory: SharedMemory | None = None,
        backends: MemoryBackendRegistry = DEFAULT_MEMORY_BACKENDS,
    ) -> None:
        self.config = config
        self.scope = MemoryScope(
            namespace_id=config.namespace_id,
            task_id=config.task_id,
            run_id=config.run_id,
        )
        if config.mode is MemoryMode.OFF:
            if memory is not None:
                raise ValueError("mode='off' cannot accept a memory backend")
            self._memory: SharedMemory | None = None
            self._scratchpad = ""
            return
        if config.mode is MemoryMode.PERSISTENT:
            if memory is not None:
                raise ValueError("mode='persistent' must resolve its backend through the registry")
            if config.persistent_backend is None or config.persistent_config is None:
                raise RuntimeError("validated persistent memory configuration is incomplete")
            persistent = backends.build(config.persistent_backend, config.persistent_config)
            self._memory = TieredMemory(
                persistent=persistent,
                default_tiers=self.config.resolved_profile.tier_names,
            )
        else:
            self._memory = (
                memory
                if memory is not None
                else TieredMemory(default_tiers=self.config.resolved_profile.tier_names)
            )
        self._scratchpad = ""
        self._recover_uncommitted_writes()

    def recall(self, context: ProposalContext) -> tuple[Mapping[str, Any], ...]:
        """Return structured evidence for ephemeral prompt transformation."""

        if self._memory is None:
            return ()
        head = context.accepted_head
        prefix = head.ranking[: self.config.discovery_budget_count]
        query = (
            f"improve {self.config.task_id} after round {head.revision}; "
            f"accepted discovery prefix {' '.join(prefix)}"
        )
        entries = self._memory.query(query, reader=self.scope, top_k=self.config.top_k)
        recalled: list[Mapping[str, Any]] = []
        for entry in entries:
            try:
                value = json.loads(entry.content)
            except json.JSONDecodeError:
                continue
            if isinstance(value, Mapping):
                recalled.append(dict(value))
        self._append_journal(
            {
                "version": 1,
                "kind": "memory_retrieve",
                "tiers": list(self.config.resolved_profile.tier_names),
                "entry_ids": [canonical_entry_id(entry) for entry in entries],
                "records": recalled,
            }
        )
        if self.config.resolved_profile.scratchpad:
            scratchpad, truncated = bounded_scratchpad(self._scratchpad)
            record = {
                "schema_version": 1,
                "domain": "branch_scratchpad",
                "content": scratchpad,
                "truncated": truncated,
                "trust": "model-authored own notes; not verified evidence",
            }
            recalled.append(record)
            self._append_journal(
                {
                    "version": 1,
                    "kind": "scratchpad_retrieve",
                    "record": record,
                }
            )
        return tuple(recalled)

    def sync_scratchpad(self, content: str, *, source_event_id: str) -> None:
        """Commit a complete model-authored scratchpad after one proposal succeeds."""

        if not self.config.resolved_profile.scratchpad:
            return
        if len(content) > SCRATCHPAD_FILE_CAP:
            raise ValueError(f"scratchpad exceeds {SCRATCHPAD_FILE_CAP} characters")
        if not source_event_id.strip():
            raise ValueError("source_event_id must be non-empty")
        if content == self._scratchpad:
            return
        self._scratchpad = content
        self._append_journal(
            {
                "version": 1,
                "kind": "scratchpad_update",
                "source_event_id": source_event_id,
                "content": content,
            }
        )

    def observe(self, result: EvolutionResult) -> None:
        """Write a result only after the sandbox evaluation is durably recorded."""

        if self._memory is None:
            return
        candidate = result.candidate
        evaluation = result.evaluation
        if candidate is None or evaluation is None:
            return
        budget = self.config.discovery_budget_count
        history = result.state.aggregate_history
        prior = next((item for item in reversed(history[:-1]) if item.accepted), None)
        prior_prefix = () if prior is None else prior.ranking[:budget]
        tested_prefix = candidate.ranking[:budget]
        delta_budget = (
            0.0 if prior is None else evaluation.recall_at_budget - prior.recall_at_budget
        )
        delta_fdr = 0.0 if prior is None else evaluation.recall_at_fdr - prior.recall_at_fdr
        record = BioReasoningRecord(
            objective=(
                "Improve Recall@Budget while preserving Recall@FDR using only "
                "gold-free virtual-cell evidence."
            ),
            round=candidate.revision,
            model_hypothesis=candidate.rationale[:2_000],
            tested_budget_prefix=tested_prefix,
            moved_into_budget=tuple(item for item in tested_prefix if item not in prior_prefix),
            moved_out_of_budget=tuple(item for item in prior_prefix if item not in tested_prefix),
            verified_observation={
                "recall_at_budget": evaluation.recall_at_budget,
                "recall_at_fdr": evaluation.recall_at_fdr,
                "cost": evaluation.cost,
                "delta_recall_at_budget": delta_budget,
                "delta_recall_at_fdr": delta_fdr,
            },
            decision="accepted" if result.accepted else "rejected",
            decision_reason=result.reason,
            implication=_implication(result.accepted, delta_budget, delta_fdr),
            artifact_refs=tuple(
                dict.fromkeys(
                    (
                        evaluation.ranking_ref,
                        *evaluation.state_evidence_refs,
                        *result.event_artifact_refs,
                    )
                )
            ),
        )
        entry = MemoryEntry(
            kind=MemoryKind.RESULT,
            content=record.model_dump_json(),
            scope=self.scope,
            provenance=MemoryProvenance(
                actor_id="bio-evolution-coordinator",
                source_event_id=(
                    result.event_artifact_refs[0]
                    if result.event_artifact_refs
                    else evaluation.ranking_ref
                ),
                artifact_ids=record.artifact_refs,
            ),
            # Evaluation aggregates are benchmark-run evidence, not general facts.
            lifetime=MemoryLifetime.RUN,
        )
        self._durable_write(entry)

    def _durable_write(self, entry: MemoryEntry) -> None:
        if self._memory is None:  # defensive; observe exits before constructing an entry
            raise RuntimeError("memory is disabled")
        entry_id = canonical_entry_id(entry)
        self._append_journal(
            {
                "version": 1,
                "kind": "write_intent",
                "entry_id": entry_id,
                "entry": entry.model_dump(mode="json"),
            }
        )
        stored_id = self._memory.write(entry)
        if stored_id != entry_id:
            raise RuntimeError("memory backend returned a non-canonical entry id")
        self._append_journal({"version": 1, "kind": "write_committed", "entry_id": entry_id})

    def _recover_uncommitted_writes(self) -> None:
        if self._memory is None:
            return
        path = self.config.journal_path
        if not path.exists() or not path.stat().st_size:
            return
        intents: dict[str, MemoryEntry] = {}
        committed: set[str] = set()
        try:
            records = read_journal_records(path)
        except JournalDecodeError as exc:
            raise ValueError(f"invalid Bio memory journal at line {exc.line_number}") from exc
        for record in records:
            try:
                item = record.value
                if not isinstance(item, Mapping):
                    raise ValueError
                if item.get("run_id") != self.config.run_id:
                    continue
                if item["version"] != 1:
                    raise ValueError
                if item["kind"] == "write_intent":
                    entry = MemoryEntry.model_validate_json(json.dumps(item["entry"]))
                    if canonical_entry_id(entry) != item["entry_id"]:
                        raise ValueError
                    intents[item["entry_id"]] = entry
                elif item["kind"] == "write_committed":
                    committed.add(item["entry_id"])
                elif item["kind"] == "scratchpad_update":
                    content = str(item["content"])
                    if len(content) > SCRATCHPAD_FILE_CAP:
                        raise ValueError
                    self._scratchpad = content
                elif item["kind"] in {"memory_retrieve", "scratchpad_retrieve"}:
                    continue
                else:
                    raise ValueError
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid Bio memory journal at line {record.line_number}"
                ) from exc
        for entry_id, entry in intents.items():
            if entry_id in committed:
                # Warm process-local memory from the durable journal as well.
                warm = getattr(self._memory, "warm", None)
                if callable(warm):
                    warm(entry)
                continue
            stored_id = self._memory.write(entry)
            if stored_id != entry_id:
                raise RuntimeError("memory recovery returned a non-canonical entry id")
            self._append_journal({"version": 1, "kind": "write_committed", "entry_id": entry_id})

    def _append_journal(self, record: Mapping[str, Any]) -> None:
        path = self.config.journal_path
        path.parent.mkdir(parents=True, exist_ok=True)
        event = {"version": 1, "run_id": self.config.run_id, **dict(record)}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


_BIO_OBJECTIVE = (
    "Improve Recall@Budget while preserving Recall@FDR using only gold-free virtual-cell evidence."
)


class BioMemoryAdapter:
    """Project coordinator-verified ``EvolutionResult`` values into memory.

    The third domain producer on the ``WorkflowMemoryAdapter`` boundary: it
    carries exactly the projection rules ``BioMemorySession.observe`` applied,
    so the entries it emits are byte-identical to the previous implementation
    (same content, scope, provenance — same canonical ids).
    """

    def __init__(self, *, namespace_id: str, discovery_budget_count: int) -> None:
        if not isinstance(namespace_id, str) or not namespace_id.strip():
            raise ValueError("namespace_id must be non-empty")
        if (
            isinstance(discovery_budget_count, bool)
            or not isinstance(discovery_budget_count, int)
            or discovery_budget_count < 1
        ):
            raise ValueError("discovery_budget_count must be a positive integer")
        self._namespace_id = namespace_id
        self._budget = discovery_budget_count

    def scope(self, *, context: WorkflowMemoryContext) -> MemoryScope:
        return MemoryScope(
            namespace_id=self._namespace_id,
            task_id=context.workflow_input.input_id,
            run_id=context.run_id,
        )

    def retrieval_query(
        self,
        *,
        context: WorkflowMemoryContext,
        prompt: str,
    ) -> str:
        # Bio recall owns its domain query: it is built from ProposalContext
        # state (accepted head, revision, budget prefix) that the workflow
        # context cannot carry, so the caller supplies it fully formed.
        return prompt

    def project_output(
        self,
        output: object,
        *,
        context: WorkflowMemoryContext,
        scope: MemoryScope,
    ) -> MemoryEntry | None:
        if not isinstance(output, EvolutionResult):
            return None
        candidate = output.candidate
        evaluation = output.evaluation
        if candidate is None or evaluation is None:
            return None
        budget = self._budget
        history = output.state.aggregate_history
        prior = next((item for item in reversed(history[:-1]) if item.accepted), None)
        prior_prefix = () if prior is None else prior.ranking[:budget]
        tested_prefix = candidate.ranking[:budget]
        delta_budget = (
            0.0 if prior is None else evaluation.recall_at_budget - prior.recall_at_budget
        )
        delta_fdr = 0.0 if prior is None else evaluation.recall_at_fdr - prior.recall_at_fdr
        record = BioReasoningRecord(
            objective=_BIO_OBJECTIVE,
            round=candidate.revision,
            model_hypothesis=candidate.rationale[:2_000],
            tested_budget_prefix=tested_prefix,
            moved_into_budget=tuple(item for item in tested_prefix if item not in prior_prefix),
            moved_out_of_budget=tuple(item for item in prior_prefix if item not in tested_prefix),
            verified_observation={
                "recall_at_budget": evaluation.recall_at_budget,
                "recall_at_fdr": evaluation.recall_at_fdr,
                "cost": evaluation.cost,
                "delta_recall_at_budget": delta_budget,
                "delta_recall_at_fdr": delta_fdr,
            },
            decision="accepted" if output.accepted else "rejected",
            decision_reason=output.reason,
            implication=_implication(output.accepted, delta_budget, delta_fdr),
            artifact_refs=tuple(
                dict.fromkeys(
                    (
                        evaluation.ranking_ref,
                        *evaluation.state_evidence_refs,
                        *output.event_artifact_refs,
                    )
                )
            ),
        )
        return MemoryEntry(
            kind=MemoryKind.RESULT,
            content=record.model_dump_json(),
            scope=scope,
            provenance=MemoryProvenance(
                actor_id="bio-evolution-coordinator",
                source_event_id=(
                    output.event_artifact_refs[0]
                    if output.event_artifact_refs
                    else evaluation.ranking_ref
                ),
                artifact_ids=record.artifact_refs,
            ),
            # Evaluation aggregates are benchmark-run evidence, not general facts.
            lifetime=MemoryLifetime.RUN,
        )


def _implication(accepted: bool, delta_budget: float, delta_fdr: float) -> str:
    if accepted:
        return (
            "Retain this tested prefix as the new head; use its verified gains as the "
            "baseline for the next controlled revision."
        )
    if delta_fdr < 0:
        return "Do not repeat this prefix; it weakened the Recall@FDR guardrail."
    if delta_budget <= 0:
        return "Do not repeat this prefix; it did not improve Recall@Budget."
    return "Do not repeat this prefix; the coordinator rejected it under the fixed policy."


__all__ = ["BioMemoryAdapter", "BioMemoryConfig", "BioMemorySession", "BioReasoningRecord"]
