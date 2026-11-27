"""Reasoning-oriented memory for verified Apollo-Bio ranking experiments.

The external model may propose a hypothesis, but only this coordinator writes
memory after the sandbox evaluator has returned an aggregate result. Raw model
turns, tool logs, hidden labels, and telemetry are deliberately excluded.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from alphacore.memory import (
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
    WorkingMemory,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.domains.bio.runtime.evolution import EvolutionResult, ProposalContext
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.config import MemoryConfig
from alphaapollo.workflows.memory import WorkflowMemorySession
from alphaapollo.workflows.memory.adapter import WorkflowMemoryContext
from alphaapollo.workflows.memory.profiles import NAMED_PROFILES, MemoryProfile
from alphaapollo.workflows.memory.scratchpad import SCRATCHPAD_FILE_CAP, bounded_scratchpad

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
    cross_run: bool = False
    persistent_backend: str | None = None
    persistent_config: Mapping[str, Any] | None = None

    @model_validator(mode="after")
    def _mode_owns_backend_configuration(self) -> BioMemoryConfig:
        configured = self.persistent_backend is not None or self.persistent_config is not None
        if self.mode is not MemoryMode.PERSISTENT and configured:
            raise ValueError("persistent backend configuration requires mode='persistent'")
        if self.cross_run and self.mode is not MemoryMode.PERSISTENT:
            raise ValueError("cross_run requires mode='persistent'")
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
    """Bio calling conventions over the one Workflow memory engine.

    A thin facade: projection lives in :class:`BioMemoryAdapter`, and storage,
    two-phase journaling, run-scoped recovery, and retrieval live in
    :class:`WorkflowMemorySession` — the same single implementation Math and
    Robotics use, instead of a parallel copy of the same machinery.
    """

    _BRANCH_INDEX = 0
    _OBSERVE_STEP = "evolve"
    _RECALL_STEP = "proposal"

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
            self._session: WorkflowMemorySession | None = None
            return
        if config.mode is MemoryMode.PERSISTENT and memory is not None:
            raise ValueError("mode='persistent' must resolve its backend through the registry")
        tiered: TieredMemory | None = None
        if memory is not None:
            if isinstance(memory, TieredMemory):
                tiered = memory
            elif isinstance(memory, WorkingMemory):
                tiered = TieredMemory(
                    working=memory,
                    default_tiers=config.resolved_profile.tier_names,
                )
            elif isinstance(memory, SharedMemory):
                tiered = TieredMemory(
                    persistent=memory,
                    default_tiers=config.resolved_profile.tier_names,
                )
            else:
                raise TypeError("injected bio memory must implement SharedMemory")
        self._input = WorkflowInput(input_id=config.task_id, problem=_BIO_OBJECTIVE)
        self._session = WorkflowMemorySession(
            MemoryConfig(
                # Injection-only: the BioMemoryAdapter below is the projector;
                # the canonical runtime configuration names no adapter it
                # would not honor.
                adapter=None,
                mode="persistent" if config.mode is MemoryMode.PERSISTENT else "working",
                top_k=config.top_k,
                profile=config.profile,
                cross_run=config.cross_run,
                persistent_backend=config.persistent_backend,
                persistent_config=config.persistent_config,
            ),
            workflow_name="bio",
            run_id=config.run_id,
            journal_path=config.journal_path,
            memory=tiered,
            backends=backends,
            adapter=BioMemoryAdapter(
                namespace_id=config.namespace_id,
                discovery_budget_count=config.discovery_budget_count,
                cross_run=config.cross_run,
            ),
        )

    def close(self) -> None:
        if self._session is not None:
            self._session.close()

    def __enter__(self) -> BioMemorySession:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        try:
            self.close()
        except BaseException:
            if exc is None:
                raise

    def recall(self, context: ProposalContext) -> tuple[Mapping[str, Any], ...]:
        """Return structured evidence for ephemeral prompt transformation."""

        if self._session is None:
            return ()
        head = context.accepted_head
        prefix = head.ranking[: self.config.discovery_budget_count]
        query = (
            f"improve {self.config.task_id} after round {head.revision}; "
            f"accepted discovery prefix {' '.join(prefix)}"
        )
        entries, _ = self._session.recall(
            self._input,
            branch_index=self._BRANCH_INDEX,
            step_id=self._RECALL_STEP,
            prompt=query,
        )
        recalled: list[Mapping[str, Any]] = []
        for entry in entries:
            try:
                value = json.loads(entry.content)
            except json.JSONDecodeError:
                continue
            if isinstance(value, Mapping):
                recalled.append(dict(value))
        if self.config.resolved_profile.scratchpad:
            raw = self._session.scratchpad_content(
                input_id=self.config.task_id,
                branch_index=self._BRANCH_INDEX,
            )
            scratchpad, truncated = bounded_scratchpad(raw)
            recalled.append(
                {
                    "schema_version": 1,
                    "domain": "branch_scratchpad",
                    "content": scratchpad,
                    "truncated": truncated,
                    "trust": "model-authored own notes; not verified evidence",
                }
            )
        return tuple(recalled)

    def sync_scratchpad(self, content: str, *, source_event_id: str) -> None:
        """Commit a complete model-authored scratchpad after one proposal succeeds."""

        if self._session is None:
            return
        if not self.config.resolved_profile.scratchpad:
            return
        if len(content) > SCRATCHPAD_FILE_CAP:
            raise ValueError(f"scratchpad exceeds {SCRATCHPAD_FILE_CAP} characters")
        if not source_event_id.strip():
            raise ValueError("source_event_id must be non-empty")
        self._session.sync_scratchpad(
            input_id=self.config.task_id,
            branch_index=self._BRANCH_INDEX,
            step_id=source_event_id,
            content=content,
        )

    def observe(self, result: EvolutionResult) -> None:
        """Write a result only after the sandbox evaluation is durably recorded."""

        if self._session is None:
            return
        self._session.observe_output(
            self._input,
            branch_index=self._BRANCH_INDEX,
            step_id=self._OBSERVE_STEP,
            output=result,
        )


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

    def __init__(
        self,
        *,
        namespace_id: str,
        discovery_budget_count: int,
        cross_run: bool = False,
    ) -> None:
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
        # Bio's task_id is already run-stable, so cross_run only switches the
        # lifetime (#340); the scope is unchanged either way.
        self._cross_run = bool(cross_run)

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
            # Run evidence by default; explicit per-run cross-run evidence when
            # the deployment opts in (#340).
            lifetime=MemoryLifetime.PERSISTENT if self._cross_run else MemoryLifetime.RUN,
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
