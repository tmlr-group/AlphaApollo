"""Project evaluated Math candidates into the shared alphacore memory contract."""

from __future__ import annotations

import json
import math

from alphacore.memory import (
    MemoryEntry,
    MemoryKind,
    MemoryLifetime,
    MemoryProvenance,
    MemoryScope,
)

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.workflows.memory._math.evidence import _scalar_metadata
from alphaapollo.workflows.memory._math.settings import math_search_name
from alphaapollo.workflows.memory.adapter import WorkflowMemoryContext


class MathMemoryAdapter:
    """Project evaluated Math candidates into the shared memory contract."""

    def __init__(self, *, cross_run: bool = False) -> None:
        self._cross_run = bool(cross_run)

    def scope(self, *, context: WorkflowMemoryContext) -> MemoryScope:
        math_search_name(context.workflow_name)
        task_id = (
            context.workflow_input.input_id
            if self._cross_run
            else f"{context.workflow_input.input_id}:branch-{context.branch_index}"
        )
        return MemoryScope(
            namespace_id=f"math:{context.workflow_name}",
            task_id=task_id,
            run_id=context.run_id,
        )

    def retrieval_query(
        self,
        *,
        context: WorkflowMemoryContext,
        prompt: str,
    ) -> str:
        return f"{context.workflow_input.problem}\n{context.step_id}\n{prompt[-4_000:]}"

    def project_output(
        self,
        output: object,
        *,
        context: WorkflowMemoryContext,
        scope: MemoryScope,
    ) -> MemoryEntry | None:
        if not isinstance(output, AgentResult) or not output.turns:
            return None
        transition = output.turns[-1].environment_transition
        reward = math.fsum(turn.environment_transition.reward for turn in output.turns)
        metadata = _scalar_metadata(transition.metadata)
        event_id = metadata.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            event_id = output.task_id
        record = {
            "schema_version": 1,
            "workflow_name": context.workflow_name,
            "input_id": context.workflow_input.input_id,
            "branch_index": context.branch_index,
            "step_id": context.step_id,
            "candidate_id": output.task_id,
            "reward": reward,
            "success": transition.success,
            "termination_reason": transition.termination_reason,
            "solution": output.final_text,
            "terminal_metrics": metadata,
        }
        return MemoryEntry(
            kind=MemoryKind.RESULT if transition.success else MemoryKind.FAILURE,
            content=json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            scope=scope,
            provenance=MemoryProvenance(
                actor_id="math-environment",
                source_event_id=event_id,
                artifact_ids=(output.task_id,),
            ),
            lifetime=MemoryLifetime.PERSISTENT if self._cross_run else MemoryLifetime.RUN,
        )
