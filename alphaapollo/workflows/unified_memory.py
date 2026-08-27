"""Single-class memory producer dispatching on the output's own type (#347)."""

from __future__ import annotations

from collections.abc import Mapping

from alphaapollo.common.execution.bio.evolution import EvolutionResult
from alphaapollo.evolving.memory import MemoryEntry, MemoryScope
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.bio_memory import BioMemoryAdapter
from alphaapollo.workflows.memory_adapter import WorkflowMemoryContext
from alphaapollo.workflows.robotics_memory import RoboticsMemoryAdapter
from alphaapollo.workflows.verification_memory import VerificationMemoryAdapter


class UnifiedMemoryAdapter:
    """One adapter over the three domain projections.

    Trust table — an output becomes memory only through its domain authority:

    - ``VerificationResult``: a verifier verdict with a bound candidate (Math).
    - ``AgentResult``: an environment-authored terminal transition with an
      explicit boolean success (Robotics).
    - ``EvolutionResult``: a coordinator-verified evaluation (Bio), and only
      when the discovery budget is configured — without it Bio outputs fail
      closed rather than being projected with a guessed budget.
    - Anything else: no write.

    Projection rules are delegated to the single-domain adapters, so the
    entries this class emits are byte-identical to theirs under the same
    scope. What it unifies is the dispatch (one configured name instead of one
    adapter per domain) and the scope scheme: ``scope()`` also serves
    retrieval, where no output exists to dispatch on, so entries live under
    the workflow-generic ``workflow:<name>`` namespace — Robotics and Bio
    entries move off their domain namespaces when a run opts in.
    """

    def __init__(
        self,
        *,
        cross_run: bool = False,
        bio_discovery_budget_count: int | None = None,
    ) -> None:
        self._cross_run = bool(cross_run)
        # Delegates carry the flag so the entries they project switch lifetime
        # with it (#340); the unified scope below owns the task-id switch.
        self._verification = VerificationMemoryAdapter(cross_run=cross_run)
        self._robotics = RoboticsMemoryAdapter(cross_run=cross_run)
        self._bio = (
            None
            if bio_discovery_budget_count is None
            else BioMemoryAdapter(
                namespace_id="alphaapollo-bio",
                discovery_budget_count=bio_discovery_budget_count,
                cross_run=cross_run,
            )
        )

    def scope(self, *, context: WorkflowMemoryContext) -> MemoryScope:
        task_id = (
            context.workflow_input.input_id
            if self._cross_run
            else f"{context.workflow_input.input_id}:branch-{context.branch_index}"
        )
        return MemoryScope(
            namespace_id=f"workflow:{context.workflow_name}",
            task_id=task_id,
            run_id=context.run_id,
        )

    def retrieval_query(
        self,
        *,
        context: WorkflowMemoryContext,
        prompt: str,
    ) -> str:
        return (
            f"{context.workflow_input.problem}\nworkflow step {context.step_id}\n{prompt[-4_000:]}"
        )

    def project_output(
        self,
        output: object,
        *,
        context: WorkflowMemoryContext,
        scope: MemoryScope,
    ) -> MemoryEntry | None:
        if isinstance(output, VerificationResult):
            return self._verification.project_output(output, context=context, scope=scope)
        if isinstance(output, AgentResult):
            # Terminal shape alone is not robotics authority. The default
            # (tool) environment also ends episodes with done=True and a
            # boolean success — budget exhaustion returns success=False — so a
            # Math run with tools would otherwise be projected as a robotics
            # outcome by this branch. Require the environment-authored episode
            # identity that only robotics initializations carry: the validated
            # task payload's benchmark, recorded by the runtime under
            # metadata['environment_init'].
            metadata = output.metadata if isinstance(output.metadata, Mapping) else {}
            initialization = metadata.get("environment_init")
            if not isinstance(initialization, Mapping) or not initialization.get("benchmark"):
                return None
            return self._robotics.project_output(output, context=context, scope=scope)
        if isinstance(output, EvolutionResult):
            if self._bio is None:
                return None
            return self._bio.project_output(output, context=context, scope=scope)
        return None


__all__ = ["UnifiedMemoryAdapter"]
