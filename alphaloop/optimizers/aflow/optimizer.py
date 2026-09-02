"""Bounded official-AFlow implementation of AlphaLoop's WorkflowOptimizer seam."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Generic, TypeVar

from alphaloop.optimization.contracts import (
    SearchTrialFeedback,
    WorkflowCandidateProposal,
    WorkflowOptimizationBudget,
    WorkflowTrialEvaluator,
)
from alphaloop.optimizers.aflow.contracts import (
    AFlowArtifactAdapter,
    AFlowEvaluation,
    AFlowSearchRecord,
)
from alphaloop.optimizers.aflow.search import run_aflow_search
from alphaloop.optimizers.aflow.upstream import AFlowAdapterError
from alphaloop.optimizers.capabilities import OptimizerCapabilities
from alphaloop.optimizers.registry import OptimizerSpec
from alphaloop.ports.sampling import MessageLLM

CandidateT = TypeVar("CandidateT")


class AFlowWorkflowOptimizer(Generic[CandidateT]):
    """Use official AFlow search with a provider-owned Workflow artifact adapter."""

    method_id = "aflow"

    def __init__(
        self,
        *,
        artifact_adapter: AFlowArtifactAdapter[CandidateT],
        aflow_root: str | Path,
        optimizer_llm: MessageLLM,
        workspace: str | Path,
        rounds: int = 8,
        sample: int = 4,
        validation_rounds: int = 1,
        check_convergence: bool = False,
        proposal_attempt_limit: int = 10,
    ) -> None:
        self._artifact_adapter = artifact_adapter
        self._aflow_root = aflow_root
        self._optimizer_llm = optimizer_llm
        self._workspace = workspace
        self._rounds = rounds
        self._sample = sample
        self._validation_rounds = validation_rounds
        self._check_convergence = check_convergence
        self._proposal_attempt_limit = proposal_attempt_limit

    def optimize(
        self,
        incumbent: CandidateT,
        *,
        budget: WorkflowOptimizationBudget,
        evaluate_trial: WorkflowTrialEvaluator[CandidateT],
    ) -> WorkflowCandidateProposal:
        """Search within the controller's execution budget and return one proposal."""

        self._artifact_adapter.validate_artifact(incumbent)
        if not isinstance(budget, WorkflowOptimizationBudget):
            raise TypeError("budget must be a WorkflowOptimizationBudget")
        if (
            isinstance(self._validation_rounds, bool)
            or not isinstance(self._validation_rounds, int)
            or self._validation_rounds <= 0
        ):
            raise ValueError("validation_rounds must be a positive integer")
        if isinstance(self._rounds, bool) or not isinstance(self._rounds, int):
            raise TypeError("rounds must be an integer")
        if self._rounds <= 0:
            raise ValueError("rounds must be positive")

        remaining = budget.max_trials - evaluate_trial.trials_used
        affordable_rounds = remaining // self._validation_rounds - 1
        if affordable_rounds < 1:
            minimum = 2 * self._validation_rounds
            raise AFlowAdapterError(
                f"AFlow requires at least {minimum} trials for one incumbent and one child "
                f"measurement; {remaining} remain"
            )
        rounds = min(self._rounds, affordable_rounds)
        trial_evidence: list[SearchTrialFeedback] = []
        trial_errors: list[Exception] = []

        def evaluate(candidate: CandidateT, candidate_id: str) -> AFlowEvaluation:
            try:
                evidence = evaluate_trial.evaluate(candidate, candidate_id=candidate_id)
                if not isinstance(evidence, SearchTrialFeedback):
                    raise TypeError("WorkflowTrialEvaluator must return SearchTrialFeedback")
                trial_evidence.append(evidence)
                return AFlowEvaluation(
                    candidate_id=evidence.candidate_id,
                    proposal_label=candidate_id,
                    score=evidence.score,
                    avg_cost=evidence.cost_seconds,
                    total_cost=evidence.cost_seconds,
                )
            except Exception as exc:
                error = AFlowAdapterError(f"AFlow trial {candidate_id!r} failed: {exc}")
                trial_errors.append(error)
                raise error from exc

        search = run_aflow_search(
            incumbent,
            evaluate,
            artifact_adapter=self._artifact_adapter,
            aflow_root=self._aflow_root,
            optimizer_llm=self._optimizer_llm,
            workspace=self._workspace,
            rounds=rounds,
            sample=self._sample,
            validation_rounds=self._validation_rounds,
            check_convergence=self._check_convergence,
            proposal_attempt_limit=self._proposal_attempt_limit,
        )
        if trial_errors:
            # Official AFlow catches callback exceptions at its outer-round boundary.
            # Restore the controller-visible failure instead of misreporting a failed
            # trial as a normal unchanged incumbent.
            raise trial_errors[0]
        _validate_search_evidence(search.records, trial_evidence)
        measured_children = [
            record for record in search.records if record.round_index > 1 and record.scores
        ]
        if not measured_children:
            errors = [record.error for record in search.records if record.error]
            detail = errors[-1] if errors else "no child evaluation evidence"
            raise AFlowAdapterError(f"AFlow produced no measured child artifact: {detail}")
        best_digest = self._artifact_adapter.artifact_digest(search.best_candidate)
        if best_digest not in {evidence.artifact_digest for evidence in trial_evidence}:
            raise AFlowAdapterError("AFlow selected an artifact without controller trial evidence")
        best_record = next(
            (
                record
                for record in reversed(search.records)
                if record.candidate_digest == best_digest and record.scores
            ),
            None,
        )
        if best_record is None:
            raise AFlowAdapterError("AFlow selected an artifact without a measured round record")
        change = best_record.change
        mutation_record = {
            "round": best_record.round_index,
            "parent_round": best_record.parent_round,
            "parent_digest": best_record.parent_digest,
            "kind": change.kind if change is not None else "no_change",
            "paths": list(change.paths) if change is not None else [],
        }
        rounds_run = sum(record.round_index > 1 for record in search.records)
        return WorkflowCandidateProposal(
            method_id=self.method_id,
            parent_workflow_digest=self._artifact_adapter.artifact_digest(incumbent),
            candidate_config=search.best_candidate,
            mutation_record=mutation_record,
            search_record={
                "rounds_requested": self._rounds,
                "rounds_planned": rounds,
                "rounds_run": rounds_run,
                "validation_rounds": self._validation_rounds,
                "trial_count": len(trial_evidence),
                "initial_score": search.initial_score,
                "best_score": search.best_score,
                "aflow_source_digest": search.upstream_digest,
                "workspace": str(search.workspace),
                "records": [asdict(record) for record in search.records],
                "trial_evidence": [asdict(evidence) for evidence in trial_evidence],
            },
        )


def aflow_optimizer_spec(*, media_type: str = "application/json") -> OptimizerSpec:
    """Declare AFlow's serialized-Workflow capability without naming a provider."""

    return OptimizerSpec(
        "aflow",
        "alphaloop.optimizers.aflow.optimizer:AFlowWorkflowOptimizer",
        OptimizerCapabilities(
            artifact_kinds=frozenset({"workflow"}),
            media_types=frozenset({media_type}),
            accepts_diagnostic_feedback=True,
        ),
    )


def _validate_search_evidence(
    records: tuple[AFlowSearchRecord, ...],
    trial_evidence: list[SearchTrialFeedback],
) -> None:
    """Bind every reconstructed AFlow score to its controller-issued artifact."""

    evidence_by_id = {evidence.candidate_id: evidence for evidence in trial_evidence}
    if len(evidence_by_id) != len(trial_evidence):
        raise AFlowAdapterError("AFlow reused a controller trial identity")
    for record in records:
        if len(record.trial_ids) != len(record.scores):
            raise AFlowAdapterError("AFlow round has mismatched trial identities and scores")
        for trial_id in record.trial_ids:
            evidence = evidence_by_id.get(trial_id)
            if evidence is None:
                raise AFlowAdapterError(
                    f"AFlow round references unknown controller trial {trial_id!r}"
                )
            if evidence.artifact_digest != record.candidate_digest:
                raise AFlowAdapterError(
                    f"AFlow trial {trial_id!r} does not match its round artifact"
                )


__all__ = ["AFlowWorkflowOptimizer", "aflow_optimizer_spec"]
