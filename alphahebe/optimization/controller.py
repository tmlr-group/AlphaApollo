"""Fixed controller for one versioned prompt mutation."""

from __future__ import annotations

from typing import Any

from alphahebe.evaluation import SearchTrialFeedback
from alphahebe.optimization.contracts import (
    ArtifactEvaluator,
    ExecutionEvidence,
    OptimizationResult,
    PromptOperator,
    ReasoningModuleAdapter,
    ReasoningModuleVersion,
    WorkflowCandidateProposal,
    WorkflowOptimizationBudget,
    WorkflowOptimizationResult,
    WorkflowOptimizer,
    WorkflowReasoningModuleAdapter,
)
from alphahebe.optimization.gate import gate_decision


class PromptOptimizationController:
    """Propose a text patch, materialize a child, and retain or roll it back."""

    def __init__(
        self,
        operator: PromptOperator,
        adapter: ReasoningModuleAdapter,
        *,
        promotion_evaluator: ArtifactEvaluator | None = None,
    ) -> None:
        self._operator = operator
        self._adapter = adapter
        self._promotion_evaluator = promotion_evaluator or _legacy_evaluator(adapter)

    def run(self, incumbent_version: ReasoningModuleVersion) -> OptimizationResult:
        incumbent_text = self._adapter.read_prompt(incumbent_version, self._operator.target)
        proposal = self._operator.propose(incumbent_text)
        if proposal.patch.target != self._operator.target:
            raise ValueError("operator returned a patch for a different prompt target")

        candidate_version = self._adapter.materialize(
            incumbent_version,
            proposal.patch,
            "candidate",
        )
        incumbent = self._evaluate(incumbent_version, "incumbent")
        candidate = self._evaluate(candidate_version, "candidate")
        selected, reason = gate_decision(incumbent, candidate)
        selected_version = candidate_version if selected == "candidate" else incumbent_version
        return OptimizationResult(
            selected=selected,
            selected_version=selected_version,
            reason=reason,
            proposal=proposal,
            incumbent_version=incumbent_version,
            candidate_version=candidate_version,
            incumbent=incumbent,
            candidate=candidate,
        )

    def _evaluate(
        self,
        version: ReasoningModuleVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        return _evaluate_version(self._promotion_evaluator, version, candidate_id)


class WorkflowTrialBudgetExceeded(RuntimeError):
    """Raised before a trial that would exceed its execution-count budget."""


class _MeteredWorkflowTrialEvaluator:
    """Validate, materialize, and execute search trials through one shared path."""

    def __init__(
        self,
        *,
        incumbent_version: ReasoningModuleVersion,
        incumbent_config: Any,
        adapter: WorkflowReasoningModuleAdapter,
        search_evaluator: ArtifactEvaluator,
        budget: WorkflowOptimizationBudget,
        mutation_policy: object,
    ) -> None:
        self._incumbent_version = incumbent_version
        self._incumbent_config = incumbent_config
        self._adapter = adapter
        self._search_evaluator = search_evaluator
        self._budget = budget
        self._mutation_policy = mutation_policy
        self._trials_used = 0

    @property
    def trials_used(self) -> int:
        return self._trials_used

    def evaluate(self, candidate: Any, *, candidate_id: str) -> SearchTrialFeedback:
        self._adapter.validate_candidate(
            self._incumbent_config,
            candidate,
            self._mutation_policy,
        )
        if self._trials_used >= self._budget.max_trials:
            raise WorkflowTrialBudgetExceeded(
                f"Workflow trial budget exhausted ({self._budget.max_trials})"
            )
        self._trials_used += 1
        execution_id = f"trial-{self._trials_used:06d}-{candidate_id}"
        version = _materialize_validated_workflow(
            self._adapter,
            self._incumbent_version,
            candidate,
            execution_id,
        )
        evidence = _evaluate_version(self._search_evaluator, version, execution_id)
        return SearchTrialFeedback.from_execution(evidence)


class WorkflowOptimizationController:
    """Run one optimizer behind fixed validation, execution, and promotion authority."""

    def __init__(
        self,
        optimizer: WorkflowOptimizer,
        adapter: WorkflowReasoningModuleAdapter,
        *,
        budget: WorkflowOptimizationBudget,
        mutation_policy: object,
        search_evaluator: ArtifactEvaluator | None = None,
        promotion_evaluator: ArtifactEvaluator | None = None,
    ) -> None:
        method_id = optimizer.method_id
        if not isinstance(method_id, str) or not method_id.strip():
            raise ValueError("optimizer.method_id must be a non-empty string")
        self._optimizer = optimizer
        self._method_id = method_id
        self._adapter = adapter
        self._search_evaluator = search_evaluator or _legacy_evaluator(adapter)
        self._promotion_evaluator = promotion_evaluator or _legacy_evaluator(adapter)
        self._budget = budget
        self._mutation_policy = mutation_policy

    def run(self, incumbent_version: ReasoningModuleVersion) -> WorkflowOptimizationResult:
        incumbent_config = self._adapter.read_config(incumbent_version)
        if self._adapter.candidate_digest(incumbent_config) != incumbent_version.workflow_digest:
            raise ValueError("incumbent candidate does not match its module version")

        trials = _MeteredWorkflowTrialEvaluator(
            incumbent_version=incumbent_version,
            incumbent_config=incumbent_config,
            adapter=self._adapter,
            search_evaluator=self._search_evaluator,
            budget=self._budget,
            mutation_policy=self._mutation_policy,
        )
        try:
            proposal = self._optimizer.optimize(
                incumbent_config,
                budget=self._budget,
                evaluate_trial=trials,
            )
        except WorkflowTrialBudgetExceeded as exc:
            return self._rejected(
                incumbent_version,
                reason="trial_budget_exhausted",
                error=str(exc),
                trial_count=trials.trials_used,
            )
        except Exception as exc:  # noqa: BLE001 - optimizer boundary fails closed
            return self._rejected(
                incumbent_version,
                reason="optimizer_failed",
                error=f"{type(exc).__name__}: {exc}",
                trial_count=trials.trials_used,
            )

        invalid = self._proposal_error(incumbent_version, incumbent_config, proposal)
        if invalid is not None:
            return self._rejected(
                incumbent_version,
                reason="invalid_proposal",
                error=invalid,
                proposal=(proposal if isinstance(proposal, WorkflowCandidateProposal) else None),
                trial_count=trials.trials_used,
            )
        try:
            candidate_digest = self._adapter.candidate_digest(proposal.candidate_config)
        except Exception as exc:  # noqa: BLE001 - provider identity boundary fails closed
            return self._rejected(
                incumbent_version,
                reason="invalid_proposal",
                error=f"{type(exc).__name__}: {exc}",
                proposal=proposal,
                trial_count=trials.trials_used,
            )
        if candidate_digest == incumbent_version.workflow_digest:
            return self._rejected(
                incumbent_version,
                reason="no_change",
                error="candidate Workflow digest is unchanged",
                proposal=proposal,
                workflow_digest=candidate_digest,
                trial_count=trials.trials_used,
            )

        try:
            candidate_version = _materialize_validated_workflow(
                self._adapter,
                incumbent_version,
                proposal.candidate_config,
                "candidate",
            )
        except Exception as exc:  # noqa: BLE001 - materialization boundary fails closed
            return self._rejected(
                incumbent_version,
                reason="materialization_failed",
                error=f"{type(exc).__name__}: {exc}",
                proposal=proposal,
                workflow_digest=candidate_digest,
                trial_count=trials.trials_used,
            )
        incumbent = _evaluate_workflow_version(
            self._promotion_evaluator, incumbent_version, "incumbent"
        )
        candidate = _evaluate_workflow_version(
            self._promotion_evaluator, candidate_version, "candidate"
        )
        selected, reason = gate_decision(incumbent, candidate)
        return WorkflowOptimizationResult(
            selected=selected,
            selected_version=(candidate_version if selected == "candidate" else incumbent_version),
            reason=reason,
            method_id=self._method_id,
            proposal=proposal,
            incumbent_version=incumbent_version,
            candidate_version=candidate_version,
            incumbent=incumbent,
            candidate=candidate,
            trial_count=trials.trials_used,
        )

    def _proposal_error(
        self,
        incumbent_version: ReasoningModuleVersion,
        incumbent_config: Any,
        proposal: object,
    ) -> str | None:
        if not isinstance(proposal, WorkflowCandidateProposal):
            return "optimizer did not return a WorkflowCandidateProposal"
        if proposal.method_id != self._method_id:
            return "proposal method_id does not match the selected optimizer"
        if proposal.parent_workflow_digest != incumbent_version.workflow_digest:
            return "proposal is stale for the incumbent Workflow"
        try:
            self._adapter.validate_candidate(
                incumbent_config,
                proposal.candidate_config,
                self._mutation_policy,
            )
        except Exception as exc:  # noqa: BLE001 - validation boundary is recorded
            return f"{type(exc).__name__}: {exc}"
        return None

    def _rejected(
        self,
        incumbent_version: ReasoningModuleVersion,
        *,
        reason: str,
        error: str,
        proposal: WorkflowCandidateProposal | None = None,
        workflow_digest: str | None = None,
        trial_count: int,
    ) -> WorkflowOptimizationResult:
        return WorkflowOptimizationResult(
            selected="incumbent",
            selected_version=incumbent_version,
            reason=reason,
            method_id=self._method_id,
            proposal=proposal,
            incumbent_version=incumbent_version,
            candidate=ExecutionEvidence(
                candidate_id="candidate",
                status="failed",
                workflow_digest=workflow_digest,
                error=error,
            ),
            trial_count=trial_count,
        )


def _evaluate_version(
    evaluator: ArtifactEvaluator,
    version: ReasoningModuleVersion,
    candidate_id: str,
) -> ExecutionEvidence:
    try:
        evidence = evaluator.evaluate(version, candidate_id)
    except Exception as exc:  # noqa: BLE001 - experiment boundary must fail closed
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="failed",
            workflow_digest=version.artifact_digest,
            error=f"{type(exc).__name__}: {exc}",
        )
    if evidence.candidate_id != candidate_id:
        raise ValueError(f"adapter returned {evidence.candidate_id!r} for {candidate_id!r}")
    if evidence.artifact_digest != version.artifact_digest:
        raise ValueError("evaluation evidence does not match the requested module version")
    return evidence


def _materialize_validated_workflow(
    adapter: WorkflowReasoningModuleAdapter,
    parent: ReasoningModuleVersion,
    candidate: Any,
    candidate_id: str,
) -> ReasoningModuleVersion:
    """Materialize one child and prove it still names the validated candidate."""

    expected_digest = adapter.candidate_digest(candidate)
    version = adapter.materialize_workflow(parent, candidate, candidate_id)
    if not isinstance(version, ReasoningModuleVersion):
        raise TypeError("materialize_workflow must return a ReasoningModuleVersion")
    if version.parent_version_id != parent.version_id:
        raise ValueError("materialized Workflow version has the wrong parent")
    if version.workflow_digest != expected_digest:
        raise ValueError("materialized Workflow version has the wrong digest")
    resolved = adapter.read_config(version)
    if resolved != candidate:
        raise ValueError("materialized artifact does not match the validated candidate")
    if adapter.candidate_digest(resolved) != expected_digest:
        raise ValueError("materialized artifact has the wrong digest")
    return version


def _evaluate_workflow_version(
    evaluator: ArtifactEvaluator,
    version: ReasoningModuleVersion,
    candidate_id: str,
) -> ExecutionEvidence:
    """Convert malformed adapter evidence into failed promotion evidence."""

    try:
        return _evaluate_version(evaluator, version, candidate_id)
    except Exception as exc:  # noqa: BLE001 - Workflow promotion must fail closed
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="failed",
            workflow_digest=version.artifact_digest,
            error=f"{type(exc).__name__}: {exc}",
        )


def _legacy_evaluator(adapter: object) -> ArtifactEvaluator:
    """Keep old integrations working while new compositions inject authority explicitly."""

    evaluate = getattr(adapter, "evaluate", None)
    if not callable(evaluate):
        raise TypeError("an explicit evaluator is required")
    return adapter  # type: ignore[return-value]
