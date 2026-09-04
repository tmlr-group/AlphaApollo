"""Fixed controller for one versioned prompt mutation."""

from __future__ import annotations

import re
from typing import Any

from alphahebe.artifacts import (
    ArtifactVersion,
    PromptArtifactAdapter,
    PromptPatch,
    WorkflowArtifactAdapter,
    WorkflowCandidateProposal,
)
from alphahebe.control.contracts import (
    EvidenceCollector,
    PromptOptimizationResult,
    PromptSearchMethod,
    WorkflowOptimizationResult,
    WorkflowSearchMethod,
)
from alphahebe.control.promotion import gate_decision
from alphahebe.evidence import ExecutionEvidence, SearchTrialFeedback
from alphahebe.search import TrialBudget

_TRIAL_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class PromptOptimizationController:
    """Propose a text patch, materialize a child, and retain or roll it back."""

    def __init__(
        self,
        method: PromptSearchMethod,
        adapter: PromptArtifactAdapter,
        *,
        promotion_collector: EvidenceCollector,
    ) -> None:
        self._method = method
        self._adapter = adapter
        self._promotion_collector = promotion_collector

    def run(self, incumbent_version: ArtifactVersion) -> PromptOptimizationResult:
        incumbent_text = self._adapter.read_prompt(incumbent_version, self._method.target)
        proposal = self._method.propose(incumbent_text)
        if proposal.patch.target != self._method.target:
            raise ValueError("method returned a patch for a different prompt target")

        candidate_version = _materialize_prompt_candidate(
            self._adapter,
            incumbent_version,
            proposal.patch,
            "candidate",
        )
        incumbent = self._collect(incumbent_version, "incumbent")
        candidate = self._collect(candidate_version, "candidate")
        selected, reason = gate_decision(incumbent, candidate)
        selected_version = candidate_version if selected == "candidate" else incumbent_version
        return PromptOptimizationResult(
            selected=selected,
            selected_version=selected_version,
            reason=reason,
            proposal=proposal,
            incumbent_version=incumbent_version,
            candidate_version=candidate_version,
            incumbent=incumbent,
            candidate=candidate,
        )

    def _collect(
        self,
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        return _collect_promotion_evidence(self._promotion_collector, version, candidate_id)


class TrialBudgetExceeded(RuntimeError):
    """Raised before a trial that would exceed its execution-count budget."""


class _MeteredSearchTrials:
    """Validate, materialize, and execute search trials through one shared path."""

    def __init__(
        self,
        *,
        incumbent_version: ArtifactVersion,
        incumbent_config: Any,
        adapter: WorkflowArtifactAdapter,
        search_collector: EvidenceCollector,
        budget: TrialBudget,
        mutation_policy: object,
    ) -> None:
        self._incumbent_version = incumbent_version
        self._incumbent_config = incumbent_config
        self._adapter = adapter
        self._search_collector = search_collector
        self._budget = budget
        self._mutation_policy = mutation_policy
        self._trials_used = 0

    @property
    def trials_used(self) -> int:
        return self._trials_used

    def run(self, candidate: Any, *, candidate_id: str) -> SearchTrialFeedback:
        if not isinstance(candidate_id, str) or not _TRIAL_LABEL.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe non-empty trial label")
        self._adapter.validate_candidate(
            self._incumbent_config,
            candidate,
            self._mutation_policy,
        )
        if self._trials_used >= self._budget.max_trials:
            raise TrialBudgetExceeded(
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
        evidence = _collect_evidence(self._search_collector, version, execution_id)
        return SearchTrialFeedback.from_execution(evidence)


class WorkflowOptimizationController:
    """Run one optimizer behind fixed validation, execution, and promotion authority."""

    def __init__(
        self,
        method: WorkflowSearchMethod,
        adapter: WorkflowArtifactAdapter,
        *,
        budget: TrialBudget,
        mutation_policy: object,
        search_collector: EvidenceCollector,
        promotion_collector: EvidenceCollector,
    ) -> None:
        method_id = method.method_id
        if not isinstance(method_id, str) or not method_id.strip():
            raise ValueError("method.method_id must be a non-empty string")
        self._method = method
        self._method_id = method_id
        self._adapter = adapter
        self._search_collector = search_collector
        self._promotion_collector = promotion_collector
        self._budget = budget
        self._mutation_policy = mutation_policy

    def run(self, incumbent_version: ArtifactVersion) -> WorkflowOptimizationResult:
        incumbent_config = self._adapter.read_config(incumbent_version)
        if self._adapter.candidate_digest(incumbent_config) != incumbent_version.artifact_digest:
            raise ValueError("incumbent candidate does not match its module version")

        trials = _MeteredSearchTrials(
            incumbent_version=incumbent_version,
            incumbent_config=incumbent_config,
            adapter=self._adapter,
            search_collector=self._search_collector,
            budget=self._budget,
            mutation_policy=self._mutation_policy,
        )
        try:
            proposal = self._method.optimize(
                incumbent_config,
                budget=self._budget,
                run_trial=trials,
            )
        except TrialBudgetExceeded as exc:
            return self._rejected(
                incumbent_version,
                reason="trial_budget_exhausted",
                error=str(exc),
                trial_count=trials.trials_used,
            )
        except Exception as exc:  # noqa: BLE001 - optimizer boundary fails closed
            return self._rejected(
                incumbent_version,
                reason="method_failed",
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
        if candidate_digest == incumbent_version.artifact_digest:
            return self._rejected(
                incumbent_version,
                reason="no_change",
                error="candidate Workflow digest is unchanged",
                proposal=proposal,
                artifact_digest=candidate_digest,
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
                artifact_digest=candidate_digest,
                trial_count=trials.trials_used,
            )
        incumbent = _collect_promotion_evidence(
            self._promotion_collector, incumbent_version, "incumbent"
        )
        candidate = _collect_promotion_evidence(
            self._promotion_collector, candidate_version, "candidate"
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
        incumbent_version: ArtifactVersion,
        incumbent_config: Any,
        proposal: object,
    ) -> str | None:
        if not isinstance(proposal, WorkflowCandidateProposal):
            return "method did not return a WorkflowCandidateProposal"
        if proposal.method_id != self._method_id:
            return "proposal method_id does not match the selected method"
        if proposal.parent_artifact_digest != incumbent_version.artifact_digest:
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
        incumbent_version: ArtifactVersion,
        *,
        reason: str,
        error: str,
        proposal: WorkflowCandidateProposal | None = None,
        artifact_digest: str | None = None,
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
                artifact_digest=artifact_digest,
                error=error,
            ),
            trial_count=trial_count,
        )


def _collect_evidence(
    collector: EvidenceCollector,
    version: ArtifactVersion,
    candidate_id: str,
) -> ExecutionEvidence:
    try:
        evidence = collector.collect(version, candidate_id)
    except Exception as exc:  # noqa: BLE001 - experiment boundary must fail closed
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="failed",
            artifact_digest=version.artifact_digest,
            error=f"{type(exc).__name__}: {exc}",
        )
    if evidence.candidate_id != candidate_id:
        raise ValueError(f"adapter returned {evidence.candidate_id!r} for {candidate_id!r}")
    if evidence.artifact_digest != version.artifact_digest:
        raise ValueError("execution evidence does not match the requested artifact version")
    return evidence


def _materialize_validated_workflow(
    adapter: WorkflowArtifactAdapter,
    parent: ArtifactVersion,
    candidate: Any,
    candidate_id: str,
) -> ArtifactVersion:
    """Materialize one child and prove it still names the validated candidate."""

    expected_digest = adapter.candidate_digest(candidate)
    version = adapter.materialize_workflow(parent, candidate, candidate_id)
    if not isinstance(version, ArtifactVersion):
        raise TypeError("materialize_workflow must return a ArtifactVersion")
    if version.parent_version_id != parent.version_id:
        raise ValueError("materialized Workflow version has the wrong parent")
    if version.artifact_digest != expected_digest:
        raise ValueError("materialized Workflow version has the wrong digest")
    resolved = adapter.read_config(version)
    if resolved != candidate:
        raise ValueError("materialized artifact does not match the validated candidate")
    if adapter.candidate_digest(resolved) != expected_digest:
        raise ValueError("materialized artifact has the wrong digest")
    return version


def _materialize_prompt_candidate(
    adapter: PromptArtifactAdapter,
    parent: ArtifactVersion,
    patch: PromptPatch,
    candidate_id: str,
) -> ArtifactVersion:
    """Materialize one prompt child and verify its lineage and text projection."""

    version = adapter.materialize(parent, patch, candidate_id)
    if not isinstance(version, ArtifactVersion):
        raise TypeError("materialize must return an ArtifactVersion")
    if version.parent_version_id != parent.version_id:
        raise ValueError("materialized prompt version has the wrong parent")
    if adapter.read_prompt(version, patch.target) != patch.after_text:
        raise ValueError("materialized prompt artifact does not contain the proposed text")
    return version


def _collect_promotion_evidence(
    collector: EvidenceCollector,
    version: ArtifactVersion,
    candidate_id: str,
) -> ExecutionEvidence:
    """Convert malformed adapter evidence into failed promotion evidence."""

    try:
        return _collect_evidence(collector, version, candidate_id)
    except Exception as exc:  # noqa: BLE001 - Workflow promotion must fail closed
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="failed",
            artifact_digest=version.artifact_digest,
            error=f"{type(exc).__name__}: {exc}",
        )
