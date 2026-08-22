"""Fixed controller for one versioned prompt mutation."""

from __future__ import annotations

from alphaloop.optimization.contracts import (
    ExecutionEvidence,
    OptimizationResult,
    PromptOperator,
    ReasoningModuleAdapter,
    ReasoningModuleVersion,
)
from alphaloop.optimization.gate import gate_decision


class PromptOptimizationController:
    """Propose a text patch, materialize a child, and retain or roll it back."""

    def __init__(self, operator: PromptOperator, adapter: ReasoningModuleAdapter) -> None:
        self._operator = operator
        self._adapter = adapter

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
        try:
            evidence = self._adapter.evaluate(version, candidate_id)
        except Exception as exc:  # noqa: BLE001 - experiment boundary must fail closed
            return ExecutionEvidence(
                candidate_id=candidate_id,
                status="failed",
                workflow_digest=version.workflow_digest,
                error=f"{type(exc).__name__}: {exc}",
            )
        if evidence.candidate_id != candidate_id:
            raise ValueError(f"adapter returned {evidence.candidate_id!r} for {candidate_id!r}")
        if evidence.workflow_digest != version.workflow_digest:
            raise ValueError("evaluation evidence does not match the requested module version")
        return evidence
