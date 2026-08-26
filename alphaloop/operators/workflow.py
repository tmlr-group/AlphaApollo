"""Central validation for optimizer-proposed Workflow configuration changes."""

from __future__ import annotations

from dataclasses import dataclass, fields

from alphaapollo.workflows.config import RunConfig, WorkflowConfig
from alphaapollo.workflows.resources import validate_composition_config

_WORKFLOW_FIELD_PATHS = frozenset(f"workflow.{item.name}" for item in fields(WorkflowConfig))


@dataclass(frozen=True, slots=True)
class WorkflowMutationPolicy:
    """Controller-owned allowlist for top-level WorkflowConfig fields."""

    allowed_fields: frozenset[str]

    def __post_init__(self) -> None:
        if not isinstance(self.allowed_fields, frozenset):
            raise TypeError("allowed_fields must be a frozenset")
        unknown = self.allowed_fields - _WORKFLOW_FIELD_PATHS
        if unknown:
            raise ValueError(f"unknown Workflow mutation fields: {sorted(unknown)}")


def validate_workflow_candidate(
    incumbent: RunConfig,
    candidate: RunConfig,
    policy: WorkflowMutationPolicy,
) -> None:
    """Reject fixed-envelope or disallowed Workflow changes before execution."""

    if not isinstance(incumbent, RunConfig) or not isinstance(candidate, RunConfig):
        raise TypeError("incumbent and candidate must be RunConfig instances")

    fixed_changes = [
        item.name
        for item in fields(RunConfig)
        if item.name != "workflow"
        and getattr(incumbent, item.name) != getattr(candidate, item.name)
    ]
    if fixed_changes:
        raise ValueError(f"candidate changes frozen RunConfig fields: {fixed_changes}")

    workflow_changes = {
        f"workflow.{item.name}"
        for item in fields(WorkflowConfig)
        if getattr(incumbent.workflow, item.name) != getattr(candidate.workflow, item.name)
    }
    disallowed = workflow_changes - policy.allowed_fields
    if disallowed:
        raise ValueError(f"candidate changes disallowed Workflow fields: {sorted(disallowed)}")
    validate_composition_config(candidate)


__all__ = ["WorkflowMutationPolicy", "validate_workflow_candidate"]
