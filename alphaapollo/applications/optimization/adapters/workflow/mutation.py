"""Central validation for optimizer-proposed Workflow configuration changes."""

from __future__ import annotations

from dataclasses import dataclass, fields

from alphaapollo.workflows.config import RoleConfig, RunConfig, WorkflowConfig
from alphaapollo.workflows.setup.composition import validate_composition_config

_WORKFLOW_FIELD_PATHS = frozenset(
    f"workflow.{item.name}" for item in fields(WorkflowConfig) if item.name != "roles"
)
_ROLE_FIELDS = tuple(item.name for item in fields(RoleConfig))


@dataclass(frozen=True, slots=True)
class WorkflowMutationPolicy:
    """Controller-owned authority for topology and inline role-prompt changes."""

    allowed_fields: frozenset[str]
    mutable_role_prompts: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.allowed_fields, frozenset):
            raise TypeError("allowed_fields must be a frozenset")
        unknown = self.allowed_fields - _WORKFLOW_FIELD_PATHS
        if unknown:
            raise ValueError(f"unknown Workflow mutation fields: {sorted(unknown)}")
        if not isinstance(self.mutable_role_prompts, frozenset):
            raise TypeError("mutable_role_prompts must be a frozenset")
        if any(
            not isinstance(role_id, str) or not role_id.strip()
            for role_id in self.mutable_role_prompts
        ):
            raise ValueError("mutable_role_prompts must contain non-empty role ids")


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

    incumbent_roles = {role.id: role for role in incumbent.workflow.roles}
    unknown_mutable_roles = policy.mutable_role_prompts - incumbent_roles.keys()
    if unknown_mutable_roles:
        raise ValueError(f"unknown mutable role prompts: {sorted(unknown_mutable_roles)}")
    _validate_role_changes(incumbent.workflow.roles, candidate.workflow.roles, policy)

    workflow_changes = {
        f"workflow.{item.name}"
        for item in fields(WorkflowConfig)
        if item.name != "roles"
        if getattr(incumbent.workflow, item.name) != getattr(candidate.workflow, item.name)
    }
    disallowed = workflow_changes - policy.allowed_fields
    if disallowed:
        raise ValueError(f"candidate changes disallowed Workflow fields: {sorted(disallowed)}")
    validate_composition_config(candidate)


def _validate_role_changes(
    incumbent_roles: tuple[RoleConfig, ...],
    candidate_roles: tuple[RoleConfig, ...],
    policy: WorkflowMutationPolicy,
) -> None:
    """Allow only selected roles' inline system prompts to change."""

    incumbent_ids = tuple(role.id for role in incumbent_roles)
    candidate_ids = tuple(role.id for role in candidate_roles)
    if candidate_ids != incumbent_ids:
        raise ValueError("candidate changes disallowed Workflow field: workflow.roles")

    disallowed: list[str] = []
    for incumbent, candidate in zip(incumbent_roles, candidate_roles, strict=True):
        for field_name in _ROLE_FIELDS:
            if getattr(incumbent, field_name) == getattr(candidate, field_name):
                continue
            path = f"workflow.roles[{incumbent.id}].{field_name}"
            if field_name != "system_prompt" or incumbent.id not in policy.mutable_role_prompts:
                disallowed.append(path)
    if disallowed:
        raise ValueError(f"candidate changes disallowed Workflow fields: {sorted(disallowed)}")


__all__ = ["WorkflowMutationPolicy", "validate_workflow_candidate"]
