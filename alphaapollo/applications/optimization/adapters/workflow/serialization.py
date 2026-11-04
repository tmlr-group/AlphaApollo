"""Serialize and validate complete AlphaApollo Workflow artifacts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, fields, replace
from typing import Any

from alphahebe.artifacts import ArtifactMutation

from alphaapollo.workflows.config import (
    ConfigError,
    RoleConfig,
    RunConfig,
    WorkflowConfig,
    parse_workflow_config,
)
from alphaapollo.workflows.setup.composition import validate_composition_config

_ROLE_PROMPT_FIELDS = ("system_prompt",)
_ROLE_FIXED_FIELDS = tuple(
    item.name for item in fields(RoleConfig) if item.name not in {"id", *_ROLE_PROMPT_FIELDS}
)
_STEP_PROMPT_FIELDS = ("input_template",)
_STEP_STRUCTURAL_FIELDS = ("kind", "role", "candidate_from", "output")


def workflow_to_mapping(workflow: WorkflowConfig) -> dict[str, Any]:
    """Return the canonical search representation of one complete Workflow."""

    if not isinstance(workflow, WorkflowConfig):
        raise TypeError("workflow must be a WorkflowConfig")
    payload = asdict(workflow)
    if payload["ensemble"] is None:
        payload.pop("ensemble")
    for role in payload["roles"]:
        if role["prompt_ref"] is not None:
            role["system_prompt"] = None
            role["input_template"] = None
    return payload


def workflow_to_json(workflow: WorkflowConfig) -> str:
    """Serialize one complete Workflow for AFlow's ``<graph>`` field."""

    return json.dumps(workflow_to_mapping(workflow), ensure_ascii=False, indent=2, sort_keys=True)


def deserialize_workflow_artifact(fixture: RunConfig, serialized: str) -> RunConfig:
    """Rebuild one complete RunConfig from its provider-owned Workflow payload."""

    if not isinstance(fixture, RunConfig):
        raise TypeError("fixture must be a RunConfig")
    return _run_config_from_mapping(fixture, _candidate_mapping(serialized))


def _run_config_from_mapping(fixture: RunConfig, raw: Mapping[str, Any]) -> RunConfig:
    child = parse_workflow_config(raw)
    complete = replace(fixture, workflow=child)
    validate_composition_config(complete)
    return complete


def parse_workflow_candidate(
    fixture: RunConfig,
    parent: WorkflowConfig,
    candidate: str | Mapping[str, Any],
) -> tuple[RunConfig, ArtifactMutation]:
    """Parse one complete child Workflow inside the fixed AlphaApollo run fixture."""

    if not isinstance(fixture, RunConfig):
        raise TypeError("fixture must be a RunConfig")
    if not isinstance(parent, WorkflowConfig):
        raise TypeError("parent must be a WorkflowConfig")
    child = parse_workflow_config(_candidate_mapping(candidate))
    change = classify_workflow_change(parent, child)
    complete = replace(fixture, workflow=child)
    validate_composition_config(complete)
    return complete, change


def classify_workflow_change(parent: WorkflowConfig, child: WorkflowConfig) -> ArtifactMutation:
    """Derive and enforce the one-semantic-modification search contract."""

    if not isinstance(parent, WorkflowConfig) or not isinstance(child, WorkflowConfig):
        raise TypeError("parent and child must be WorkflowConfig values")
    if parent == child:
        raise ConfigError("candidate Workflow must differ from its parent")

    prompt_paths: list[str] = []
    topology_paths: list[str] = []
    transition_paths: list[str] = []
    ensemble_paths: list[str] = []

    parent_role_ids = tuple(role.id for role in parent.roles)
    child_role_ids = tuple(role.id for role in child.roles)
    if child_role_ids != parent_role_ids:
        raise ConfigError("candidate must preserve role identities and order")
    parent_roles = {role.id: role for role in parent.roles}
    child_roles = {role.id: role for role in child.roles}
    for role_id in sorted(set(parent_roles) & set(child_roles)):
        before = parent_roles[role_id]
        after = child_roles[role_id]
        for field in _ROLE_PROMPT_FIELDS:
            if getattr(before, field) != getattr(after, field):
                prompt_paths.append(f"roles[{role_id}].{field}")
        fixed_changes = [
            f"roles[{role_id}].{field}"
            for field in _ROLE_FIXED_FIELDS
            if getattr(before, field) != getattr(after, field)
        ]
        if fixed_changes:
            raise ConfigError(f"candidate changes fixed role fields: {fixed_changes}")

    parent_steps = {step.id: step for step in parent.steps}
    child_steps = {step.id: step for step in child.steps}
    added_steps = sorted(set(child_steps) - set(parent_steps))
    removed_steps = sorted(set(parent_steps) - set(child_steps))
    topology_paths.extend(f"steps[{step_id}]" for step_id in (*added_steps, *removed_steps))
    for step_id in sorted(set(parent_steps) & set(child_steps)):
        before = parent_steps[step_id]
        after = child_steps[step_id]
        for field in _STEP_PROMPT_FIELDS:
            if getattr(before, field) != getattr(after, field):
                prompt_paths.append(f"steps[{step_id}].{field}")
        for field in _STEP_STRUCTURAL_FIELDS:
            if getattr(before, field) != getattr(after, field):
                topology_paths.append(f"steps[{step_id}].{field}")

    if parent.entry_step != child.entry_step:
        topology_paths.append("entry_step")

    if parent.transitions != child.transitions:
        if topology_paths:
            topology_paths.append("transitions")
        else:
            transition_paths.append("transitions")

    if parent.ensemble != child.ensemble:
        ensemble_paths.append("ensemble")

    families = [
        ("prompt", prompt_paths),
        ("topology", topology_paths),
        ("transition", transition_paths),
        ("ensemble", ensemble_paths),
    ]
    changed = [(kind, paths) for kind, paths in families if paths]
    if len(changed) != 1:
        names = [kind for kind, _ in changed]
        raise ConfigError(
            f"candidate must contain exactly one semantic modification; changed families: {names}"
        )

    kind, paths = changed[0]
    if kind == "prompt" and len(paths) != 1:
        raise ConfigError("prompt expansion must change exactly one prompt field")
    if kind == "topology":
        if len(added_steps) > 1 or len(removed_steps) > 1:
            raise ConfigError("topology expansion may add or remove at most one step")
    return ArtifactMutation(kind=kind, paths=tuple(paths))


def _candidate_mapping(candidate: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(candidate, Mapping):
        if not all(isinstance(key, str) for key in candidate):
            raise ConfigError("candidate Workflow keys must be strings")
        return dict(candidate)
    if not isinstance(candidate, str):
        raise TypeError("candidate must be a JSON string or mapping")
    text = candidate.strip()
    if text.startswith("```") and text.endswith("```"):
        first_line, _, body = text.partition("\n")
        if first_line not in {"```", "```json", "```yaml", "```yml"}:
            raise ConfigError("candidate Workflow code fence must contain JSON")
        text = body.rsplit("```", 1)[0].strip()
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"candidate Workflow is not valid JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError("candidate Workflow JSON root must be an object")
    return dict(raw)


__all__ = [
    "classify_workflow_change",
    "deserialize_workflow_artifact",
    "parse_workflow_candidate",
    "workflow_to_json",
    "workflow_to_mapping",
]
