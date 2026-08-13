# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Render canonical Workflow topology without observing a second plan model."""

from __future__ import annotations

from collections.abc import Mapping

from alphaapollo.workflows.config import WorkflowConfig
from alphaapollo.workflows.workflow import Workflow

__all__ = ["mermaid", "text_diagram", "topology_payload"]


def topology_payload(value: Workflow | WorkflowConfig) -> dict[str, object]:
    """Return a JSON-safe view derived directly from the executable config."""

    config = value.config if isinstance(value, Workflow) else value
    if not isinstance(config, WorkflowConfig):
        raise TypeError("value must be a Workflow or WorkflowConfig")
    dependencies = _dependencies(config)
    return {
        "name": config.name,
        "entry_step": config.entry_step,
        "output_step": next(step.id for step in config.steps if step.output),
        "steps": [
            {
                "id": step.id,
                "kind": step.kind,
                "role": step.role,
                "depends_on": list(dependencies[step.id]),
                "retry": (
                    None
                    if step.retry is None
                    else {
                        "steps": list(step.retry.steps),
                        "max_iterations": step.retry.max_iterations,
                    }
                ),
            }
            for step in config.steps
        ],
    }


def text_diagram(value: Workflow | WorkflowConfig) -> list[str]:
    """Render a compact, deterministic dependency listing for terminals."""

    payload = topology_payload(value)
    lines = [f"workflow {payload['name']}"]
    for step in payload["steps"]:  # type: ignore[assignment]
        assert isinstance(step, Mapping)
        dependencies = step["depends_on"]
        source = ", ".join(dependencies) if dependencies else "problem"
        marker = " -> OUTPUT" if step["id"] == payload["output_step"] else ""
        retry = step.get("retry")
        replay = ""
        if isinstance(retry, Mapping):
            replay = f" [retry {','.join(retry['steps'])} x{retry['max_iterations']}]"
        lines.append(f"  {source} -> {step['id']} [{step['kind']}:{step['role']}]{replay}{marker}")
    return lines


def mermaid(value: Workflow | WorkflowConfig) -> str:
    """Render the exact executable topology as a Mermaid flowchart."""

    payload = topology_payload(value)
    lines = ["flowchart TD", '    problem(["problem"])']
    for step in payload["steps"]:  # type: ignore[assignment]
        assert isinstance(step, Mapping)
        key = _key(str(step["id"]))
        label = _escape(f"{step['id']}\n{step['kind']}:{step['role']}")
        shape = ('{{"', '"}}') if step["kind"] == "verifier" else ('["', '"]')
        if step["id"] == payload["output_step"]:
            shape = ('(["', '"])')
        lines.append(f"    {key}{shape[0]}{label}{shape[1]}")
        dependencies = step["depends_on"]
        if dependencies:
            for dependency in dependencies:
                lines.append(f"    {_key(str(dependency))} --> {key}")
        else:
            lines.append(f"    problem --> {key}")
        retry = step.get("retry")
        if isinstance(retry, Mapping):
            for target in retry["steps"]:
                lines.append(
                    f"    {key} -. fail x{retry['max_iterations']} .-> {_key(str(target))}"
                )
    return "\n".join(lines)


def _dependencies(config: WorkflowConfig) -> dict[str, tuple[str, ...]]:
    if any(step.depends_on for step in config.steps):
        return {step.id: step.depends_on for step in config.steps}
    incoming: dict[str, list[str]] = {step.id: [] for step in config.steps}
    for transition in config.transitions:
        if transition.target is not None:
            incoming[transition.target].append(transition.source)
    return {identifier: tuple(values) for identifier, values in incoming.items()}


def _key(value: str) -> str:
    return "step_" + "".join(char if char.isalnum() else "_" for char in value)


def _escape(value: str) -> str:
    return value.replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
