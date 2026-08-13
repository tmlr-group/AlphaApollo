# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Validate model-authored plans and compile them to the canonical static DSL."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.workflows.config import ConfigError, RoleConfig, WorkflowConfig
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.graph import GraphNode, compile_graph
from alphaapollo.workflows.workflow import Workflow, WorkflowInput, WorkflowResult

__all__ = [
    "PlanTask",
    "PlanValidation",
    "compile_auto_plan",
    "run_auto_workflow",
    "validate_plan",
]

_PLAN_KEYS = frozenset({"id", "task", "depends_on"})
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class PlanTask:
    id: str
    task: str
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlanValidation:
    ok: bool
    tasks: tuple[PlanTask, ...] = ()
    errors: tuple[str, ...] = ()


def validate_plan(raw: str, *, max_agents: int, max_depth: int) -> PlanValidation:
    """Validate untrusted JSON plan text without importing or executing anything."""

    payload = _json_payload(raw)
    if payload is None:
        return PlanValidation(False, errors=("workflow is not valid JSON",))
    if not isinstance(payload, list) or not payload:
        return PlanValidation(False, errors=("workflow must be a non-empty JSON list",))
    if len(payload) > max_agents:
        return PlanValidation(
            False,
            errors=(f"workflow has {len(payload)} tasks; maximum is {max_agents}",),
        )
    tasks: list[PlanTask] = []
    errors: list[str] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            errors.append(f"task {index} must be an object")
            continue
        missing = sorted(_PLAN_KEYS - set(item))
        unknown = sorted(set(item) - _PLAN_KEYS)
        if missing or unknown:
            errors.append(f"task {index}: missing={missing}, unknown={unknown}")
            continue
        identifier, task, dependencies = item["id"], item["task"], item["depends_on"]
        if not _identifier(identifier) or not _text(task):
            errors.append(f"task {index}: id must be an identifier and task must be non-empty")
            continue
        if not isinstance(dependencies, list) or not all(
            _identifier(dependency) for dependency in dependencies
        ):
            errors.append(f"task {index}: depends_on must be a list of identifier strings")
            continue
        normalized_dependencies = tuple(dep.strip() for dep in dependencies)
        if len(set(normalized_dependencies)) != len(normalized_dependencies):
            errors.append(f"task {index}: depends_on contains duplicate entries")
        tasks.append(
            PlanTask(
                id=identifier.strip(),
                task=task.strip(),
                depends_on=normalized_dependencies,
            )
        )
    identifiers = [task.id for task in tasks]
    duplicates = sorted(
        {identifier for identifier in identifiers if identifiers.count(identifier) > 1}
    )
    if duplicates:
        errors.append(f"duplicate task ids: {duplicates}")
    known = set(identifiers)
    for task in tasks:
        missing = sorted(set(task.depends_on) - known)
        if missing:
            errors.append(f"task {task.id!r} depends on unknown ids: {missing}")
    depths = _depths(tasks)
    if depths is None:
        errors.append("workflow has a dependency cycle")
    elif depths and max(depths.values()) > max_depth:
        errors.append(f"workflow depth exceeds {max_depth}")
    return PlanValidation(not errors, tuple(tasks) if not errors else (), tuple(errors))


def compile_auto_plan(
    raw: str,
    *,
    solver_role: RoleConfig,
    synthesis_role: RoleConfig,
    max_agents: int,
    max_depth: int,
    name: str = "auto_graph",
) -> WorkflowConfig:
    """Turn accepted planner JSON into a finite canonical Workflow config."""

    verdict = validate_plan(raw, max_agents=max_agents, max_depth=max_depth)
    if not verdict.ok:
        raise ConfigError("invalid auto plan: " + "; ".join(verdict.errors))
    depended_on = {dependency for task in verdict.tasks for dependency in task.depends_on}
    terminals = tuple(task.id for task in verdict.tasks if task.id not in depended_on)
    nodes = [
        GraphNode(
            id=task.id,
            role=solver_role.id,
            task=task.task,
            depends_on=task.depends_on,
        )
        for task in verdict.tasks
    ]
    nodes.append(
        GraphNode(
            id="synthesis",
            role=synthesis_role.id,
            task="Combine the upstream results into one final answer.",
            depends_on=terminals,
            output=True,
        )
    )
    return compile_graph(
        nodes,
        roles=(solver_role, synthesis_role),
        name=name,
        max_nodes=max_agents + 1,
        max_depth=max_depth + 1,
    )


def run_auto_workflow(
    raw: str,
    *,
    solver_role: RoleConfig,
    synthesis_role: RoleConfig,
    runtimes: Mapping[str, object],
    verifiers: Mapping[str, object],
    workflow_input: WorkflowInput,
    max_agents: int,
    max_depth: int,
    name: str = "auto_graph",
) -> WorkflowResult:
    """Compile accepted planner output and delegate execution to the executor."""

    config = compile_auto_plan(
        raw,
        solver_role=solver_role,
        synthesis_role=synthesis_role,
        max_agents=max_agents,
        max_depth=max_depth,
        name=name,
    )
    executor = WorkflowExecutor(Workflow.from_config(config), runtimes, verifiers)  # type: ignore[arg-type]
    return executor.run(workflow_input)


def _json_payload(raw: str) -> Any | None:
    text = (raw or "").strip()
    candidates = [text]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (ValueError, RecursionError):
            continue
    return None


def _depths(tasks: Sequence[PlanTask]) -> dict[str, int] | None:
    unresolved = {task.id: task for task in tasks}
    depths: dict[str, int] = {}
    while unresolved:
        ready = [
            task
            for task in tasks
            if task.id in unresolved and all(dep in depths for dep in task.depends_on)
        ]
        if not ready:
            return None
        for task in ready:
            depths[task.id] = 1 + max((depths[dep] for dep in task.depends_on), default=0)
            del unresolved[task.id]
    return depths


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _identifier(value: object) -> bool:
    return _text(value) and str(value).strip().isidentifier()
