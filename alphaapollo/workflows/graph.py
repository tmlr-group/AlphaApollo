# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Pure static-DAG validation and compilation into the canonical Workflow DSL.

This module owns no execution loop.  ``compile_graph`` produces an ordinary
``WorkflowConfig`` and ``WorkflowExecutor`` remains the only execution engine.
The accepted graph is deliberately closed: agent/verifier nodes, static fan-in,
and bounded verifier replay only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from alphaapollo.workflows.config import (
    CONFIG_VERSION,
    ConfigError,
    RetryConfig,
    RoleConfig,
    StepConfig,
    WorkflowConfig,
)
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.workflow import Workflow, WorkflowInput, WorkflowResult

__all__ = [
    "GraphNode",
    "GraphValidation",
    "compile_graph",
    "run_graph",
    "validate_graph",
]


@dataclass(frozen=True, slots=True)
class GraphNode:
    """One author- or planner-produced node before strict DSL compilation."""

    id: str
    role: str
    kind: str = "agent"
    task: str = ""
    depends_on: tuple[str, ...] = ()
    candidate_from: str | None = None
    input_template: str | None = None
    retry: RetryConfig | None = None
    output: bool = False


@dataclass(frozen=True, slots=True)
class GraphValidation:
    ok: bool
    nodes: tuple[GraphNode, ...] = ()
    order: tuple[str, ...] = ()
    depths: Mapping[str, int] | None = None
    errors: tuple[str, ...] = ()


def validate_graph(
    values: object,
    *,
    max_nodes: int = 64,
    max_depth: int = 16,
    role_ids: Sequence[str] | None = None,
) -> GraphValidation:
    """Return a total validation verdict; malformed planner data never raises."""

    errors: list[str] = []
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        errors.append("max_nodes must be a positive integer")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        errors.append("max_depth must be a positive integer")
    if errors:
        return GraphValidation(False, errors=tuple(errors))
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        return GraphValidation(False, errors=("graph must be a sequence of GraphNode records",))
    nodes = tuple(values)
    if not nodes:
        return GraphValidation(False, errors=("graph must contain at least one node",))
    if len(nodes) > max_nodes:
        errors.append(f"graph has {len(nodes)} nodes; maximum is {max_nodes}")
    if any(not isinstance(node, GraphNode) for node in nodes):
        return GraphValidation(False, errors=("graph must contain only GraphNode records",))

    typed = tuple(node for node in nodes if isinstance(node, GraphNode))
    if role_ids is not None and (
        isinstance(role_ids, (str, bytes))
        or not isinstance(role_ids, Sequence)
        or any(not _identifier(role) for role in role_ids)
    ):
        return GraphValidation(False, errors=("role_ids must be identifier strings",))
    allowed_roles = set(role_ids) if role_ids is not None else None

    identifiers: list[str] = []
    dependencies: list[tuple[str, ...]] = []
    topology_safe = True
    for index, node in enumerate(typed):
        if not _identifier(node.id):
            errors.append(f"node {index} id {node.id!r} must be a Python-style identifier")
            topology_safe = False
        else:
            identifiers.append(node.id)
        label = node.id if isinstance(node.id, str) else f"index {index}"
        if not _identifier(node.role):
            errors.append(f"node {label!r} has invalid role {node.role!r}")
        elif allowed_roles is not None and node.role not in allowed_roles:
            errors.append(f"node {label!r} references unknown role {node.role!r}")
        if not isinstance(node.kind, str) or node.kind not in {"agent", "verifier"}:
            errors.append(f"node {label!r} kind must be agent or verifier")
        if not isinstance(node.task, str):
            errors.append(f"node {label!r} task must be a string")
        if node.input_template is not None and not isinstance(node.input_template, str):
            errors.append(f"node {label!r} input_template must be a string or null")
        if node.kind == "verifier" and node.input_template is not None:
            errors.append(f"node {label!r} verifier input_template belongs on its role")
        if not isinstance(node.output, bool):
            errors.append(f"node {label!r} output must be a bool")

        raw_dependencies = node.depends_on
        if isinstance(raw_dependencies, (str, bytes)) or not isinstance(raw_dependencies, Sequence):
            errors.append(f"node {label!r} depends_on must be a sequence of identifiers")
            dependencies.append(())
            topology_safe = False
        else:
            materialized = tuple(raw_dependencies)
            if any(not _identifier(dependency) for dependency in materialized):
                errors.append(f"node {label!r} depends_on must contain only identifier strings")
                topology_safe = False
            normalized = tuple(
                dependency for dependency in materialized if isinstance(dependency, str)
            )
            dependencies.append(normalized)
            if len(set(normalized)) != len(normalized):
                errors.append(f"node {label!r} has duplicate dependencies")

        if node.candidate_from is not None and not _identifier(node.candidate_from):
            errors.append(f"node {label!r}.candidate_from must be an identifier or null")
        if node.retry is not None and not isinstance(node.retry, RetryConfig):
            errors.append(f"node {label!r} retry must be a RetryConfig")
        elif node.retry is not None and node.kind != "verifier":
            errors.append(f"node {label!r} retry is only valid for verifiers")

    if not topology_safe:
        return GraphValidation(False, errors=tuple(errors))

    duplicates = sorted(
        {identifier for identifier in identifiers if identifiers.count(identifier) > 1}
    )
    if duplicates:
        errors.append(f"duplicate node ids: {duplicates}")
        return GraphValidation(False, errors=tuple(errors))
    known = set(identifiers)
    by_id = {node.id: node for node in typed}
    for node, node_dependencies in zip(typed, dependencies, strict=True):
        missing = sorted(set(node_dependencies) - known)
        if missing:
            errors.append(f"node {node.id!r} depends on unknown nodes: {missing}")
        if node.id in node_dependencies:
            errors.append(f"node {node.id!r} cannot depend on itself")
        if node.candidate_from is not None and node.candidate_from not in node_dependencies:
            errors.append(f"node {node.id!r}.candidate_from must be a direct dependency")
        elif (
            node.candidate_from is not None
            and node.candidate_from in by_id
            and by_id[node.candidate_from].kind != "agent"
        ):
            errors.append(f"node {node.id!r}.candidate_from must reference an agent node")
        if node.kind == "verifier" and not any(
            dependency in by_id and by_id[dependency].kind == "agent"
            for dependency in node_dependencies
        ):
            errors.append(f"verifier node {node.id!r} must directly depend on an agent node")
        if isinstance(node.retry, RetryConfig):
            missing_retry = sorted(set(node.retry.steps) - known)
            if missing_retry:
                errors.append(f"node {node.id!r} retry references unknown nodes: {missing_retry}")
            ancestors: set[str] = set()
            pending_ancestors = list(node_dependencies)
            while pending_ancestors:
                identifier = pending_ancestors.pop()
                if identifier in ancestors or identifier not in by_id:
                    continue
                ancestors.add(identifier)
                pending_ancestors.extend(by_id[identifier].depends_on)
            invalid_retry = sorted(set(node.retry.steps) - ancestors - set(missing_retry))
            if invalid_retry:
                errors.append(
                    f"node {node.id!r} retry nodes must be verifier ancestors: {invalid_retry}"
                )
            non_agent_retry = sorted(
                identifier
                for identifier in node.retry.steps
                if identifier in by_id and by_id[identifier].kind != "agent"
            )
            if non_agent_retry:
                errors.append(
                    f"node {node.id!r} retry can replay only agent nodes: {non_agent_retry}"
                )

    order, depths = _topological_order(typed)
    if order is None or depths is None:
        errors.append("graph contains a dependency cycle")
    elif depths and max(depths.values()) > max_depth:
        errors.append(f"graph depth exceeds {max_depth}")
    terminals = [
        node.id for node in typed if not any(node.id in candidate.depends_on for candidate in typed)
    ]
    explicit_outputs = [node.id for node in typed if node.output]
    if len(explicit_outputs) > 1:
        errors.append(f"graph declares multiple output nodes: {explicit_outputs}")
    elif not explicit_outputs and len(terminals) != 1:
        errors.append(f"graph must have one terminal or explicit output, found {terminals}")
    elif explicit_outputs and explicit_outputs[0] not in terminals:
        errors.append("the explicit output node must be terminal")
    elif explicit_outputs:
        output_id = explicit_outputs[0]
        ancestors: set[str] = set()
        pending_ancestors = list(by_id[output_id].depends_on)
        while pending_ancestors:
            identifier = pending_ancestors.pop()
            if identifier in ancestors:
                continue
            ancestors.add(identifier)
            pending_ancestors.extend(by_id[identifier].depends_on)
        stranded = sorted(known - ancestors - {output_id})
        if stranded:
            errors.append(f"graph nodes cannot reach output {output_id!r}: {stranded}")
    return GraphValidation(
        not errors,
        nodes=typed if not errors else (),
        order=order or (),
        depths=depths or {},
        errors=tuple(errors),
    )


def compile_graph(
    nodes: Sequence[GraphNode],
    *,
    roles: Sequence[RoleConfig],
    name: str = "static_graph",
    max_nodes: int = 64,
    max_depth: int = 16,
) -> WorkflowConfig:
    """Compile validated graph data into the one canonical Workflow config."""

    role_tuple = tuple(roles)
    verdict = validate_graph(
        nodes,
        max_nodes=max_nodes,
        max_depth=max_depth,
        role_ids=tuple(role.id for role in role_tuple),
    )
    if not verdict.ok:
        raise ConfigError("invalid static graph: " + "; ".join(verdict.errors))
    by_id = {node.id: node for node in verdict.nodes}
    terminals = [
        node.id
        for node in verdict.nodes
        if not any(node.id in candidate.depends_on for candidate in verdict.nodes)
    ]
    output_id = next((node.id for node in verdict.nodes if node.output), terminals[0])
    steps = tuple(
        StepConfig(
            id=node.id,
            kind=node.kind,
            role=node.role,
            input_template=(
                None if node.kind == "verifier" else node.input_template or _default_template(node)
            ),
            candidate_from=(
                node.candidate_from
                or next(
                    (
                        dependency
                        for dependency in reversed(node.depends_on)
                        if by_id[dependency].kind == "agent"
                    ),
                    None,
                )
                if node.kind == "verifier"
                else node.candidate_from
            ),
            depends_on=node.depends_on,
            retry=node.retry,
            output=node.id == output_id,
        )
        for node in (by_id[identifier] for identifier in verdict.order)
    )
    roots = [step.id for step in steps if not step.depends_on]
    return WorkflowConfig(
        version=CONFIG_VERSION,
        name=name,
        roles=role_tuple,
        steps=steps,
        entry_step=roots[0],
    )


def run_graph(
    nodes: Sequence[GraphNode],
    *,
    roles: Sequence[RoleConfig],
    runtimes: Mapping[str, object],
    verifiers: Mapping[str, object],
    workflow_input: WorkflowInput,
    name: str = "static_graph",
    max_nodes: int = 64,
    max_depth: int = 16,
) -> WorkflowResult:
    """Compile and execute through ``WorkflowExecutor``; no graph engine exists."""

    config = compile_graph(
        nodes,
        roles=roles,
        name=name,
        max_nodes=max_nodes,
        max_depth=max_depth,
    )
    executor = WorkflowExecutor(Workflow.from_config(config), runtimes, verifiers)  # type: ignore[arg-type]
    return executor.run(workflow_input)


def _default_template(node: GraphNode) -> str:
    task = _escape_template(node.task.strip())
    if node.depends_on:
        prefix = f"{task}\n\n" if task else ""
        return prefix + "Problem:\n{problem}\n\nUpstream results:\n{upstream_text}"
    prefix = f"{task}\n\n" if task else ""
    return prefix + "Problem:\n{problem}"


def _escape_template(value: str) -> str:
    return value.replace("{", "{{").replace("}", "}}")


def _topological_order(
    nodes: Sequence[GraphNode],
) -> tuple[tuple[str, ...] | None, Mapping[str, int] | None]:
    pending = {node.id: node for node in nodes}
    order: list[str] = []
    depths: dict[str, int] = {}
    while pending:
        ready = [
            node
            for node in nodes
            if node.id in pending and all(dep in depths for dep in node.depends_on)
        ]
        if not ready:
            return None, None
        for node in ready:
            depths[node.id] = 1 + max((depths[dep] for dep in node.depends_on), default=0)
            order.append(node.id)
            del pending[node.id]
    return tuple(order), depths


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isidentifier()
