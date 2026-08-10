"""LLM-authored workflow generation for ``workflow.mode: auto``."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.workflows.build import (
    ToolBridgeFactory,
    ToolExecutorFactory,
    build_vanilla_workflow,
)
from alphaapollo.reasoning.workflows.config import WorkflowConfig
from alphaapollo.reasoning.workflows.graph import (
    AgentNode,
    BackendFactory,
    PlanModeOutcome,
    run_agent_graph,
)
from alphaapollo.reasoning.workflows.result import WorkflowResult
from alphaapollo.schema import ProblemView

__all__ = ["PlanTask", "PlanValidation", "run_auto_workflow", "validate_plan"]

_PLAN_KEYS = frozenset({"id", "task", "depends_on"})
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_PLAN_PROMPT = (
    "Do not solve the problem yet. Write its agent workflow as ONLY a JSON list. "
    'Every item must have exactly "id", "task", and "depends_on". Use at most '
    "{max_agents} tasks and dependency depth {max_depth}."
)
_REPAIR_PROMPT = (
    "The proposed workflow was rejected. Return ONLY one corrected JSON list. "
    "This is the final attempt.\n\nErrors:\n{errors}\n\nRejected proposal:\n{proposal}"
)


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
    """Pure validator for a model-authored workflow proposal."""
    nodes, errors = _proposal_nodes(raw, max_agents=max_agents, max_depth=max_depth)
    if errors:
        return PlanValidation(ok=False, errors=errors)
    tasks = tuple(
        PlanTask(id=node.id, task=node.task, depends_on=node.depends_on)
        for node in nodes
        if node.role != "synthesis"
    )
    return PlanValidation(ok=True, tasks=tasks)


def run_auto_workflow(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend_factory: BackendFactory | None = None,
    verifier_backend_factory: BackendFactory | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> PlanModeOutcome:
    """Ask an LLM for YAML-equivalent graph data, validate, and execute it."""

    def planner_run(statement: str, index: int, branch_id: str) -> WorkflowResult:
        workflow = build_vanilla_workflow(
            replace(config, max_rounds=1),
            condition=condition,
            session_id=session_id,
            store=store,
            seed=None if seed is None else seed + index,
            solver_backend=(
                None if solver_backend_factory is None else solver_backend_factory(index)
            ),
            verifier_backend=(
                None if verifier_backend_factory is None else verifier_backend_factory(index)
            ),
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            branch_id=branch_id,
        )
        return workflow.run(problem.model_copy(update={"statement": statement}))

    planner_results: list[WorkflowResult] = []
    attempts: list[dict[str, Any]] = []
    proposal = ""
    nodes: tuple[AgentNode, ...] = ()
    errors: tuple[str, ...] = ()
    for attempt, branch_id in enumerate(("planner", "planner-repair")):
        statement = f"{problem.statement}\n\n" + _PLAN_PROMPT.format(
            max_agents=config.workflow.max_agents,
            max_depth=config.workflow.max_depth,
        )
        if attempt:
            statement += "\n\n" + _REPAIR_PROMPT.format(
                errors="\n".join(f"- {error}" for error in errors),
                proposal=proposal or "(empty)",
            )
        planner = planner_run(statement, attempt, branch_id)
        planner_results.append(planner)
        proposal = planner.final_solution
        nodes, errors = _proposal_nodes(
            proposal,
            max_agents=config.workflow.max_agents,
            max_depth=config.workflow.max_depth,
        )
        attempts.append({"attempt": attempt, "accepted": not errors, "errors": list(errors)})
        if not errors:
            break

    planning_audit = {
        "source": "model",
        "attempts": attempts,
        "max_agents": config.workflow.max_agents,
        "max_depth": config.workflow.max_depth,
    }
    if errors:
        fallback = build_vanilla_workflow(
            config,
            condition=condition,
            session_id=session_id,
            store=store,
            seed=None if seed is None else seed + 2,
            solver_backend=(None if solver_backend_factory is None else solver_backend_factory(2)),
            verifier_backend=(
                None if verifier_backend_factory is None else verifier_backend_factory(2)
            ),
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            branch_id="fallback",
        ).run(problem)
        planning_audit["outcome"] = "fallback"
        return PlanModeOutcome(
            plan_mode="auto",
            final_answer=fallback.final_answer,
            branch_results=(fallback,),
            planner_results=tuple(planner_results),
            plan_audit=planning_audit,
        )

    graph = run_agent_graph(
        config,
        problem,
        nodes=nodes,
        condition=condition,
        session_id=session_id,
        store=store,
        seed=None if seed is None else seed + 2,
        max_agents=config.workflow.max_agents + 1,
        max_depth=config.workflow.max_depth + 1,
        solver_backend_factory=(
            None
            if solver_backend_factory is None
            else lambda index: solver_backend_factory(index + 2)
        ),
        verifier_backend_factory=(
            None
            if verifier_backend_factory is None
            else lambda index: verifier_backend_factory(index + 2)
        ),
        tool_executor_factory=tool_executor_factory,
        tool_bridge_factory=tool_bridge_factory,
    )
    planning_audit["outcome"] = "repaired" if len(planner_results) == 2 else "valid"
    planning_audit["graph"] = graph.plan_audit
    return PlanModeOutcome(
        plan_mode="auto",
        final_answer=graph.final_answer,
        branch_results=graph.branch_results,
        synthesis_result=graph.synthesis_result,
        planner_results=tuple(planner_results),
        plan_audit=planning_audit,
    )


def _proposal_nodes(
    raw: str, *, max_agents: int, max_depth: int
) -> tuple[tuple[AgentNode, ...], tuple[str, ...]]:
    payload, error = _json_payload(raw)
    if error:
        return (), (error,)
    if not isinstance(payload, list) or not payload:
        return (), ("workflow must be a non-empty JSON list",)
    if len(payload) > max_agents:
        return (), (f"workflow has {len(payload)} tasks; maximum is {max_agents}",)

    nodes: list[AgentNode] = []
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
        if not _text(identifier) or not _text(task):
            errors.append(f"task {index}: id and task must be non-empty strings")
            continue
        if not isinstance(dependencies, list) or not all(_text(dep) for dep in dependencies):
            errors.append(f"task {index}: depends_on must be a list of ids")
            continue
        nodes.append(
            AgentNode(
                id=identifier.strip(),
                role="solver",
                task=task.strip(),
                depends_on=tuple(dict.fromkeys(dep.strip() for dep in dependencies)),
            )
        )
    if errors:
        return (), tuple(errors)

    node_ids = {node.id for node in nodes}
    for node in nodes:
        for dependency in node.depends_on:
            if dependency not in node_ids:
                errors.append(f"task {node.id!r} depends on unknown id {dependency!r}")
    depths = _depths(nodes)
    if depths is None:
        errors.append("workflow has a dependency cycle")
    elif max(depths.values()) > max_depth:
        errors.append(f"workflow depth exceeds {max_depth}")
    if errors:
        return (), tuple(errors)

    depended_on = {dependency for node in nodes for dependency in node.depends_on}
    terminals = tuple(node.id for node in nodes if node.id not in depended_on)
    return (
        *nodes,
        AgentNode(
            id="__synthesis__",
            role="synthesis",
            task="Combine the planned subtasks into the final answer.",
            depends_on=terminals,
        ),
    ), ()


def _json_payload(raw: str) -> tuple[Any, str | None]:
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
            return json.loads(candidate), None
        except (ValueError, RecursionError):
            pass
    return None, "workflow is not valid JSON"


def _depths(nodes: Sequence[AgentNode]) -> dict[str, int] | None:
    unresolved = {node.id: node for node in nodes}
    depths: dict[str, int] = {}
    while unresolved:
        progressed = False
        for identifier, node in list(unresolved.items()):
            if all(dependency in depths for dependency in node.depends_on):
                depths[identifier] = 1 + max(
                    (depths[dependency] for dependency in node.depends_on), default=0
                )
                del unresolved[identifier]
                progressed = True
        if not progressed:
            return None
    return depths


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())
