"""Shared offline fixtures for workflow graph tests."""

from __future__ import annotations

from typing import Any

from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows.config import (
    AgentSpec,
    EnsembleConfig,
    EvaluationConfig,
    RoleConfig,
    ToolConfig,
    WorkflowConfig,
    WorkflowSpec,
)
from alphaapollo.reasoning.workflows.fakes import ScriptedBackend
from alphaapollo.schema import Domain, ProblemView


def _view() -> ProblemView:
    return ProblemView(statement="What is 2+2?", domain=Domain.MATH)


def _config(**overrides: Any) -> WorkflowConfig:
    old_mode = overrides.pop("plan_mode", "vanilla")
    agents = overrides.pop("agents", ())
    consensus_n = overrides.pop("consensus_n", 5)
    template_angles = overrides.pop(
        "template_angles", ("direct computation", "algebraic manipulation")
    )
    max_agents = overrides.pop("dynamic_max_agents", 8)
    max_depth = overrides.pop("dynamic_max_depth", 2)
    if old_mode == "static":
        workflow = WorkflowSpec(mode="custom", agents=tuple(agents))
    elif old_mode == "dynamic":
        workflow = WorkflowSpec(mode="auto", max_agents=max_agents, max_depth=max_depth)
    elif old_mode == "template":
        workflow = WorkflowSpec(
            mode="preset",
            preset="ensemble",
            ensemble=EnsembleConfig(angles=tuple(template_angles), combine="synthesis"),
        )
    elif old_mode == "consensus":
        workflow = WorkflowSpec(
            mode="preset",
            preset="ensemble",
            ensemble=EnsembleConfig(n=consensus_n, combine="vote"),
        )
    else:
        workflow = WorkflowSpec()
    defaults: dict[str, Any] = {
        "workflow": workflow,
        "solver": RoleConfig(backend="fake"),
        "verifier": RoleConfig(backend="fake"),
        "tools": ToolConfig(solver=("python_code",), verifier=()),
        "evaluation": EvaluationConfig(conditions=("no_tool", "python_code"), k=1),
        "max_rounds": 1,
    }
    defaults.update(overrides)
    return WorkflowConfig(**defaults)


__all__ = [
    "AgentSpec",
    "ScriptedBackend",
    "_config",
    "_view",
    "build_store",
]
