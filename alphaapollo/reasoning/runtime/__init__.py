# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Reasoning Runtime contracts and the AlphaApollo-managed implementation."""

from __future__ import annotations

from typing import Any

from alphaapollo.reasoning.runtime.agent_runtime import (
    AgentResult,
    AgentRuntime,
    AgentTask,
    AgentTurn,
    TokenUsage,
)
from alphaapollo.reasoning.runtime.trajectory_slot import TrajectorySlot

__all__ = [
    "AgentResult",
    "AgentRuntime",
    "AgentTask",
    "AgentTurn",
    "AlphaApolloAgentRuntime",
    "EnvironmentProjector",
    "TokenUsage",
    "TrajectorySlot",
]


def __getattr__(name: str) -> Any:
    """Keep pure Runtime contracts importable without loading Common integrations."""

    if name in {"AlphaApolloAgentRuntime", "EnvironmentProjector"}:
        from alphaapollo.reasoning.runtime.alphaapollo_agent_runtime import (
            AlphaApolloAgentRuntime,
            EnvironmentProjector,
        )

        return {
            "AlphaApolloAgentRuntime": AlphaApolloAgentRuntime,
            "EnvironmentProjector": EnvironmentProjector,
        }[name]
    raise AttributeError(name)
