"""Sokoban environment registration ported from verl-agent."""

from alphaapollo.common.environment.sokoban.environment import SokobanEnvironment
from alphaapollo.common.environment.sokoban.envs import (
    SokobanVectorEnv,
    SokobanWorker,
    build_sokoban_envs,
)
from alphaapollo.common.environment.sokoban.projection import sokoban_projection

__all__ = [
    "SokobanEnvironment",
    "SokobanVectorEnv",
    "SokobanWorker",
    "build_sokoban_envs",
    "sokoban_projection",
]
