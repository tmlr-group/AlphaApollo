"""Sokoban environment registration ported from verl-agent."""

from alphaapollo.learning.environments.sokoban.envs import (
    SokobanVectorEnv,
    build_sokoban_envs,
)
from alphaapollo.learning.environments.sokoban.manager import SokobanEnvironmentManager
from alphaapollo.learning.environments.sokoban.projection import sokoban_projection

__all__ = [
    "SokobanEnvironmentManager",
    "SokobanVectorEnv",
    "build_sokoban_envs",
    "sokoban_projection",
]
