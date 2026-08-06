"""Search-R1-style environment registration ported from verl-agent."""

from alphaapollo.learning.environments.search.envs import (
    SearchSession,
    SearchVectorEnv,
    build_search_envs,
)
from alphaapollo.learning.environments.search.manager import SearchEnvironmentManager
from alphaapollo.learning.environments.search.projection import search_projection

__all__ = [
    "SearchEnvironmentManager",
    "SearchSession",
    "SearchVectorEnv",
    "build_search_envs",
    "search_projection",
]
