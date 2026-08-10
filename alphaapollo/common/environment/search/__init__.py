"""Search-R1-style environment registration ported from verl-agent."""

from alphaapollo.common.environment.search.environment import SearchEnvironment
from alphaapollo.common.environment.search.envs import (
    SearchSession,
    SearchVectorEnv,
    build_search_envs,
)
from alphaapollo.common.environment.search.projection import search_projection

__all__ = [
    "SearchEnvironment",
    "SearchSession",
    "SearchVectorEnv",
    "build_search_envs",
    "search_projection",
]
