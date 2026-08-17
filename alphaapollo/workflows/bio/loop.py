"""Compatibility facade for the superseded single-candidate loop.

The canonical self-evolving discovery path is implemented by ``agent_runtime``,
``scientific_tools``, ``evolve``, and ``evaluation``. This module remains a
stable import surface for historical scripts and artifacts only.
"""

from alphaapollo.workflows.bio.legacy.loop import (
    MISS_BUDGET,
    NOT_A_CANDIDATE,
    SAMPLE_SIZE,
    SYSTEM,
    TOOL_FREE_SESSIONS,
    _first_json_object,
    _sample,
    external_proposer,
    random_proposer,
    render_context,
    run_loop,
    run_round,
    show,
)

__all__ = [
    "MISS_BUDGET",
    "NOT_A_CANDIDATE",
    "SAMPLE_SIZE",
    "SYSTEM",
    "TOOL_FREE_SESSIONS",
    "_first_json_object",
    "_sample",
    "external_proposer",
    "random_proposer",
    "render_context",
    "run_loop",
    "run_round",
    "show",
]
