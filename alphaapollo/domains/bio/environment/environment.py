"""Bind Bio scientific executors to the shared default environment."""

from __future__ import annotations

from collections.abc import Iterable

from alphaapollo.domains.bio.tools import BioScientificToolExecutor
from alphaapollo.tool_execution.environments import DefaultEnvironment, ExecutorToolBridge
from alphaapollo.tool_execution.environments.default import MAX_OBSERVATION_STREAM_BYTES


def build_bio_tool_bridge(
    executor: BioScientificToolExecutor,
    *,
    max_tool_calls: int | None = None,
    allowed_tool_ids: Iterable[str] | None = None,
) -> ExecutorToolBridge:
    """Compose an executor with the same allowlist enforced by the bridge."""

    allowed = executor.allowed_tool_ids if allowed_tool_ids is None else frozenset(allowed_tool_ids)
    if not allowed.issubset(executor.allowed_tool_ids):
        raise ValueError("bridge tools must be granted by the Bio executor")
    return ExecutorToolBridge(
        executor,
        max_tool_calls=max_tool_calls,
        allowed_tool_ids=allowed,
    )


def build_bio_environment(
    executor: BioScientificToolExecutor,
    *,
    max_tool_calls: int | None = None,
    max_steps: int | None = None,
    tool_timeout_s: float | None = None,
    max_observation_stream_bytes: int = MAX_OBSERVATION_STREAM_BYTES,
) -> DefaultEnvironment:
    """Compose one STATE-based evolution turn with shared environment policy."""

    return DefaultEnvironment(
        tool_bridge=build_bio_tool_bridge(executor, max_tool_calls=max_tool_calls),
        max_steps=max_steps,
        tool_timeout_s=tool_timeout_s,
        max_observation_stream_bytes=max_observation_stream_bytes,
    )
