# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Runtime-owned continuation and public observation recall for one invocation.

The Environment remains authoritative for completion and action progress. A
transport reports completed/failed model turns and delivers tool feedback; it
does not decide whether an unfinished Environment warrants another model turn.
This state is deliberately per invocation, including tool-free Workflow stages.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from alphaapollo.reasoning.runtime.observation_history import ObservationHistory

_NETWORK_RETRY_DELAYS = (5, 15, 30)


@dataclass(frozen=True, slots=True)
class EnvironmentEpisodeOptions:
    """Bounded host continuation; existing session options map to this policy."""

    max_continuations: int = 2
    network_retries: int = 3

    def __post_init__(self) -> None:
        for name in ("max_continuations", "network_retries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 3:
                raise ValueError(f"{name} must be an integer between 0 and 3")


@dataclass(frozen=True, slots=True)
class EpisodeContinuation:
    prompt: str
    delay_s: float = 0


class EnvironmentEpisode:
    """One Runtime invocation's history, recovery counters and stop decisions.

    ExternalAgentRuntime creates this only for sessions declaring episode_options.
    Other transports retain their existing behavior. Direct session callers use
    the same owner through the session's compatibility entry point.
    """

    def __init__(
        self, workspace: Path, tools: Sequence[str], options: EnvironmentEpisodeOptions
    ) -> None:
        self.workspace = workspace.resolve()
        self.tools = tuple(tools)
        self.options = options
        self._network_retries = 0
        self._premature_turn_continuations = 0
        self._history: ObservationHistory | None = None
        self._progress_uncertain = False
        self._environment_terminated = False
        self._terminal_reported = False

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a reporting snapshot without exposing continuation state."""
        snapshot = {
            "network_retries": self._network_retries,
            "premature_turn_continuations": self._premature_turn_continuations,
        }
        if self._terminal_reported:
            snapshot["environment_terminated"] = True
        return snapshot

    def initial_content(
        self, prompt: str, images: Sequence[Mapping[str, Any]] = ()
    ) -> list[dict[str, Any]]:
        """Archive the final Runtime prompt, including authorized memory, once."""
        if self._history is not None:
            raise RuntimeError("Environment episode initial content is already recorded")
        # Secure file recall uses POSIX directory descriptors. Keep that optional
        # capability out of imports of ordinary Runtime/CLI paths.
        from alphaapollo.reasoning.runtime.observation_history import ObservationHistory

        self._history = ObservationHistory(self.workspace)
        return self._history.record([{"type": "text", "text": prompt}, *images])

    def record_tool_result(
        self, payload: Mapping[str, Any], blocks: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Record only delivered public feedback, never inferred model progress."""
        content = payload.get("content")
        if isinstance(content, str):
            content = json.loads(content)
        if not isinstance(content, Mapping):
            raise RuntimeError("Environment returned no structured public observation")
        if self._history is None:
            raise RuntimeError("Environment episode initial content has not been recorded")
        recorded = self._history.record(blocks)
        tool_result = content.get("tool", {})
        self._progress_uncertain = isinstance(tool_result, Mapping) and bool(
            tool_result.get("progress_uncertain")
        )
        self._environment_terminated = content.get("environment_terminated") is True
        return recorded

    def stop_after_tool_result(self) -> bool:
        """Check after transport acknowledgement so partial action evidence survives."""
        if self._progress_uncertain:
            raise RuntimeError("Environment action progress is uncertain; refusing further actions")
        if self._environment_terminated:
            self._terminal_reported = True
        return self._environment_terminated

    def completed_turn(self) -> EpisodeContinuation | None:
        if self.stop_after_tool_result() or not self.tools:
            # Tool-free stages submit their text to the Runtime for Environment
            # evaluation; a model's final text alone never finishes a tool loop.
            return None
        if self._premature_turn_continuations >= self.options.max_continuations:
            raise RuntimeError(
                "Model repeatedly ended while the Environment episode was unfinished"
            )
        self._premature_turn_continuations += 1
        return EpisodeContinuation(
            "The same Environment episode is unfinished. Continue from its latest "
            "recorded observation; do not reset or replay executed actions."
        )

    def failed_turn(self, error: str, *, retryable: bool) -> EpisodeContinuation | None:
        """Recover only a definitively failed model turn, never an ambiguous tool RPC."""
        if self.stop_after_tool_result():
            return None
        if not retryable or self._network_retries >= self.options.network_retries:
            raise RuntimeError(error)
        self._network_retries += 1
        return EpisodeContinuation(
            "Continue this same episode after the failed model network stream. "
            "Read the latest observations/history.jsonl. "
            "Do not reset or replay executed actions.",
            delay_s=_NETWORK_RETRY_DELAYS[self._network_retries - 1],
        )
