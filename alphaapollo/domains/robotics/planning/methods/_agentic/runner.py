# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Execution adapters that run one Agent trajectory per controller interaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods._agentic.outcome import (
    AgenticRunOutcome,
    context_exhaustion_stop,
)
from alphaapollo.domains.robotics.planning.methods._agentic.session import (
    AgentEpisodeSession,
)
from alphaapollo.domains.robotics.planning.methods._agentic.session import (
    EpisodeMemory as EpisodeMemory,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.controller import EpisodeResult


@runtime_checkable
class AgentEpisodeRunner(Protocol):
    """Bridge from one interaction to one Agent trajectory."""

    def __call__(self, interaction: EpisodeInteraction) -> AgenticRunOutcome: ...


class AgenticEvaluationMethod:
    """Run one injected Agent trajectory against a controller interaction."""

    def __init__(self, runner: AgentEpisodeRunner) -> None:
        if not callable(runner):
            raise TypeError("runner must be callable")
        self._runner = runner

    def run_episode(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        interaction.raise_if_fatal()
        try:
            outcome = self._runner(interaction)
            if not isinstance(outcome, AgenticRunOutcome):
                raise TypeError("Agent episode runner must return AgenticRunOutcome")
            interaction.raise_if_fatal()
            return outcome
        except Exception as exc:
            stop = context_exhaustion_stop(exc)
            if stop is not None and interaction.fatal_error is None:
                return stop
            interaction.latch_fatal(exc)
            raise

    def settle_episode_memory(self, *, episode_id: str, accepted: bool) -> None:
        """Tell the runner whether the evaluator accepted this Episode."""

        settle = getattr(self._runner, "settle_episode_memory", None)
        if callable(settle):
            settle(episode_id=episode_id, accepted=accepted)

    def settle_episode_result(self, *, result: EpisodeResult, accepted: bool) -> None:
        """Offer the persisted controller outcome without rewriting Agent turns."""

        settle_result = getattr(self._runner, "settle_episode_result", None)
        if callable(settle_result):
            settle_result(result=result, accepted=accepted)
        else:
            self.settle_episode_memory(episode_id=result.spec.episode_id, accepted=accepted)

    def close(self) -> None:
        """The injected Workflows runner owns its run-scoped resources."""

        return None


class RuntimeAgentEpisodeRunner(AgentEpisodeSession):
    """Execute one Runtime using the canonical episode task and tool session."""

    _runtime: object | None = None

    def bind_runtime(self, runtime: object) -> None:
        from alphaapollo.reasoning.agents import AgentRuntime

        if not isinstance(runtime, AgentRuntime):
            raise TypeError("runtime must be an AgentRuntime")
        if self._runtime is not None:
            raise RuntimeError("Agent episode runner runtime is already bound")
        self._runtime = runtime

    def __call__(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        from alphaapollo.reasoning.agents import AgentRuntime

        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        if not isinstance(self._runtime, AgentRuntime):
            raise RuntimeError("Agent episode runner has no bound runtime")
        with self.episode(interaction) as episode:
            return episode.complete(self._runtime.run(episode.task))
