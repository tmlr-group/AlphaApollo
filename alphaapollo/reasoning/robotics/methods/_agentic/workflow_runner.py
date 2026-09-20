# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Sequential agent stages borrowing one evaluator-owned robot episode."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from alphaapollo.common.environment import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentLifecycleError,
    EnvironmentState,
    EnvironmentTransition,
)
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.environment.robotics.projection import project_model_action
from alphaapollo.reasoning.robotics.interaction import EpisodeInteraction
from alphaapollo.reasoning.robotics.methods._agentic.finish_environment import (
    _accepted_finish_request,
)
from alphaapollo.reasoning.robotics.methods._agentic.outcome import (
    AgenticRunFailure,
    AgenticRunOutcome,
)
from alphaapollo.reasoning.robotics.methods._agentic.runner import RuntimeAgentEpisodeRunner
from alphaapollo.reasoning.runtime import AgentTask


class WorkflowAgentEpisodeRunner(RuntimeAgentEpisodeRunner):
    """Keep episode resources and the interaction budget across Workflow stages.

    The injected Runtime interprets the Workflow and returns its ordered,
    aggregated AgentResult. Each of its actual Runtime invocations receives a
    non-owning Environment view here. Neither this adapter nor a stage can reset
    the simulator or decide benchmark success.
    """

    def __call__(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        if self._interaction is not None:
            raise RuntimeError("Agent episode runner is single-consumer")
        if self._runtime_max_turns is None:
            raise ValueError("a Workflow episode requires a total Environment turn budget")
        self._environment: RobotEnvironment | None = None
        self._active_stage: _WorkflowStageEnvironment | None = None
        self._environment_turns = 0
        try:
            outcome = super().__call__(interaction)
            evidence = dict(outcome.evidence)
            if outcome.termination_reason == "max_turns":
                evidence["method_budget"] = {
                    "kind": "environment_turns",
                    "limit": self._runtime_max_turns,
                    "used": self._environment_turns,
                    "exhausted": self._environment_turns == self._runtime_max_turns,
                }
            # An external generation can dispatch several Environment actions.
            # Its reconstructed trajectory is evidence, not a budget counter.
            return replace(
                outcome,
                usage={**outcome.usage, "environment_turns": self._environment_turns},
                evidence=evidence,
            )
        except AgenticRunFailure as exc:
            raise AgenticRunFailure(
                str(exc),
                evidence={
                    **exc.evidence,
                    "vla_inferences": (
                        list(self._provider.evidence) if self._provider is not None else []
                    ),
                },
            ) from exc
        finally:
            if self._active_stage is not None:
                # External Runtime may hand an in-flight bridge call its final
                # cleanup after a close timeout. Keep the borrowed Environment
                # alive until that owner releases the stage.
                self._active_stage.close_episode_when_released()
            elif self._environment is not None:
                self._environment.close()
            self._active_stage = None
            self._environment = None

    def remaining_environment_turns(self) -> int:
        """Read the shared budget of actual Environment.step invocations.

        Native runtimes step once per generation; external runtimes step once
        per bridged action or final submission. Hidden external model calls are
        governed by the external session's own limits, not this counter.
        """

        if self._interaction is None:
            raise RuntimeError("Environment turn budget requested outside a bound Episode")
        assert self._runtime_max_turns is not None
        return max(0, self._runtime_max_turns - self._environment_turns)

    def episode_done(self) -> bool:
        """Stop after the oracle, policy/interaction budget, or a fatal exit."""

        interaction = self._interaction
        if interaction is None:
            raise RuntimeError("Episode state requested outside a bound Episode")
        return (
            interaction.fatal_error is not None
            or interaction.terminal
            or self.remaining_environment_turns() == 0
            or (
                self._environment is not None
                and self._environment.state
                not in {EnvironmentState.CREATED, EnvironmentState.ACTIVE}
            )
        )

    def controller_terminated(self) -> bool:
        """Read physical/horizon completion without treating method limits as an oracle."""

        interaction = self._interaction
        if interaction is None:
            raise RuntimeError("Episode state requested outside a bound Episode")
        return interaction.terminal and interaction.fatal_error is None

    def environment_factory(self, task: object) -> object:
        if not isinstance(task, AgentTask):
            raise TypeError("Workflow stage Environment requires an AgentTask")
        if self.episode_done():
            raise RuntimeError("cannot start a Workflow stage after the Episode has ended")
        if self._active_stage is not None:
            raise RuntimeError("one robot episode permits only one active Workflow stage")
        unexpected = set(task.tools) - set(self._tool_ids)
        if unexpected:
            raise ValueError(f"Workflow stage grants unavailable tools: {sorted(unexpected)}")
        if self._environment is None:
            self._environment = self._build_environment()
        stage = _WorkflowStageEnvironment(self, self._environment, task)
        self._active_stage = stage
        return stage


class _WorkflowStageEnvironment(BaseEnvironment[str, Any]):
    """A Runtime-owned session borrowing the Workflow's shared Environment."""

    def __init__(
        self,
        runner: WorkflowAgentEpisodeRunner,
        environment: RobotEnvironment,
        task: AgentTask,
    ) -> None:
        self._runner = runner
        self._environment = environment
        self._task = task
        self._allowed_tool_ids = frozenset(task.tools)
        self._initialized = False
        self._done = False
        self._closed = False
        self._release_lock = threading.Lock()
        self._close_episode = False

    def tool_specs(self) -> tuple[Any, ...]:
        return tuple(
            spec
            for spec in self._environment.tool_specs()
            if spec.tool_id in self._allowed_tool_ids
        )

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._initialized or self._closed:
            raise EnvironmentLifecycleError("Workflow stage may be initialized only once")
        if context.task_id != self._task.task_id:
            raise ValueError("Workflow stage task identity does not match its bound invocation")
        expected_prompt = self._task.metadata.get("environment_user_prompt", self._task.prompt)
        if context.user_prompt != expected_prompt:
            raise ValueError("Workflow stage prompt does not match its bound invocation")
        interaction = self._runner._interaction
        if interaction is None or self._runner.episode_done():
            raise EnvironmentLifecycleError("Workflow stage requires a live bound Episode")
        self._initialized = True
        if self._environment.session is None:
            initial = self._environment.init(
                replace(
                    context,
                    session_id=interaction.reset_context.episode_id,
                    task_id=interaction.task.task_id,
                    user_prompt=interaction.task.instruction,
                )
            )
        else:
            initial = self._environment.current_input()

        # Environment-authored observation replaces AgentTask.prompt in the
        # Runtime. Explicitly retain the stage's public template next to it;
        # neither the benchmark instruction nor private reset payload changes.
        stage_prompt = f"Current stage instruction:\n{expected_prompt}"
        if isinstance(initial.observation, str):
            observation: Any = f"{initial.observation}\n\n{stage_prompt}"
        else:
            observation = [*initial.observation, {"type": "text", "text": stage_prompt}]
        return replace(
            initial,
            observation=observation,
            metadata={
                **initial.metadata,
                "workflow_stage": {"task_id": self._task.task_id},
            },
        )

    def step(self, action: Any) -> EnvironmentTransition:
        if not self._initialized or self._done or self._closed:
            raise EnvironmentLifecycleError("Workflow stage step requires an active invocation")
        if self._runner.episode_done():
            raise EnvironmentLifecycleError("cannot act after the Episode has ended")
        self._runner._environment_turns += 1
        transition = self._environment.step(
            action,
            allowed_tool_ids=self._allowed_tool_ids,
            workflow_scope={
                "invocation_id": self._task.task_id,
                "step_id": self._task.metadata.get("workflow_step_id"),
                "role": self._task.metadata.get("role"),
                "iteration": self._task.metadata.get("iteration"),
            },
        )
        transition = replace(
            transition,
            metadata={
                **transition.metadata,
                "workflow_environment_turn": self._runner._environment_turns,
            },
        )
        if transition.done:
            self._done = True
            if transition.termination_reason == "internal_error":
                self._runner._interaction.latch_fatal(
                    RuntimeError("Workflow stage Environment failed internally")
                )
            return transition
        finish_request = _accepted_finish_request(transition)
        if finish_request is not None or (
            not self._allowed_tool_ids and project_model_action(action) is None
        ):
            return self._finish_stage(transition, "final", finish_request=finish_request)
        if self._runner.remaining_environment_turns() == 0:
            return self._finish_stage(transition, "max_turns")
        return transition

    def _finish_stage(
        self,
        transition: EnvironmentTransition,
        reason: str,
        *,
        finish_request: Mapping[str, Any] | None = None,
    ) -> EnvironmentTransition:
        self._done = True
        stage: dict[str, Any] = {
            "task_id": self._task.task_id,
            "completed": reason == "final",
            "episode_done": self._runner.episode_done(),
        }
        if finish_request is not None:
            # Only Common's validated, permitted finish can author a stage
            # result. The Workflow uses this explicit summary ahead of any
            # accompanying response text and retains both in the evidence.
            arguments = finish_request.get("arguments", {})
            summary = arguments.get("summary")
            if isinstance(summary, str):
                stage["output_text"] = summary
        # `done` ends the Runtime's invocation. The public observation still
        # says the physical environment is live, with no fabricated failure or
        # success. In particular, an AgentVerifier may parse a normal `final`.
        return replace(
            transition,
            done=True,
            termination_reason=reason,
            metadata={
                **transition.metadata,
                "termination_reason": reason,
                "workflow_stage": stage,
            },
        )

    def project_response(self, response: object) -> Any:
        return self._environment.project_response(response)

    def continuation_messages(
        self, response: object, transition: object
    ) -> tuple[Mapping[str, Any], ...]:
        return self._environment.continuation_messages(response, transition)

    def terminate(self, reason: str) -> None:
        if self._closed or self._done:
            return
        self._done = True
        if reason not in {"max_turns", "final", "completed", "finish"}:
            # Cancellation, protocol faults and timeouts must end the shared
            # episode too; only normal Runtime stage exits are detach-only.
            self._environment.terminate(reason)
            if self._runner._interaction is not None:
                self._runner._interaction.latch_fatal(
                    RuntimeError(f"Workflow stage Runtime terminated: {reason}")
                )

    def close(self) -> None:
        with self._release_lock:
            if self._closed:
                return
            self._closed = True
            close_episode = self._close_episode
        if self._runner._active_stage is self:
            self._runner._active_stage = None
        if close_episode:
            self._environment.close()

    def close_episode_when_released(self) -> None:
        """Let the Runtime finish an outstanding action before final cleanup."""

        with self._release_lock:
            self._close_episode = True
            close_now = self._closed
        if close_now:
            self._environment.close()
