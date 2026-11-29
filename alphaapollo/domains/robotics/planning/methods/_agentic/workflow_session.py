# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Episode-local tools and budget shared by sequential Workflow stages."""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.projection import project_model_action
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods._agentic.finish_environment import (
    _accepted_finish_request,
)
from alphaapollo.domains.robotics.planning.methods._agentic.outcome import (
    AgenticRunFailure,
    AgenticRunOutcome,
)
from alphaapollo.domains.robotics.planning.methods._agentic.session import (
    AgentEpisode,
    AgentEpisodeSession,
)
from alphaapollo.reasoning.agents import AgentResult, AgentTask
from alphaapollo.tool_execution.environments import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentLifecycleError,
    EnvironmentTransition,
)


class WorkflowHistory:
    """Project existing Environment evidence without revealing backend state.

    A requested target and a successful tool return do not prove that a target
    was reached. Keep both alongside measured step counters and public feedback.
    Full, unbounded audit evidence remains owned by the Environment.
    """

    def __init__(self) -> None:
        self._facts: deque[dict[str, Any]] = deque(maxlen=12)
        self._reports: deque[dict[str, Any]] = deque(maxlen=6)

    def record(self, transition: EnvironmentTransition, *, scope: Mapping[str, Any]) -> None:
        metadata = transition.metadata
        public = metadata.get("observation", {})
        request = metadata.get("tool_request")
        tool = public.get("tool", {})
        if isinstance(request, Mapping) and request["tool_id"] != "finish":
            ledger = metadata["robotics_execution"]["turn"]
            arguments = request.get("arguments", {})
            # 'reason' is the model's interpretation, not an actuator parameter.
            fact = deepcopy(
                {
                    **scope,
                    "tool_id": request["tool_id"],
                    "requested_arguments": {
                        key: value for key, value in arguments.items() if key != "reason"
                    },
                    "disposition": ledger.get("disposition"),
                    "tool_result": tool,
                    "policy_steps_before": ledger["episode_steps_before"],
                    "policy_steps_after": ledger["episode_steps_after"],
                    "observation": public.get("observation", {}),
                }
            )
            for key in ("requested_arguments", "tool_result", "observation"):
                if len(json.dumps(fact[key])) > 2000:
                    fact[key] = {"omitted": True, "reason": "public_history_size_limit"}
            self._facts.append(fact)
        report = public.get("planner_text")
        if isinstance(request, Mapping) and request["tool_id"] == "finish":
            report = request.get("arguments", {}).get("summary")
        if isinstance(report, str) and report.strip():
            self._reports.append(
                {
                    **scope,
                    "text": report[:2000],
                    "truncated": len(report) > 2000,
                    "unverified": True,
                }
            )
        # Bound text as well as row count: tool output and model prose vary in
        # size. Omission never turns a partial plan or claim into an executed act.
        for rows, limit in ((self._facts, 8000), (self._reports, 4000)):
            while len(rows) > 1 and len(json.dumps(list(rows))) > limit:
                rows.popleft()

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(
            {"execution_facts": list(self._facts), "model_reports": list(self._reports)}
        )


class WorkflowEpisodeSession(AgentEpisodeSession):
    """Share episode tools across stages without owning or invoking a Runtime."""

    def _new_episode(self, interaction: EpisodeInteraction) -> WorkflowEpisode:
        if self._runtime_max_turns is None:
            raise ValueError("a Workflow episode requires a total Environment turn budget")
        return WorkflowEpisode(self, interaction)

    def _bound_episode(self) -> WorkflowEpisode:
        episode = super()._bound_episode()
        assert isinstance(episode, WorkflowEpisode)
        return episode


class WorkflowEpisode(AgentEpisode):
    """One physical episode and its sequential, non-owning stage views."""

    def __init__(self, session: WorkflowEpisodeSession, interaction: EpisodeInteraction) -> None:
        super().__init__(session, interaction)
        self._environment: RobotEnvironment | None = None
        self._active_stage: _WorkflowStageEnvironment | None = None
        self._environment_turns = 0
        self._history = WorkflowHistory()

    def complete(self, result: AgentResult) -> AgenticRunOutcome:
        outcome = super().complete(result)
        evidence = dict(outcome.evidence)
        if outcome.termination_reason == "max_turns":
            evidence["method_budget"] = {
                "kind": "environment_turns",
                "limit": self._session._runtime_max_turns,
                "used": self._environment_turns,
                "exhausted": self._environment_turns == self._session._runtime_max_turns,
            }
        # External generations can dispatch several actions. Their recorded
        # trajectory is evidence, not the shared Environment budget counter.
        return replace(
            outcome,
            usage={**outcome.usage, "environment_turns": self._environment_turns},
            evidence=evidence,
        )

    def failure(self, exc: Exception) -> AgenticRunFailure:
        failure = super().failure(exc)
        return AgenticRunFailure(
            str(failure),
            evidence={
                **failure.evidence,
                "vla_inferences": list(self._provider.evidence) if self._provider else [],
            },
        )

    def close(self) -> None:
        super().close()
        stage = self._active_stage
        if stage is not None:
            # An external bridge may still own a running action after timeout.
            # Its eventual release closes this episode, never the next one.
            stage.close_episode_when_released()
        elif self._environment is not None:
            self._environment.close()

    def remaining_environment_turns(self) -> int:
        """Read the shared budget of actual Environment.step invocations.

        Native runtimes step once per generation; external runtimes step once
        per bridged action or final submission. Hidden external model calls are
        governed by the external session's own limits, not this counter.
        """

        assert self._session._runtime_max_turns is not None
        return max(0, self._session._runtime_max_turns - self._environment_turns)

    def episode_done(self) -> bool:
        """Stop after the oracle, policy/interaction budget, or a fatal exit."""

        return super().episode_done() or self.remaining_environment_turns() == 0

    def environment_factory(self, task: object) -> object:
        if not isinstance(task, AgentTask):
            raise TypeError("Workflow stage Environment requires an AgentTask")
        if self.episode_done():
            raise RuntimeError("cannot start a Workflow stage after the Episode has ended")
        if self._active_stage is not None:
            raise RuntimeError("one robot episode permits only one active Workflow stage")
        unexpected = set(task.tools) - set(self._session._tool_ids)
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
        episode: WorkflowEpisode,
        environment: RobotEnvironment,
        task: AgentTask,
    ) -> None:
        self._episode = episode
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
        interaction = self._episode.interaction
        if self._episode.episode_done():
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
        history = self._episode._history.snapshot()
        # Read-only diagnosis/planning stages need the real, backend-specialized
        # action schema to propose executable targets, without receiving grants.
        recovery_specs = [
            spec.to_openai_tool()
            for spec in self._environment.tool_specs()
            if spec.tool_id in {"control_arm", "control_body"}
            and spec.tool_id not in self._allowed_tool_ids
        ]
        stage_prompt = (
            "Public Workflow history (bounded): execution_facts record requests, tool outcomes "
            "and measured state, not proof that a requested target was reached. model_reports "
            "are unverified model claims, diagnoses or plans, never execution evidence.\n"
            f"{json.dumps(history, sort_keys=True)}\n\n"
            f"Current stage instruction:\n{expected_prompt}"
        )
        if recovery_specs:
            stage_prompt += (
                "\n\nRecovery tool reference for planning only; this grants no tools to this "
                "stage. The executor must validate each proposed action against a fresh "
                "observation before submitting it:\n"
                f"{json.dumps(recovery_specs, sort_keys=True)}"
            )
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
                "workflow_history": history,
            },
        )

    def step(self, action: Any) -> EnvironmentTransition:
        if not self._initialized or self._done or self._closed:
            raise EnvironmentLifecycleError("Workflow stage step requires an active invocation")
        if self._episode.episode_done():
            raise EnvironmentLifecycleError("cannot act after the Episode has ended")
        self._episode._environment_turns += 1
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
        self._episode._history.record(
            transition,
            scope={
                "step_id": self._task.metadata.get("workflow_step_id"),
                "role": self._task.metadata.get("role"),
                "iteration": self._task.metadata.get("iteration"),
            },
        )
        transition = replace(
            transition,
            metadata={
                **transition.metadata,
                "workflow_environment_turn": self._episode._environment_turns,
            },
        )
        if transition.done:
            self._done = True
            if transition.termination_reason == "internal_error":
                self._episode.interaction.latch_fatal(
                    RuntimeError("Workflow stage Environment failed internally")
                )
            return transition
        finish_request = _accepted_finish_request(transition)
        if finish_request is not None or (
            not self._allowed_tool_ids and project_model_action(action) is None
        ):
            return self._finish_stage(transition, "final", finish_request=finish_request)
        if self._episode.remaining_environment_turns() == 0:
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
            "episode_done": self._episode.episode_done(),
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
            self._episode.interaction.latch_fatal(
                RuntimeError(f"Workflow stage Runtime terminated: {reason}")
            )

    def close(self) -> None:
        with self._release_lock:
            if self._closed:
                return
            self._closed = True
            close_episode = self._close_episode
        if self._episode._active_stage is self:
            self._episode._active_stage = None
        if close_episode:
            self._environment.close()

    def close_episode_when_released(self) -> None:
        """Let the Runtime finish an outstanding action before final cleanup."""

        with self._release_lock:
            self._close_episode = True
            close_now = self._closed
        if close_now:
            self._environment.close()
