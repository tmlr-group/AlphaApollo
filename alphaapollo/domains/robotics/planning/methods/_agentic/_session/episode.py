# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Single-episode lifecycle, task preparation, and outcome/failure evidence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods._agentic._session.environment import (
    build_robot_environment,
    build_tool_executors,
    build_vla_provider,
)
from alphaapollo.domains.robotics.planning.methods._agentic._session.memory import (
    _episode_task_key,
)
from alphaapollo.domains.robotics.planning.methods._agentic._session.services import (
    check_locate_service,
    check_vla_service,
    locate_service_evidence,
)
from alphaapollo.domains.robotics.planning.methods._agentic._session.workspace import (
    build_episode_workspace,
)
from alphaapollo.domains.robotics.planning.methods._agentic.finish_environment import (
    _EvaluationFinishEnvironment,
)
from alphaapollo.domains.robotics.planning.methods._agentic.idle_fallback import (
    IdleFallbackEnvironment,
)
from alphaapollo.domains.robotics.planning.methods._agentic.outcome import (
    AgenticRunFailure,
    AgenticRunOutcome,
    agent_usage,
)
from alphaapollo.domains.robotics.planning.methods._agentic.vla_provider import (
    AgenticVLAProvider,
)
from alphaapollo.reasoning.agents import AgentResult, AgentTask
from alphaapollo.tool_execution.environments import EnvironmentState

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.methods._agentic._session.session import (
        AgentEpisodeSession,
    )


class AgentEpisode:
    """One interaction's task, tool resources, and outcome evidence.

    A stage may outlive the caller while an external action drains. All mutable
    episode state belongs here, so delayed release cannot affect a later run.
    """

    def __init__(self, session: AgentEpisodeSession, interaction: EpisodeInteraction) -> None:
        self._session = session
        self.interaction = interaction
        self._provider: AgenticVLAProvider | None = None
        self._evidence_environment: RobotEnvironment | None = None
        self._idle_fallback: IdleFallbackEnvironment | None = None
        self._toolset: Any = None
        self._result: AgentResult | None = None
        self._closed = False
        self._completed = False
        self.task: AgentTask
        self._task_key: str

    def _planner_instruction(self) -> str:
        """Current official task description without requiring prepare()."""

        task = self.interaction.task
        if task.benchmark == "robodojo":
            from alphaapollo.domains.robotics.robodojo_requirements import planner_instruction

            text = planner_instruction(
                task.backend_metadata.get("native_task"),
                self.interaction.observation.backend_metadata.get("detailed_instruction"),
            )
            if self._session._toolset is not None:
                from alphaapollo.domains.robotics.tools.default_toolset import task_message

                return task_message(text)
            return text
        return task.instruction

    def prepare(self) -> None:
        interaction = self.interaction
        self._check_locate_service()
        self._check_vla_service()

        task = interaction.task
        instruction = self._planner_instruction()
        metadata = dict(task.backend_metadata)
        metadata.pop("initial_state_index", None)
        payload = {
            "instruction": instruction,
            "benchmark": task.benchmark,
            "environment_version": task.environment_version,
            "backend_metadata": metadata,
            "initial_state_index": interaction.reset_context.initial_state_index,
            "simulator_seed": interaction.reset_context.simulator_seed,
        }
        episode_id = interaction.reset_context.episode_id
        task_metadata: dict[str, Any] = {
            "session_id": episode_id,
            "actor": "robotics-agent",
        }
        if self._session._toolset is None and (
            self._session._require_original_vla_instruction
            or ("vla_act" in self._session._tool_ids and not self._session._vla_review)
        ):
            task_metadata["agent_tool_schemas_from_environment"] = True
        # Rollouts of one benchmark task are separate prepared rows -- one per
        # initial state -- so the row id cannot key evidence between them. The
        # task identity the evaluator schedules by is suite plus task index.
        self._task_key = _episode_task_key(task, metadata)
        if self._session._memory is not None:
            # The Environment authors the first model message from the public
            # instruction, so recall travels beside it rather than inside the
            # prompt: the runtime appends this block after the environment
            # content and the Environment never sees it.
            recalled = self._session._memory.recall(
                task_key=self._task_key,
                instruction=instruction,
                episode_id=episode_id,
            )
            if recalled:
                task_metadata["agent_memory_context"] = recalled

        system = self._session._system_prompt
        requirements = self._session._task_requirements.get(str(metadata.get("task_name", "")))
        if requirements:
            system += (
                "\n\n## Additional task requirements\n\n"
                "These clarify the task instruction.\n\n"
                + "\n".join(f"- {line}" for line in requirements)
            )
        self.task = AgentTask(
            task_id=task.task_id,
            system=system,
            prompt=instruction,
            tools=self._session._tool_ids,
            # Carries session_id and actor, plus recalled memory when a
            # session is configured; built before the call so the
            # Environment content still authors the first message.
            metadata=task_metadata,
            task_payload=payload,
        )

    def _check_locate_service(self) -> None:
        check_locate_service(
            self._session._locate_service,
            self._session._locate_service_identity,
        )

    def _check_vla_service(self) -> None:
        check_vla_service(self._session._vla_service)

    def environment_factory(self, _task: object) -> object:
        robot = self._build_environment()
        environment = _EvaluationFinishEnvironment(robot, episode_task_id=self.task.task_id)
        policy = self._session._idle_fallback
        if policy is None:
            return environment
        self._idle_fallback = IdleFallbackEnvironment(
            environment,
            policy=policy,
            instruction=self.task.prompt,
            max_actions=self._session._max_vla_actions,
            deadline_monotonic=self.interaction.deadline_monotonic,
            session=lambda: robot.session,
        )
        return self._idle_fallback

    def episode_done(self) -> bool:
        """Read the single Agent's episode boundary without adding a turn counter."""

        return (
            self._closed
            or self.interaction.fatal_error is not None
            or self.interaction.terminal
            or (
                self._evidence_environment is not None
                and self._evidence_environment.state
                not in {EnvironmentState.CREATED, EnvironmentState.ACTIVE}
            )
        )

    def controller_terminated(self) -> bool:
        """Read physical/horizon completion without treating method limits as an oracle."""

        return self.interaction.terminal and self.interaction.fatal_error is None

    def _build_environment(self) -> RobotEnvironment:
        """Construct the sole public attachment and its episode-scoped tools."""

        from alphaapollo.domains.robotics.runtime import BackendRobotEpisode

        interaction = self.interaction
        if self._closed:
            raise RuntimeError("Agent Environment requested outside a bound Episode")
        backend = interaction.attach_backend()
        episode = BackendRobotEpisode(
            backend=backend,
            task=interaction.task,
            reset_context=interaction.reset_context,
        )

        def poison(error: BaseException) -> None:
            interaction.latch_fatal(error)
            if self._session._quarantine is not None:
                self._session._quarantine(error)

        provider = build_vla_provider(self._session, interaction, poison=poison)
        self._provider = provider
        executors, toolset = build_tool_executors(
            self._session,
            interaction,
            episode=episode,
            provider=provider,
            poison=poison,
        )
        if toolset is not None:
            self._toolset = toolset
        environment = build_robot_environment(
            self._session,
            interaction,
            episode=episode,
            executors=executors,
            toolset=toolset,
            planner_instruction=self._planner_instruction(),
            workspace_kwargs=self._episode_workspace(),
        )
        self._evidence_environment = environment
        return environment

    def _episode_workspace(self) -> dict[str, Any]:
        return build_episode_workspace(self._session._workspace)

    def completed_evidence(self) -> dict[str, Any]:
        from alphaapollo.reasoning.agents.evidence import agent_trajectory_record

        evidence: dict[str, Any] = {
            "vla_inferences": (list(self._provider.evidence) if self._provider is not None else [])
        }
        if self._evidence_environment is not None:
            evidence["robotics_execution"] = self._evidence_environment.execution_evidence
        if self._idle_fallback is not None:
            evidence["idle_fallback"] = self._idle_fallback.audit
        evidence.update(self._locate_service_evidence())
        if self._result is not None:
            workflow = self._result.metadata.get("workflow")
            if workflow is not None:
                from alphaapollo.domains.robotics.tools._shared import thaw_json

                evidence["workflow"] = thaw_json(workflow)
            try:
                evidence["trajectory"] = agent_trajectory_record(self._result)
            except Exception as exc:
                evidence["trajectory_unavailable"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
        return evidence

    def _locate_service_evidence(self) -> dict[str, Any]:
        return locate_service_evidence(
            self._session._locate_service_identity,
            self._toolset,
        )

    def complete(self, result: AgentResult) -> AgenticRunOutcome:
        if self._closed or self._completed:
            raise RuntimeError("Agent episode outcome may be completed only once while bound")
        self._completed = True
        self._result = result
        interaction = self.interaction
        if self._session._adapter is not None and self._provider is None:
            raise RuntimeError("Agent runtime did not construct its Episode VLA provider")
        turns = getattr(result, "turns", None)
        if not isinstance(turns, tuple):
            raise RuntimeError("Agent runtime returned an invalid trajectory result")
        usage = agent_usage(getattr(turn.generation_response, "usage", {}) for turn in turns)
        evidence = self.completed_evidence()
        fatal = interaction.fatal_error
        if fatal is not None:
            raise AgenticRunFailure(
                f"{type(fatal).__name__}: {fatal}",
                evidence=evidence,
            ) from fatal
        external = result.metadata.get("external")
        identity_error = external.get("identity_error") if isinstance(external, Mapping) else None
        if isinstance(identity_error, str) and identity_error.strip():
            raise AgenticRunFailure(
                f"External agent identity validation failed: {identity_error.strip()}",
                evidence=evidence,
            )
        # Staged only past the fatal gate, so a VLA outage or a latched
        # provider/identity failure never becomes evidence about the task.
        # The evaluator settles it once the Episode is valid and persisted.
        if self._session._memory is not None:
            self._session._memory.stage(
                task_key=self._task_key,
                instruction=self.task.prompt,
                episode_id=interaction.reset_context.episode_id,
                result=result,
            )
        termination_reason = getattr(result, "termination_reason", None)
        if termination_reason == "max_turns" and self._session._runtime_max_turns is not None:
            evidence["method_budget"] = {
                "kind": "agent_turns",
                "limit": self._session._runtime_max_turns,
                "used": len(turns),
                "exhausted": len(turns) == self._session._runtime_max_turns,
            }
        return AgenticRunOutcome(
            termination_reason=termination_reason,
            usage=usage,
            evidence=evidence,
        )

    def failure(self, exc: Exception) -> AgenticRunFailure:
        if isinstance(exc, AgenticRunFailure):
            if self._evidence_environment is None:
                return exc
            evidence = dict(exc.evidence)
            if self._provider is not None:
                # Workflow failures carry graph/trajectory evidence before the
                # episode collects its tools. This provider owns the latest
                # inference snapshot, even if the failure carries an older one.
                evidence["vla_inferences"] = list(self._provider.evidence)
            evidence["robotics_execution"] = self._evidence_environment.execution_evidence
            evidence.update(self._locate_service_evidence())
            return AgenticRunFailure(
                str(exc),
                evidence=evidence,
            )
        return AgenticRunFailure(
            f"{type(exc).__name__}: {exc}",
            evidence=self.completed_evidence(),
        )

    def close(self) -> None:
        # The single-agent runtime owns its Environment and its thread-affine
        # cleanup. Keep evidence alive until any in-flight owner releases it.
        self._closed = True
