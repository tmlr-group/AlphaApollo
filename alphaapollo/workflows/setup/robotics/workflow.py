# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Run the shared Workflow graph inside one controller-owned robot episode.

Stage runtimes borrow their Environment from an explicit episode tool session.
This method directly invokes the shared executor and projects child trajectories;
the evaluator still decides success, validity, persistence, and memory settlement.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.planning.controller import EpisodeResult
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods.agentic import (
    AgentEpisodeSession,
    AgenticRunFailure,
    AgenticRunOutcome,
    context_exhaustion_stop,
)
from alphaapollo.reasoning.agents import AgentResult, AgentRuntime, AgentTask, AgentTurn
from alphaapollo.reasoning.agents.evidence import agent_trajectory_record, json_value
from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from alphaapollo.reasoning.verification.base import _validate_result_batch
from alphaapollo.records.workflow.models import WorkflowInput, WorkflowResult
from alphaapollo.records.workflow.storage import _step_result_record, _workflow_output_record
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.plans import WorkflowPlan as Workflow

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisode


@dataclass
class _StageInvocation:
    runtime: str
    task: AgentTask
    result: AgentResult | None = None
    error_type: str | None = None


@dataclass
class _CollectedStages:
    turns: list[AgentTurn]
    stages: list[dict[str, Any]]
    final_text: str
    initial_observation: Any
    initialization_metadata: dict[str, Any]
    last_reason: str


@dataclass
class _VerifierInvocation:
    verifier: str
    request: VerificationRequest
    result: VerificationResult | None = None
    error_type: str | None = None


class _RecordedVerifier(Verifier):
    """Retain normalized judgments even when a later graph node fails."""

    def __init__(
        self, name: str, verifier: Verifier, invocations: list[_VerifierInvocation]
    ) -> None:
        self._name = name
        self._verifier = verifier
        self._invocations = invocations

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        if len(requests) != 1:
            raise ValueError("a Robotics Workflow verifier requires exactly one invocation")
        invocation = _VerifierInvocation(self._name, requests[0])
        self._invocations.append(invocation)
        try:
            results = _validate_result_batch(
                requests,
                self._verifier.verify_batch(requests),
                verifier=f"verifier {self._name!r}",
            )
            invocation.result = results[0]
        except BaseException as exc:
            invocation.error_type = type(exc).__name__
            raise
        return results


class _RecordedStageRuntime(AgentRuntime):
    def __init__(
        self,
        name: str,
        runtime: AgentRuntime,
        invocations: list[_StageInvocation],
        session: AgentEpisodeSession,
        *,
        single_agent: bool = False,
    ) -> None:
        self._name = name
        self._runtime = runtime
        self._invocations = invocations
        self._session = session
        self._single_agent = single_agent
        # The single Agent's role prompt is the session prompt; the episode task
        # extends it per task (declared task requirements), so that one is used.
        self.episode_system: str | None = None

    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        if len(tasks) != 1:
            raise ValueError("a Robotics Workflow stage requires exactly one invocation")
        if self._single_agent and self.episode_system:
            tasks = [replace(tasks[0], system=self.episode_system)]
        invocation = _StageInvocation(self._name, tasks[0])
        self._invocations.append(invocation)
        try:
            invocation.result = self._runtime.run(tasks[0])
            if self._single_agent:
                # One Agent's original result reaches the episode/controller
                # unchanged, including external-provider failure metadata.
                # Graph stages instead need a fatal gate before scheduling
                # another runtime against the same physical episode.
                return [invocation.result]
            external = invocation.result.metadata.get("external", {})
            identity_error = (
                external.get("identity_error") if isinstance(external, Mapping) else None
            )
            failed_return = invocation.result.termination_reason in {
                "external_error",
                "truncated",
                "runtime_error",
                "timeout",
                "cancelled",
                "internal_error",
            }
            # Returned Runtime stops still belong to the controller: its
            # measured oracle/horizon outranks them. Identity violations and
            # raised failures remain fatal; a method budget grants no exemption.
            if identity_error or (failed_return and not self._session.controller_terminated()):
                raise RuntimeError(
                    f"Workflow stage {tasks[0].task_id!r} failed: "
                    f"{identity_error or invocation.result.termination_reason}"
                )
            if invocation.result.turns:
                stage = invocation.result.turns[-1].environment_transition.metadata.get(
                    "workflow_stage", {}
                )
                output_text = stage.get("output_text") if isinstance(stage, Mapping) else None
                if isinstance(output_text, str):
                    # The validated finish summary is the explicit stage output,
                    # including when the response also contains ordinary text.
                    # Preserve the original response in the trajectory.
                    invocation.result = replace(invocation.result, final_text=output_text)
        except BaseException as exc:
            invocation.error_type = type(exc).__name__
            raise
        return [invocation.result]


class RoboticsWorkflowMethod:
    """Execute a graph directly against one controller-owned episode.

    Stage runtimes receive the session environment factory during composition.
    The aggregate AgentResult is evidence for persistence and memory, never an
    extra Runtime invocation or an authority on simulator success.
    """

    def __init__(
        self,
        workflow: Workflow,
        session: AgentEpisodeSession,
        runtimes: Mapping[str, AgentRuntime],
        *,
        branch_index: int | None = None,
        single_agent: bool = False,
        physical_form_routing: Any | None = None,
    ) -> None:
        if single_agent and (
            len(workflow.config.steps) != 1
            or workflow.config.steps[0].kind != "agent"
            or workflow.config.transitions
            or workflow.config.ensemble is not None
        ):
            raise ValueError("single-Agent episode semantics require one Agent output node")
        if workflow.config.ensemble is not None and branch_index is None:
            raise ValueError("Robotics Workflow branches cannot share one mutable episode")
        self._workflow = workflow
        self._branch_index = branch_index
        self._session = session
        self._single_agent = single_agent
        self._physical_form_routing = physical_form_routing
        self._invocations: list[_StageInvocation] = []
        self._verifier_invocations: list[_VerifierInvocation] = []
        self.runtimes = {
            name: _RecordedStageRuntime(
                name, runtime, self._invocations, session, single_agent=single_agent
            )
            for name, runtime in runtimes.items()
        }
        self._verifiers: Mapping[str, Verifier] | None = None

    def bind_verifiers(self, verifiers: Mapping[str, object]) -> None:
        if self._verifiers is not None:
            raise RuntimeError("Workflow verifiers are already bound")
        self._verifiers = {
            name: _RecordedVerifier(name, verifier, self._verifier_invocations)
            for name, verifier in verifiers.items()
        }

    def run_episode(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        interaction.raise_if_fatal()
        try:
            direct_outcome = self._maybe_run_vla_direct(interaction)
            if direct_outcome is not None:
                interaction.raise_if_fatal()
                return direct_outcome
            with self._session.episode(interaction) as episode:
                result = self._run_workflow(episode.task, episode)
                outcome = episode.complete(result)
                interaction.raise_if_fatal()
                return outcome
        except Exception as exc:
            stop = context_exhaustion_stop(exc)
            if stop is not None and interaction.fatal_error is None:
                return stop
            interaction.latch_fatal(exc)
            raise

    def _opening_instruction_for_routing(self, interaction: EpisodeInteraction) -> str:
        task = interaction.task
        observation = interaction.observation
        meta = getattr(observation, "backend_metadata", None)
        detailed = meta.get("detailed_instruction") if isinstance(meta, Mapping) else None
        if getattr(task, "benchmark", None) == "robodojo":
            from alphaapollo.domains.robotics.robodojo_requirements import planner_instruction

            native_task = (
                task.backend_metadata.get("native_task")
                if isinstance(task.backend_metadata, Mapping)
                else None
            )
            if isinstance(native_task, str) and native_task:
                return planner_instruction(native_task, detailed)
        if isinstance(detailed, str) and detailed.strip():
            return detailed
        return str(task.instruction)

    def _maybe_run_vla_direct(self, interaction: EpisodeInteraction) -> AgenticRunOutcome | None:
        if (
            not self._single_agent
            or self._physical_form_routing is None
            or self._physical_form_routing.mode != "vla_direct"
        ):
            return None
        from alphaapollo.domains.robotics.environment.physical_form_routing import (
            resolve_opening_route,
        )

        adapter = getattr(self._session, "_adapter", None)
        instruction = self._opening_instruction_for_routing(interaction)
        _, route_evidence = resolve_opening_route(
            instruction,
            self._physical_form_routing,
            vla_available=adapter is not None,
        )
        if route_evidence["dispatch"] != "direct_vla_bypass" or adapter is None:
            return None

        from alphaapollo.domains.robotics.planning.controller import DriverRequest
        from alphaapollo.domains.robotics.planning.methods.direct import DirectEvaluationMethod
        from alphaapollo.domains.robotics.runtime import to_public_robot_observation

        direct = DirectEvaluationMethod(adapter)
        if interaction.supports_action_capabilities:
            direct.validate_action_capabilities(interaction.action_capabilities())
        prediction_horizon = int(getattr(self._session, "_prediction_horizon", 50))
        replan_steps = int(getattr(self._session, "_replan_steps", 10))
        task_meta = interaction.task.backend_metadata
        suite = str(
            (task_meta.get("suite") if isinstance(task_meta, Mapping) else None)
            or interaction.task.benchmark
            or "robotics"
        )
        inferences = 0
        while not interaction.terminal and interaction.remaining_policy_steps > 0:
            request = DriverRequest(
                episode_id=interaction.reset_context.episode_id,
                instruction=interaction.task.instruction,
                suite=suite,
                task_index=0,
                rollout_index=0,
                initial_state_index=interaction.reset_context.initial_state_index,
                observation=to_public_robot_observation(interaction.observation),
                prediction_horizon=prediction_horizon,
                remaining_policy_steps=interaction.remaining_policy_steps,
                call_index=inferences,
                episode_execution_id=interaction.episode_execution_id,
            )
            decision = direct.decide(request)
            inferences += 1
            limit = min(replan_steps, interaction.remaining_policy_steps, len(decision.actions))
            if limit <= 0:
                break
            for action in decision.actions[:limit]:
                interaction.execute_policy(action)
                if interaction.terminal:
                    break
        return AgenticRunOutcome(
            termination_reason=interaction.termination_reason or "completed",
            usage={"vla_inference_calls": inferences},
            evidence={
                "physical_form_routing": route_evidence,
                "vla_direct": {
                    "inferences": inferences,
                    "policy_steps": interaction.policy_steps,
                },
            },
        )

    def settle_episode_memory(self, *, episode_id: str, accepted: bool) -> None:
        self._session.settle_episode_memory(episode_id=episode_id, accepted=accepted)

    def settle_episode_result(self, *, result: EpisodeResult, accepted: bool) -> None:
        self._session.settle_episode_result(result=result, accepted=accepted)

    def close(self) -> None:
        """Run resources own runtimes/services; the episode scope owns its tools."""

    def _run_workflow(self, task: AgentTask, episode: AgentEpisode) -> AgentResult:
        if self._verifiers is None:
            raise RuntimeError("Workflow verifiers have not been bound")
        self._invocations.clear()
        self._verifier_invocations.clear()
        if self._single_agent:
            for runtime in self.runtimes.values():
                runtime.episode_system = task.system
        # Stage tasks inherit the episode's public context and schema binding.
        # The reset selection travels through the private task_payload channel.
        workflow_input = WorkflowInput(
            input_id=str(task.metadata.get("session_id", task.task_id)),
            problem=task.prompt,
            metadata={
                key: json_value(task.metadata[key])
                for key in (
                    "session_id",
                    "agent_memory_context",
                    "agent_tool_schemas_from_environment",
                )
                if key in task.metadata
            },
            task_payload=task.task_payload,
        )
        result: WorkflowResult | None = None
        try:
            executor = WorkflowExecutor(
                self._workflow,
                self.runtimes,
                self._verifiers,
                stop_condition=episode.episode_done,
                branch_index=self._branch_index,
            )
            result = executor.run(workflow_input)
            aggregate = self._aggregate(task, result, episode=episode)
            if result.status != "completed" and not episode.episode_done():
                raise RuntimeError("Robotics Workflow ended without its output or an episode stop")
            return aggregate
        except AgenticRunFailure:
            raise
        except Exception as exc:
            aggregate = self._aggregate(task, result, episode=episode, failed=True)
            raise AgenticRunFailure(
                f"Robotics Workflow failed: {type(exc).__name__}: {exc}",
                evidence={
                    "workflow": json_value(aggregate.metadata["workflow"]),
                    "trajectory": agent_trajectory_record(aggregate),
                },
            ) from exc

    def _collect_stage_trajectories(self) -> _CollectedStages:
        turns: list[AgentTurn] = []
        stages: list[dict[str, Any]] = []
        final_text = ""
        initial_observation = None
        initialization_metadata: dict[str, Any] = {}
        last_reason = "completed"
        for invocation in self._invocations:
            child = invocation.result
            stage: dict[str, Any] = {
                "runtime": invocation.runtime,
                "invocation_id": invocation.task.task_id,
                "step_id": invocation.task.metadata.get("workflow_step_id"),
                "role": invocation.task.metadata.get("role"),
                "iteration": invocation.task.metadata.get("iteration"),
                "first_turn_index": len(turns),
                "turn_count": 0 if child is None else len(child.turns),
                "termination_reason": None if child is None else child.termination_reason,
                "error_type": invocation.error_type,
            }
            if child is not None:
                stage["metadata"] = json_value(child.metadata)
                stage["final_text"] = child.final_text
                if initial_observation is None:
                    initial_observation = child.initial_observation
                    initialization = child.metadata.get("environment_init")
                    if isinstance(initialization, Mapping):
                        initialization_metadata["environment_init"] = json_value(initialization)
                final_text = child.final_text
                last_reason = child.termination_reason
                for turn in child.turns:
                    transition = turn.environment_transition
                    observation = transition.metadata.get("observation", {})
                    if (
                        not self._single_agent
                        and transition.done
                        and isinstance(observation, Mapping)
                        and observation.get("environment_terminated") is False
                    ):
                        # A Runtime trajectory ends at each stage. The episode
                        # projection remains live there and retains the original
                        # terminal fact explicitly, so it can be reconstructed.
                        transition = replace(
                            transition,
                            done=False,
                            success=None,
                            termination_reason=None,
                            metadata={
                                **json_value(transition.metadata),
                                "workflow_stage_termination_reason": transition.termination_reason,
                            },
                        )
                    turns.append(replace(turn, index=len(turns), environment_transition=transition))
            stages.append(stage)
        return _CollectedStages(
            turns=turns,
            stages=stages,
            final_text=final_text,
            initial_observation=initial_observation,
            initialization_metadata=initialization_metadata,
            last_reason=last_reason,
        )

    def _workflow_metadata(
        self,
        result: WorkflowResult | None,
        stages: list[dict[str, Any]],
        *,
        episode: AgentEpisode,
        failed: bool,
    ) -> dict[str, Any]:
        return {
            "name": self._workflow.name,
            "status": "failed" if failed else result.status if result else "incomplete",
            "selected_step_id": None if result is None else result.selected_step_id,
            "episode_stopped": episode.episode_done() if not failed else False,
            "stages": stages,
            "output": (
                None
                if result is None or result.output is None
                else _workflow_output_record(result.output, include_payload=True)
            ),
            "steps": (
                None if result is None else [_step_result_record(step) for step in result.steps]
            ),
            "verifications": [
                {
                    "verifier": invocation.verifier,
                    "request_id": invocation.request.request_id,
                    "step_id": invocation.request.metadata.get("workflow_step_id"),
                    "iteration": invocation.request.metadata.get("iteration"),
                    "candidate_ref": invocation.request.candidate_ref,
                    "candidate_sha256": invocation.request.candidate_sha256,
                    "error_type": invocation.error_type,
                    "output": (
                        None
                        if invocation.result is None
                        else _workflow_output_record(invocation.result, include_payload=True)
                    ),
                }
                for invocation in self._verifier_invocations
            ],
        }

    def _aggregate(
        self,
        task: AgentTask,
        result: WorkflowResult | None,
        *,
        episode: AgentEpisode,
        failed: bool = False,
    ) -> AgentResult:
        collected = self._collect_stage_trajectories()
        reason = "completed"
        if collected.last_reason not in {"final", "completed", "finish", "max_turns"}:
            # An infrastructure exit must reach the controller unchanged; a
            # graph stop does not turn it into an ordinary benchmark failure.
            reason = collected.last_reason
        if failed:
            reason = "workflow_error"
        elif (
            not self._single_agent
            and reason == "completed"
            and episode.remaining_environment_turns() == 0
        ):
            reason = "max_turns"
        workflow_meta = self._workflow_metadata(
            result, collected.stages, episode=episode, failed=failed
        )
        aggregate = AgentResult(
            task_id=task.task_id,
            final_text=collected.final_text,
            turns=tuple(collected.turns),
            termination_reason=reason,
            initial_observation=collected.initial_observation,
            metadata={**collected.initialization_metadata, "workflow": workflow_meta},
        )
        if self._single_agent and not failed:
            if len(self._invocations) != 1 or self._invocations[0].result is None:
                raise RuntimeError("single-Agent Workflow must return exactly one trajectory")
            child = self._invocations[0].result
            # Workflow adds attribution, not a new episode or budget unit. Keep
            # the Agent's finish/max_turns reason, transitions, provider/session
            # metadata, and external result intact for evaluation and memory.
            return replace(
                child,
                task_id=task.task_id,
                metadata={**child.metadata, "workflow": workflow_meta},
            )
        return aggregate
