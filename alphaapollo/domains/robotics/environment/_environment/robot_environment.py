# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The agent-facing robotic environment for one manipulation episode.

One planner action is one tool call, mirroring the coding environment's turn
shape. The environment is backend-agnostic: a simulator (LIBERO, ...) or a
physical robot is injected as an episode-bound :class:`RobotEpisode`, and the
semantic robotics tools (``vla_act``, ``segment``, ``finish``, ...) are
executed through the shared ``ToolBridge``.

The backend decides task completion and success. The environment also stops an
episode on explicit budgets or internal failures. Planner prose and
``finish(...)`` are recorded as agent claims but never scored.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from alphaapollo.domains.robotics.environment._environment.construction import (
    TERMINATION_ENVIRONMENT,
    ArtifactLoader,
    bind_robot_relay,
    build_catalog_setup,
    validate_budget_options,
    validate_core_options,
    wire_feedback_and_prompt_layers,
)
from alphaapollo.domains.robotics.environment._environment.evidence import (
    ExecutionTurnLedger,
    build_execution_evidence,
    record_step,
)
from alphaapollo.domains.robotics.environment._environment.feedback import (
    PendingActionFeedback,
    TurnFeedback,
    add_observation_context,
    format_turn,
)
from alphaapollo.domains.robotics.environment._environment.lifecycle import (
    build_current_input,
    close_environment,
    init_environment,
)
from alphaapollo.domains.robotics.environment._environment.step import (
    ProgramActionResult,
    execute_step,
)
from alphaapollo.domains.robotics.environment._environment.workspace import build_workspace
from alphaapollo.domains.robotics.environment._recording import RobotEventRecorder
from alphaapollo.domains.robotics.environment.feedback_budget import FeedbackBudget
from alphaapollo.domains.robotics.environment.projection import (
    continuation_from_response,
    project_model_response,
)
from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    RobotEpisode,
    RobotEpisodeStatus,
)
from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal
from alphaapollo.records.trajectory.recorder import (
    EnvironmentEventKind,
    EnvironmentEventSink,
    NullEnvironmentEventSink,
)
from alphaapollo.tool_execution import ToolRequest
from alphaapollo.tool_execution.environments.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentLifecycleError,
    EnvironmentSession,
    EnvironmentState,
    EnvironmentTransition,
)
from alphaapollo.tool_execution.environments.default.bridge import ToolBridge
from alphaapollo.tool_execution.environments.default.projection import FeedbackMode
from alphaapollo.tool_execution.tools import ToolCatalog


class RobotEnvironment(BaseEnvironment[str, Any]):
    """One public episode capability between an agent runtime and robotics tools.

    Two budgets are enforced because one tool call can span many simulator
    steps. ``max_turns`` counts structured Agent decisions, including rejected
    requests; planner prose does not consume it. ``max_episode_steps`` is the
    Episode's authoritative count of low-level simulator actions.
    """

    def __init__(
        self,
        *,
        episode: RobotEpisode,
        instruction: str,
        task_id: str,
        benchmark: str,
        tool_bridge: ToolBridge,
        event_sink: EnvironmentEventSink | None = None,
        max_turns: int | None = None,
        max_episode_steps: int | None = None,
        deadline_monotonic: float | None = None,
        publish_remaining_time: bool = True,
        tool_timeout_s: float | None = None,
        feedback_mode: FeedbackMode = "differentiated",
        action_feedback: bool = False,
        finish_tool_id: str | None = "finish",
        load_artifact: ArtifactLoader | None = None,
        catalog: ToolCatalog | None = None,
        image_frame: str = "upright",
        episode_execution_id: str | None = None,
        feedback_budget: FeedbackBudget | None = None,
        feedback_artifact_store: Any = None,
        prompt_layers=None,
        original_time_budget_s=None,
        vla_public_facts=None,
        readonly_workspace: Any | None = None,
        workspace: Any | None = None,
        workspace_archive_dir: str | None = None,
        workspace_image_pointers: bool = False,
        workspace_compaction_guide: str | None = None,
        toolset: Any | None = None,
        toolset_finish_spec: Any | None = None,
    ) -> None:
        # Checked before the workspace is claimed or wrapped below.
        instruction, task_id, benchmark = validate_core_options(
            workspace_image_pointers=workspace_image_pointers,
            workspace_compaction_guide=workspace_compaction_guide,
            episode=episode,
            instruction=instruction,
            task_id=task_id,
            benchmark=benchmark,
            tool_bridge=tool_bridge,
            tool_timeout_s=tool_timeout_s,
            feedback_mode=feedback_mode,
            finish_tool_id=finish_tool_id,
            load_artifact=load_artifact,
            catalog=catalog,
        )
        max_turns, max_episode_steps = validate_budget_options(
            max_turns=max_turns,
            deadline_monotonic=deadline_monotonic,
            max_episode_steps=max_episode_steps,
            publish_remaining_time=publish_remaining_time,
        )
        catalogs = build_catalog_setup(
            catalog=catalog,
            benchmark=benchmark,
            finish_tool_id=finish_tool_id,
            toolset_finish_spec=toolset_finish_spec,
            feedback_budget=feedback_budget,
            feedback_artifact_store=feedback_artifact_store,
            image_frame=image_frame,
            prompt_layers=prompt_layers,
            action_feedback=action_feedback,
        )
        self._image_frame = image_frame
        self._direct_pose_feedback = catalogs.direct_pose_feedback
        self._body_control = catalogs.body_control
        self._episode = episode
        self._instruction = instruction
        self._task_id = task_id
        self._benchmark = benchmark
        self._tool_bridge = tool_bridge
        self._finish_catalog = catalogs.finish_catalog
        self._action_feedback = catalogs.action_feedback_ledger
        self._feedback_observation = None
        self._pending_action_feedback: PendingActionFeedback | None = None
        self._last_action_feedback = None
        self._catalog = catalogs.executable_catalog
        self._recorder = RobotEventRecorder(event_sink or NullEnvironmentEventSink())
        self._episode_execution_id = episode_execution_id
        self._environment_execution_id = str(uuid4())
        # One relay result per owning workspace call, consumed by the step pipeline.
        self._program_calls: dict[str, ProgramActionResult] = {}
        self._workspace_runtime, self._tool_bridge, self._catalog = build_workspace(
            self._tool_bridge,
            self._catalog,
            readonly_workspace=readonly_workspace,
            workspace=workspace,
            archive_dir=workspace_archive_dir,
            image_pointers=workspace_image_pointers,
            compaction_guide=workspace_compaction_guide,
            load_artifact=load_artifact,
            image_frame=image_frame,
        )
        self._workflow_control = None
        self._workflow_control_errors = []
        self._physical_form_routing_config = None
        self._physical_form_routing_vla_available = False
        self._physical_form_routing_evidence = None
        self._robot_relay = getattr(workspace, "robot_relay", None)
        self._boundary_journal = ExecutionJournal(self._environment_execution_id)
        self._execution_ledger = ExecutionTurnLedger()
        self._request_sequence = 0
        self._max_turns = max_turns
        self._max_episode_steps = max_episode_steps
        self._deadline_monotonic = deadline_monotonic
        # The deadline always reaches internal initialization metadata; only
        # this flag decides whether the model sees remaining_time_s.
        self._publish_remaining_time = publish_remaining_time
        self._tool_timeout_s = tool_timeout_s
        self._feedback_mode = feedback_mode
        self._finish_tool_id = finish_tool_id
        self._session: EnvironmentSession | None = None
        self._closed = False
        self._turns_used = 0
        self._steps_used = 0
        bind_loader = wire_feedback_and_prompt_layers(
            self,
            toolset=toolset,
            load_artifact=load_artifact,
            feedback_budget=feedback_budget,
            feedback_artifact_store=feedback_artifact_store,
            supplied_specs=catalogs.supplied_specs,
            prompt_layers=prompt_layers,
        )
        self._original_time_budget_s = original_time_budget_s
        self._vla_public_facts = vla_public_facts
        self._feedback: TurnFeedback | None = None
        self._agent_claim: str | None = None
        binding_query = getattr(self._robot_relay, "is_bound_to", None)
        owns_relay = (lambda: binding_query(self)) if callable(binding_query) else None
        # Roll back unused claims, and close an owned relay if setup fails after
        # binding. Opaque relay adapters keep their existing binding sequence.
        with self._workspace_runtime.claim_for_setup(
            self._environment_execution_id, has_owned_resources=owns_relay
        ):
            if bind_loader is not None and load_artifact is not None:
                bind_loader(load_artifact)
            if owns_relay is not None:
                bind_robot_relay(
                    self, workspace=workspace, executable_catalog=catalogs.executable_catalog
                )
        if owns_relay is None:
            bind_robot_relay(
                self, workspace=workspace, executable_catalog=catalogs.executable_catalog
            )

    @property
    def execution_evidence(self) -> dict[str, Any]:
        """Snapshot C-observed facts; caller copies cannot mutate the live ledger."""

        return build_execution_evidence(self)

    def fail_open_workflow_control(self, stage: str, exc: Exception) -> None:
        """Fail open on a workflow-control exception and disable control for this episode."""

        from alphaapollo.domains.robotics.environment._environment.evidence import (
            handle_workflow_control_error,
        )

        handle_workflow_control_error(self, stage, exc)

    def configure_workflow_control(self, config: Any) -> None:
        """Attach an opt-in deterministic workflow controller before ``init()``."""

        if self._session is not None or self._closed:
            raise EnvironmentLifecycleError("workflow_control must be configured before init()")
        if config is None:
            self._workflow_control = None
            return
        from alphaapollo.domains.robotics.environment.workflow_control import (
            WorkflowTelemetryController,
        )

        self._workflow_control = WorkflowTelemetryController(config)

    def configure_physical_form_routing(self, config: Any, *, vla_available: bool = False) -> None:
        """Attach opt-in opening physical-form routing before ``init()``."""

        if self._session is not None or self._closed:
            raise EnvironmentLifecycleError(
                "physical_form_routing must be configured before init()"
            )
        self._physical_form_routing_config = config
        self._physical_form_routing_vla_available = bool(vla_available)

    def tool_specs(self) -> tuple[Any, ...]:
        """Publish the same visible schemas that validate this Environment's calls."""

        specs = (*self._catalog.list_specs(), *self._finish_catalog.list_specs())
        if getattr(self, "_prompt_layers", None) is not None:
            from alphaapollo.domains.robotics.prompt_layers import enabled, tool_spec

            if enabled(self._prompt_layers, "L3"):
                specs = tuple(tool_spec(spec) for spec in specs)
        return specs

    @property
    def session(self) -> EnvironmentSession | None:
        return self._session

    @property
    def state(self) -> EnvironmentState:
        if self._session is None:
            return EnvironmentState.CLOSED if self._closed else EnvironmentState.CREATED
        return self._session.state

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        return init_environment(self, context)

    def current_input(self) -> EnvironmentInitResult:
        """Project the live episode for another agent without resetting its state."""

        return build_current_input(self)

    def step(
        self,
        action: Any,
        *,
        allowed_tool_ids: frozenset[str] | None = None,
        workflow_scope: Mapping[str, Any] | None = None,
        consume_turn: bool = True,
    ) -> EnvironmentTransition:
        return record_step(
            self,
            action,
            allowed_tool_ids=allowed_tool_ids,
            workflow_scope=workflow_scope,
            consume_turn=consume_turn,
        )

    def reject_tool_call(self, action: Any) -> EnvironmentTransition:
        """Account for an external SDK refusal without entering any tool handler."""

        return record_step(self, action, external_rejection=True)

    def _step(
        self,
        action: Any,
        *,
        allowed_tool_ids: frozenset[str] | None,
        evidence: dict[str, Any],
        external_rejection: bool = False,
        consume_turn: bool = True,
    ) -> EnvironmentTransition:
        return execute_step(
            self,
            action,
            allowed_tool_ids=allowed_tool_ids,
            evidence=evidence,
            external_rejection=external_rejection,
            consume_turn=consume_turn,
        )

    def record_program_actions(
        self,
        call_id: str,
        actions: int,
        terminal: EnvironmentTransition | None,
        workflow_pause: dict[str, Any] | None = None,
        workflow_push: dict[str, Any] | None = None,
    ) -> None:
        """The robot relay reports the actions a program relayed during one tool call."""

        if actions > 0:
            self._program_calls[call_id] = ProgramActionResult(
                actions, terminal, workflow_pause, workflow_push
            )

    def last_image_blocks(self) -> tuple[Mapping[str, Any], ...]:
        """Model-visible image blocks of the step that just returned."""

        feedback = self._feedback
        if feedback is None or feedback.image_blocks is None:
            return ()
        return tuple(feedback.image_blocks)

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        session = self._session
        if session is not None and session.state is EnvironmentState.ACTIVE:
            session.terminate(reason)
            self._recorder.emit(EnvironmentEventKind.TERMINATED, session, {"reason": reason})

    @property
    def records_compaction_summary(self) -> bool:
        """Whether this Environment keeps a workspace that stores summaries."""

        return self._workspace_runtime.records_compaction_summary

    @property
    def compaction_guide(self) -> str | None:
        """The focus for the agent's context summaries, when the memory aid is on."""

        return self._workspace_runtime.compaction_guide

    def record_compaction_summary(self, summary: str) -> bool:
        """Write the agent's context-compaction summary to the workspace."""

        if self._closed:
            return False
        return self._workspace_runtime.record_compaction_summary(summary)

    def close(self) -> None:
        close_environment(self)

    # ------------------------------------------------------------------
    # Runtime projection
    # ------------------------------------------------------------------
    def project_termination_reason(self, _reason: str) -> str:
        """Keep task verdicts private in external bridges after the episode ends."""

        return TERMINATION_ENVIRONMENT

    def project_response(self, response: object) -> Any:
        """Project a generation into the message shape ``normalize`` accepts."""

        return project_model_response(response)

    def continuation_messages(
        self,
        response: object,
        transition: object,
    ) -> tuple[Mapping[str, Any], ...]:
        feedback = self._feedback
        if bool(getattr(transition, "done", False)) or feedback is None:
            return ()
        return continuation_from_response(
            response,
            observation_text=feedback.observation_text,
            image_blocks=feedback.image_blocks,
            call_id=feedback.call_id,
        )

    def format_turn(self, payload: Mapping[str, Any]) -> str:
        """Model-visible text of a turn payload, for a wrapper that ends the episode itself."""

        return format_turn(self, payload)

    def _require_session(self) -> EnvironmentSession:
        if self._closed:
            raise EnvironmentLifecycleError("environment is closed")
        if self._session is None:
            raise EnvironmentLifecycleError("operation requires an initialized environment")
        self._session.require_active()
        return self._session

    def _remaining_steps(self) -> int | None:
        if self._max_episode_steps is None:
            return None
        return max(0, self._max_episode_steps - self._steps_used)

    def _observe_episode(self) -> tuple[PublicRobotObservation, RobotEpisodeStatus]:
        """Snapshot status once and retain consumed steps even if observation fails."""

        status = self._episode.status()
        self._steps_used = status.episode_steps_used
        return self._episode.observe(), status

    def _add_observation_context(
        self,
        payload: dict[str, Any],
        observation: PublicRobotObservation,
        request: ToolRequest | None = None,
    ) -> None:
        add_observation_context(self, payload, observation, request)
