# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The agent-facing robotic environment for one manipulation episode.

One planner action is one tool call, mirroring the coding environment's turn
shape. The environment is backend-agnostic: a simulator (LIBERO, ...)
or a physical robot is injected as an episode-bound :class:`RobotEpisode`, and the semantic
robotics tools (``vla_act``, ``segment``, ``finish``, ...) are executed through
the shared ``ToolBridge``.

The backend decides task completion and success. The environment also stops an
episode on explicit budgets or internal failures. Planner prose and
``finish(...)`` are recorded as agent claims but never scored.

Lifecycle, budget precedence and termination stay together here. Model-message
assembly lives in ``projection``; ``_recording`` owns audit payloads and sink
failure isolation. Neither module owns or decides episode state.
"""

from __future__ import annotations

import json
import logging
import math
import time
import traceback
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any
from uuid import uuid4

from alphacore.execution.tools.schemas import ToolCallRecord

from alphaapollo.domains.robotics.environment._observation_tools import ObservationTools
from alphaapollo.domains.robotics.environment._recording import (
    RobotEventRecorder,
    capture_model_action,
    capture_tool_error,
    capture_tool_request,
    capture_tool_response,
)
from alphaapollo.domains.robotics.environment.feedback_budget import (
    READ_FEEDBACK_SPEC,
    FeedbackBudget,
    PublicFeedbackArtifacts,
)
from alphaapollo.domains.robotics.environment.projection import (
    continuation_from_response,
    direct_pose_proprioception,
    format_observation,
    initial_model_content,
    is_review_proposal,
    load_observation_image_blocks,
    observation_payload,
    perception_overlay,
    project_model_action,
    project_model_response,
    region_overview_blocks,
)
from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    RobotEpisode,
    RobotEpisodeStatus,
    is_robot_episode,
)
from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal, execution_scope
from alphaapollo.domains.robotics.tools import (
    FINISH_SPEC,
    OBSERVATION_TOOL_SPECS,
    ROBOTICS_EXECUTABLE_SPECS,
)
from alphaapollo.records.trajectory.recorder import (
    EnvironmentEventKind,
    EnvironmentEventSink,
    NullEnvironmentEventSink,
    ensure_safe_environment_input,
)
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentLifecycleError,
    EnvironmentSession,
    EnvironmentState,
    EnvironmentTransition,
)
from alphaapollo.tool_execution.environments.default.bridge import ToolBridge, ToolBridgeResult
from alphaapollo.tool_execution.environments.default.projection import FEEDBACK_MODES, FeedbackMode
from alphaapollo.tool_execution.tools import ToolCatalog

__all__ = ["RobotEnvironment"]

ArtifactLoader = Callable[[Any], bytes]
logger = logging.getLogger(__name__)

# A tool call must end before the Episode deadline: the controller ends the Episode
# there, and a motion still stepping then fails the run as a resource error instead
# of a scored budget failure (g1v31 T3 l1: a pick_place started 44 s before the
# deadline). The margin covers one post-motion measurement and a VLA chunk.
_DEADLINE_MARGIN_S = 15.0

_TERMINATION_ENVIRONMENT = "environment_terminated"
_TERMINATION_TURNS = "max_turns_exhausted"
_TERMINATION_STEPS = "max_episode_steps_exhausted"
_TERMINATION_INTERNAL = "internal_error"


def _positive_int_or_none(value: object, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer when provided")
    return value


def _require_non_empty_string(value: object, *, name: str) -> str:
    if value is None:
        raise ValueError(f"{name} must be non-empty")
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value


def _tool_result_validity(result: ToolResponse | ToolError | None) -> tuple[bool, bool]:
    """Return (response format valid, tool action allowed), not task success."""

    if not isinstance(result, ToolError):
        return True, True
    if result.stage == "parse":
        return False, False
    if result.stage in {"catalog", "policy"}:
        return True, False
    return True, True


def _bridge_action(request: ToolRequest) -> dict[str, Any]:
    """Return the one structured call shape shared bridges can normalize."""

    return {
        "tool_calls": [
            {
                "id": request.call_id,
                "type": "function",
                "function": {
                    "name": request.tool_id,
                    "arguments": json.dumps(request.arguments, sort_keys=True),
                },
            }
        ]
    }


@dataclass(frozen=True, slots=True)
class _TurnFeedback:
    """Completed feedback retained for Runtime continuation and stage handoff.

    Native Runtimes normalize the transition before requesting continuation, so
    preloaded images stay here. Execution and transition construction consume
    local turn values, never this cache.
    """

    request: ToolRequest | None
    outcome: ToolResponse | ToolError | None
    call_id: str | None
    observation_text: str
    image_blocks: tuple[Mapping[str, Any], ...]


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
        identify_regions: Callable[[str], Mapping[int, str] | None] | None = None,
        feedback_budget: FeedbackBudget | None = None,
        feedback_artifact_store: Any = None,
        act_motion_intent: bool = False,
        act_motion_policies: bool = False,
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
        if type(act_motion_intent) is not bool:
            raise TypeError("act_motion_intent must be boolean")
        self._act_motion_intent = act_motion_intent
        # Checked before the workspace is claimed or wrapped below.
        if type(workspace_image_pointers) is not bool:
            raise TypeError("workspace_image_pointers must be boolean")
        if workspace_compaction_guide is not None and (
            not isinstance(workspace_compaction_guide, str)
            or not workspace_compaction_guide.strip()
        ):
            raise TypeError("workspace_compaction_guide must be non-empty text")
        if type(act_motion_policies) is not bool:
            raise TypeError("act_motion_policies must be boolean")
        self._act_motion_policies = act_motion_policies
        if not is_robot_episode(episode):
            raise TypeError("episode must implement RobotEpisode")
        instruction = _require_non_empty_string(instruction, name="instruction")
        task_id = _require_non_empty_string(task_id, name="task_id")
        benchmark = _require_non_empty_string(benchmark, name="benchmark")
        if not isinstance(tool_bridge, ToolBridge):
            raise TypeError("tool_bridge must implement ToolBridge")
        if tool_timeout_s is not None and (
            isinstance(tool_timeout_s, bool)
            or not isinstance(tool_timeout_s, (int, float))
            or not math.isfinite(tool_timeout_s)
            or tool_timeout_s <= 0
        ):
            raise ValueError("tool_timeout_s must be finite and positive when provided")
        if feedback_mode not in FEEDBACK_MODES:
            raise ValueError(
                f"unknown feedback_mode {feedback_mode!r}; expected one of {sorted(FEEDBACK_MODES)}"
            )
        if finish_tool_id is not None and (
            not isinstance(finish_tool_id, str) or not finish_tool_id.strip()
        ):
            raise ValueError("finish_tool_id must be non-empty")
        if load_artifact is not None and not callable(load_artifact):
            raise TypeError("load_artifact must be callable when provided")
        if catalog is not None and not isinstance(catalog, ToolCatalog):
            raise TypeError("catalog must be a ToolCatalog when provided")
        # None explicitly withholds the advisory stop; the default preserves
        # existing callers that rely on an automatically supplied finish tool.
        finish_spec = None
        if finish_tool_id is not None:
            base_finish = FINISH_SPEC if toolset_finish_spec is None else toolset_finish_spec
            finish_spec = (
                base_finish
                if finish_tool_id == base_finish.tool_id
                else replace(base_finish, tool_id=finish_tool_id)
            )
        # A caller-supplied catalog may legitimately declare the finish tool so
        # the model sees its schema -- `ROBOTICS_TOOL_SPECS` is exactly that,
        # `FINISH_SPEC` bundled with the executable specs, and
        # `build_robotics_tool_executors` registers no executor for it. That
        # declaration is not a collision. A *different* spec under the same id
        # is: the advisory claim would shadow it, so every call would validate
        # against the finish schema and never dispatch, silently disabling the
        # tool. Refuse that here rather than at runtime.
        # Absolute pose control needs measured-pose feedback and an explicit
        # grant; keep the legacy default catalog's observation boundary intact.
        supplied = catalog or ToolCatalog(
            tuple(
                spec
                for spec in ROBOTICS_EXECUTABLE_SPECS
                if spec.tool_id
                not in {"control_arm", "control_body", "navigate_to", "grasp_plan", "execute_grasp"}
            )
        )
        supplied_specs = supplied.list_specs(include_internal=True)
        if feedback_budget is not None:
            if not isinstance(feedback_budget, FeedbackBudget):
                raise TypeError("feedback_budget must be a FeedbackBudget")
            ids = {spec.tool_id for spec in supplied_specs}
            if not {"inspect_image", "review_history"} <= ids:
                raise ValueError("feedback_budget requires inspect_image and review_history grants")
            if READ_FEEDBACK_SPEC.tool_id in ids:
                raise ValueError("read_feedback is owned by the feedback budget")
            if image_frame != "upright":
                raise ValueError("feedback_budget requires upright images")
            from alphaapollo.domains.robotics.tools._shared import thaw_json

            guarded_specs = []
            for spec in supplied_specs:
                if spec.tool_id == "inspect_image":
                    parameters = thaw_json(spec.parameters)
                    parameters["properties"]["artifact_id"] = {
                        "type": "string",
                        "description": "Expected image ID from this episode image_references.",
                    }
                    spec = replace(spec, parameters=parameters)
                guarded_specs.append(spec)
            supplied = ToolCatalog((*guarded_specs, READ_FEEDBACK_SPEC))
            supplied_specs = supplied.list_specs(include_internal=True)
        elif feedback_artifact_store is not None:
            raise ValueError("feedback_artifact_store requires feedback_budget")
        if image_frame not in {"upright", "libero_policy"}:
            raise ValueError("image_frame must be 'upright' or 'libero_policy'")
        if image_frame == "libero_policy" and benchmark not in {"libero", "liberopro"}:
            raise ValueError("libero_policy feedback requires LIBERO or LIBERO-Pro")
        if image_frame == "libero_policy" and {spec.tool_id for spec in supplied_specs} - {
            "control_arm",
            "vla_act",
            "view_env_state",
            "read_robotics_skill",
            "finish",
        }:
            raise ValueError("pixel-based tools require image_frame='upright'")
        self._image_frame = image_frame
        supplied_ids = {spec.tool_id for spec in supplied_specs}
        # Absolute targets must use a fresh measured pose after *any* tool,
        # especially when the planner switches from a VLA chunk to direct control.
        self._direct_pose_feedback = bool(
            {"act", "control_arm", "control_body", "navigate_to"} & supplied_ids
        )
        self._body_control = bool({"control_body", "navigate_to"} & supplied_ids)
        self._grasp_tools = bool({"grasp_plan", "execute_grasp"} & supplied_ids)
        self._direct_pose_feedback = self._direct_pose_feedback or self._grasp_tools
        shadowed = next(
            (spec for spec in supplied_specs if spec.tool_id == finish_tool_id),
            None,
        )
        if shadowed is not None and shadowed != finish_spec:
            from alphaapollo.domains.robotics.prompt_layers import enabled, normalize, tool_spec

            expected = (
                tool_spec(finish_spec) if enabled(normalize(prompt_layers), "L3") else finish_spec
            )
            if shadowed != expected:
                raise ValueError(
                    f"finish_tool_id {finish_tool_id!r} collides with an executable "
                    "robotics tool; choose an id outside the catalog"
                )
        # Dispatch never reaches a finish-id entry -- `step` routes that id to
        # `_finish_catalog` -- so drop it here instead of holding an
        # unreachable duplicate whose owner is ambiguous.
        executable_catalog = (
            ToolCatalog(tuple(spec for spec in supplied_specs if spec.tool_id != finish_tool_id))
            if shadowed is not None
            else supplied
        )
        self._episode = episode
        self._instruction = instruction
        self._task_id = task_id
        self._benchmark = benchmark
        self._tool_bridge = tool_bridge
        self._finish_catalog = ToolCatalog(() if finish_spec is None else (finish_spec,))
        if type(action_feedback) is not bool:
            raise TypeError("action_feedback must be a boolean")
        self._action_feedback = None
        if action_feedback:
            from alphaapollo.domains.robotics.environment.action_feedback import (
                ActionFeedbackLedger,
                feedback_spec,
            )

            executable_catalog = ToolCatalog(
                tuple(
                    feedback_spec(spec)
                    for spec in executable_catalog.list_specs(include_internal=True)
                )
            )
            self._action_feedback = ActionFeedbackLedger()
        self._feedback_observation = None
        self._pending_action_feedback = None
        self._last_action_feedback = None
        self._catalog = executable_catalog
        self._recorder = RobotEventRecorder(event_sink or NullEnvironmentEventSink())
        self._episode_execution_id = episode_execution_id
        self._environment_execution_id = str(uuid4())
        if readonly_workspace is not None and workspace is not None:
            raise ValueError("supply only one episode workspace")
        self._workspace_evidence_key = (
            "workspace" if workspace is not None else "readonly_workspace"
        )
        self._readonly_workspace = readonly_workspace if workspace is None else workspace
        if self._readonly_workspace is not None:
            from alphaapollo.domains.robotics.environment._workspace import workspace_routes

            self._tool_bridge, self._catalog = workspace_routes(
                self._tool_bridge,
                self._catalog,
                self._readonly_workspace,
                self._environment_execution_id,
            )
        self._harness = None
        self._harness_observation: Any = None
        self._workspace_archive_dir = workspace_archive_dir
        if callable(getattr(workspace, "append", None)):
            from alphaapollo.domains.robotics.environment._harness_journal import HarnessJournal

            # Harness-written episode files (receipts, frames, summary) in the workspace.
            self._harness = HarnessJournal(
                workspace,
                load_artifact=load_artifact,
                image_frame=image_frame,
                image_pointers=workspace_image_pointers,
            )
        if workspace_image_pointers and self._harness is None:
            raise ValueError("workspace_image_pointers requires an episode workspace")
        if workspace_compaction_guide is not None and self._harness is None:
            raise ValueError("workspace_compaction_guide requires an episode workspace")
        self._compaction_guide = workspace_compaction_guide
        # Opt-in robot module: programs in the workspace container act through a
        # relay (robot_relay.py). The bash call that ran a program reports here how
        # many actions it relayed, any terminal transition, and any workflow pause/push.
        self._program_calls: dict[
            str,
            tuple[int, EnvironmentTransition | None, dict[str, Any] | None, dict[str, Any] | None],
        ] = {}
        self._workflow_control: Any | None = None
        self._physical_form_routing_config: Any | None = None
        self._physical_form_routing_vla_available: bool = False
        self._physical_form_routing_evidence: dict[str, Any] | None = None
        self._robot_relay = getattr(workspace, "robot_relay", None)
        if self._robot_relay is not None:
            # vla_act is granted to the model, never to programs: one call runs many
            # control steps chosen by a learned policy, and only the camera images,
            # which a program does not see, show what it did.
            self._robot_relay.bind(
                self,
                tool_specs=[
                    spec for spec in executable_catalog.list_specs() if spec.tool_id != "vla_act"
                ],
                workspace=workspace,
            )
        self._boundary_journal = ExecutionJournal(self._environment_execution_id)
        self._execution_turns: list[dict[str, Any]] = []
        self._execution_lock = Lock()
        self._request_sequence = 0
        self._max_turns = _positive_int_or_none(max_turns, name="max_turns")
        if deadline_monotonic is not None and (
            type(deadline_monotonic) not in (int, float) or not math.isfinite(deadline_monotonic)
        ):
            raise ValueError("deadline_monotonic must be finite when provided")
        self._deadline_monotonic = deadline_monotonic
        self._max_episode_steps = _positive_int_or_none(
            max_episode_steps,
            name="max_episode_steps",
        )
        self._identify_regions = identify_regions
        if type(publish_remaining_time) is not bool:
            raise TypeError("publish_remaining_time must be a boolean")
        # The deadline always reaches internal initialization metadata; only
        # this flag decides whether the model sees remaining_time_s.
        self._publish_remaining_time = publish_remaining_time
        self._tool_timeout_s = tool_timeout_s
        self._feedback_mode = feedback_mode
        self._finish_tool_id = finish_tool_id
        # An opt-in toolset owns the model-visible turn text and images.
        self._toolset = toolset
        self._toolset_outcome = None
        if toolset is not None and load_artifact is not None:
            toolset.bind_artifact_loader(load_artifact)
        self._load_artifact = load_artifact
        self._feedback_budget = feedback_budget
        self._feedback_artifacts = (
            PublicFeedbackArtifacts(feedback_budget, feedback_artifact_store)
            if feedback_budget is not None
            else None
        )
        observation_ids = {spec.tool_id for spec in OBSERVATION_TOOL_SPECS}
        self._observation_tool_ids = observation_ids.intersection(
            spec.tool_id for spec in supplied_specs
        )
        self._observation_tools = (
            ObservationTools(load_artifact) if self._observation_tool_ids else None
        )
        self._session: EnvironmentSession | None = None
        self._closed = False
        self._turns_used = 0
        self._steps_used = 0
        self._prompt_layers = None
        self._receipt_hints = None
        self._initial_prompt_context = None
        if prompt_layers is not None:
            from alphaapollo.domains.robotics.prompt_layers import (
                PublicReceiptHints,
                check_skill_grant,
                enabled,
                normalize,
            )

            self._prompt_layers = normalize(prompt_layers)
            check_skill_grant(self._prompt_layers, (spec.tool_id for spec in self.tool_specs()))
            if enabled(self._prompt_layers, "L5"):
                self._receipt_hints = PublicReceiptHints()
        self._original_time_budget_s = original_time_budget_s
        self._vla_public_facts = vla_public_facts
        self._feedback: _TurnFeedback | None = None
        self._agent_claim: str | None = None

    @property
    def execution_evidence(self) -> dict[str, Any]:
        """Snapshot C-observed facts; caller copies cannot mutate the live ledger.

        This is also available after close or a failed Runtime invocation. A
        dispatch return does not prove entry into any B-owned handler/model.
        """

        # Published rows never mutate. Copy references under the short lock,
        # then copy their payload outside it; a timed-out caller never waits
        # for the Environment/tool worker to finish.
        with self._execution_lock:
            turns = list(self._execution_turns)
        evidence = {
            "schema_version": 1,
            "episode_execution_id": self._episode_execution_id,
            "environment_execution_id": self._environment_execution_id,
            "coverage": "partial",
            "unavailable": [
                "external_ingress",
                "unreported_remote_model_execution",
                "earlier_retries",
            ],
            "turns": deepcopy(turns),
            "boundaries": self._boundary_journal.snapshot(),
        }
        if self._action_feedback is not None:
            evidence["action_feedback"] = self._action_feedback.snapshot()
        if self._readonly_workspace is not None:
            evidence[self._workspace_evidence_key] = self._readonly_workspace.execution_evidence
        if self._robot_relay is not None:
            evidence["robot_relay"] = self._robot_relay.execution_evidence
        if self._harness is not None:
            workspace_evidence = evidence[self._workspace_evidence_key]
            workspace_evidence["harness_errors"] = self._harness.errors
            # False when any receipt, frame or summary could not be written.
            workspace_evidence["harness_complete"] = not workspace_evidence["harness_errors"]
        if self._physical_form_routing_evidence is not None:
            evidence["physical_form_routing"] = deepcopy(self._physical_form_routing_evidence)
        if self._workflow_control is not None:
            evidence["workflow_control"] = self._workflow_control.snapshot()
        return evidence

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

    def _publish_execution_turn(self, evidence: dict[str, Any]) -> None:
        """Replace one immutable published row at an observed boundary."""

        row = deepcopy(evidence)
        with self._execution_lock:
            self._execution_turns[evidence["environment_turn"] - 1] = row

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
        if self._session is not None or self._closed:
            raise EnvironmentLifecycleError(f"init requires created state, got {self.state.value}")
        if context.user_prompt != self._instruction:
            raise ValueError("environment user_prompt must match the bound episode instruction")
        if context.task_id is not None and context.task_id != self._task_id:
            raise ValueError("environment task_id must match the bound episode task_id")
        session = EnvironmentSession(
            session_id=context.session_id,
            actor=context.actor,
            branch_id=context.branch_id,
        )
        session.activate()
        self._session = session
        try:
            if self._readonly_workspace is not None:
                # Setting up the container may take longer than one tool call on a
                # loaded host; the workspace bounds it (setup_timeout_s).
                setup_s = getattr(self._readonly_workspace, "setup_timeout_s", None)
                timeout_s = self._tool_timeout_s
                if setup_s is not None and timeout_s is not None:
                    timeout_s = max(timeout_s, setup_s)
                self._readonly_workspace.prepare(session.execution_context(timeout_s=timeout_s))
            reset = self._episode.reset()
            if self._receipt_hints is not None:
                self._receipt_hints.reset()
            if reset.status.done:
                raise RuntimeError("robot episode reset returned an already-terminal status")
            if self._body_control:
                from alphacore.environments.robotics.protocol import require_action_capabilities

                from alphaapollo.domains.robotics.runtime import read_robot_action_capabilities
                from alphaapollo.domains.robotics.tools.control_body import (
                    CONTROL_BODY_ACTION_REQUIREMENTS,
                )

                require_action_capabilities(
                    CONTROL_BODY_ACTION_REQUIREMENTS,
                    read_robot_action_capabilities(self._episode),
                )
            if self._grasp_tools:
                from alphaapollo.domains.robotics.runtime.grasp_geometry import read_grasp_geometry
                from alphaapollo.domains.robotics.tools.grasp import grasp_spec

                geometry = read_grasp_geometry(self._episode, observation=reset.observation)
                self._catalog = ToolCatalog(
                    tuple(
                        grasp_spec(spec, geometry)
                        if spec.tool_id in {"grasp_plan", "execute_grasp"}
                        else spec
                        for spec in self._catalog.list_specs(include_internal=True)
                    )
                )
            if self._action_feedback is not None:
                self._action_feedback.reset()
                self._feedback_observation = reset.observation
            if "act" in {spec.tool_id for spec in self._catalog.list_specs(include_internal=True)}:
                from alphaapollo.domains.robotics.tools.act import act_spec

                if self._act_motion_intent:
                    from alphaapollo.domains.robotics.tools.motion_act import motion_act_spec

                    act_spec = motion_act_spec
                if self._act_motion_policies:
                    from alphaapollo.domains.robotics.tools.motion_policy import policy_act_spec

                    act_spec = policy_act_spec

                self._catalog = ToolCatalog(
                    tuple(
                        act_spec(spec, self._episode)
                        for spec in self._catalog.list_specs(include_internal=True)
                    )
                )
            self._steps_used = reset.status.episode_steps_used
            public_observation = reset.observation
            image_blocks = (
                self._load_images(public_observation)
                if self._toolset is None
                else self._toolset.image_blocks(public_observation, None, self._load_artifact)
            )
            initial_observation = observation_payload(
                None,
                observation=public_observation,
                environment_terminated=False,
                environment_success=None,
                next_action_required=True,
                feedback_mode=self._feedback_mode,
                externalize_public_result=(
                    self._feedback_artifacts.externalize
                    if self._feedback_artifacts is not None
                    else None
                ),
            )
            self._add_observation_context(initial_observation, public_observation)
            if self._prompt_layers is not None:
                from alphaapollo.domains.robotics.prompt_layers import (
                    UNKNOWN,
                    VERSION,
                    enabled,
                    robot_card,
                    skills,
                )

                context_layers = {"version": VERSION, "levels": self._prompt_layers["levels"]}
                if enabled(self._prompt_layers, "L1"):
                    context_layers["robot_card"] = robot_card(self._episode, public_observation)
                    context_layers["robot_card"]["vla_execution"] = (
                        self._vla_public_facts or UNKNOWN
                    )
                if enabled(self._prompt_layers, "L2"):
                    context_layers["task_requirements"] = {
                        "instruction": self._instruction,
                        "max_episode_steps": self._max_episode_steps
                        if self._max_episode_steps is not None
                        else UNKNOWN,
                        "max_calls": self._max_turns if self._max_turns is not None else UNKNOWN,
                        "original_time_budget_s": self._original_time_budget_s
                        if self._original_time_budget_s is not None
                        else UNKNOWN,
                    }
                if enabled(self._prompt_layers, "L4"):
                    context_layers["skills"] = {
                        name: doc["summary"]
                        for name, doc in skills(spec.tool_id for spec in self.tool_specs()).items()
                    }
                self._initial_prompt_context = deepcopy(context_layers)
                initial_observation["prompt_layers"] = context_layers
            if self._harness is not None:
                self._harness.start(
                    instruction=self._instruction,
                    payload=initial_observation,
                    observation=public_observation,
                    context=initial_observation.get("prompt_layers"),
                )
                pointer = self._harness.take_image_pointer()
                if pointer is not None and image_blocks:
                    image_blocks = (pointer, *image_blocks)
            initial_view = (
                initial_observation
                if self._toolset is None
                else self._toolset.initial_text(public_observation, initial_observation)
            )
            if self._physical_form_routing_config is not None:
                from alphaapollo.domains.robotics.environment.physical_form_routing import (
                    resolve_opening_route,
                )

                vla_ready = (
                    self._physical_form_routing_vla_available
                    if self._physical_form_routing_config.mode == "vla_direct"
                    else (
                        self._physical_form_routing_vla_available
                        or "vla_act" in {spec.tool_id for spec in self.tool_specs()}
                    )
                )
                route_decision, route_evidence = resolve_opening_route(
                    self._instruction,
                    self._physical_form_routing_config,
                    vla_available=vla_ready,
                )
                self._physical_form_routing_evidence = route_evidence
                if self._physical_form_routing_config.publish_in_observation:
                    initial_view = dict(initial_view)
                    initial_view["physical_form_route"] = route_decision.public_observation_hint(
                        vla_available=vla_ready
                    )
            if self._workflow_control is not None:
                self._workflow_control.reset(
                    instruction=self._instruction,
                    initial_arms=initial_view.get("arms")
                    if isinstance(initial_view, Mapping)
                    else None,
                )
            observation_text = format_observation(initial_view)
            model_content = initial_model_content(
                instruction=self._instruction,
                observation_text=observation_text,
                image_blocks=image_blocks,
            )
            input_content = {"role": "environment", "content": model_content}
            ensure_safe_environment_input({"model_input": input_content})
        except Exception as exc:
            if self._readonly_workspace is not None:
                try:
                    self._readonly_workspace.close()
                except Exception as cleanup_error:
                    session.cleanup_errors.append(str(cleanup_error))
            session.fail(_TERMINATION_INTERNAL)
            self._recorder.emit(
                EnvironmentEventKind.FAILED,
                session,
                {"stage": "init", "error_type": type(exc).__name__},
            )
            raise
        self._recorder.record_initialization(
            session,
            task_id=self._task_id,
            benchmark=self._benchmark,
            observation_text=observation_text,
            observation=public_observation,
        )
        return EnvironmentInitResult(
            observation=model_content,
            metadata=self._input_metadata(session, initial_observation),
        )

    def _input_metadata(
        self, session: EnvironmentSession, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        metadata = {
            "session": session.snapshot(),
            "task_id": self._task_id,
            "benchmark": self._benchmark,
            "max_turns": self._max_turns,
            "max_episode_steps": self._max_episode_steps,
        }
        if self._deadline_monotonic is not None:
            metadata["deadline_monotonic"] = self._deadline_monotonic
            metadata["public_lifecycle_receipt"] = {
                key: payload[key]
                for key in (
                    "environment_terminated",
                    "next_action_required",
                    "episode_steps_used",
                    "max_episode_steps",
                    "remaining_steps",
                    "remaining_calls",
                )
            }
        if self._physical_form_routing_evidence is not None:
            metadata["physical_form_routing"] = deepcopy(self._physical_form_routing_evidence)
        return metadata

    def current_input(self) -> EnvironmentInitResult:
        """Project the live episode for another agent without resetting its state.

        The caller borrows this Environment; it does not acquire another reset
        or cleanup right. Observation history and the last public tool feedback
        remain attached to the same episode.
        """

        session = self._require_session()
        observation, status = self._observe_episode()
        if status.done:
            raise EnvironmentLifecycleError("cannot start another agent on a terminal episode")
        feedback = self._feedback
        payload = observation_payload(
            feedback.outcome if feedback is not None else None,
            request=feedback.request if feedback is not None else None,
            observation=observation,
            environment_terminated=False,
            environment_success=None,
            next_action_required=True,
            feedback_mode=self._feedback_mode,
            externalize_public_result=(
                self._feedback_artifacts.externalize
                if self._feedback_artifacts is not None
                else None
            ),
        )
        self._add_observation_context(payload, observation)
        if self._action_feedback is not None:
            self._feedback_observation = observation
            if self._last_action_feedback is not None:
                from alphaapollo.domains.robotics.environment.projection import (
                    attach_action_feedback,
                )

                pending = self._pending_action_feedback
                if pending is not None:
                    request = pending["request"]
                    payload.setdefault(
                        "tool", {"tool_id": request.tool_id, "call_id": request.call_id}
                    )
                attach_action_feedback(payload, self._last_action_feedback)
        if self._initial_prompt_context is not None:
            payload["prompt_layers"] = deepcopy(self._initial_prompt_context)
        if self._toolset is not None:
            observation_text = format_observation(self._toolset.initial_text(observation, payload))
            image_blocks = self._toolset.image_blocks(observation, None, self._load_artifact)
        else:
            observation_text = format_observation(payload)
            image_blocks = self._load_images(observation)
        return EnvironmentInitResult(
            observation=initial_model_content(
                instruction=self._instruction,
                observation_text=observation_text,
                image_blocks=image_blocks,
            ),
            metadata=self._input_metadata(session, payload),
        )

    def step(
        self,
        action: Any,
        *,
        allowed_tool_ids: frozenset[str] | None = None,
        workflow_scope: Mapping[str, Any] | None = None,
    ) -> EnvironmentTransition:
        return self._record_step(
            action, allowed_tool_ids=allowed_tool_ids, workflow_scope=workflow_scope
        )

    def reject_tool_call(self, action: Any) -> EnvironmentTransition:
        """Account for an external SDK refusal without entering any tool handler."""

        return self._record_step(action, external_rejection=True)

    def _record_step(
        self,
        action: Any,
        *,
        allowed_tool_ids: frozenset[str] | None = None,
        workflow_scope: Mapping[str, Any] | None = None,
        external_rejection: bool = False,
    ) -> EnvironmentTransition:
        """Record the actual Environment invocation without changing its outcome."""

        session = self._require_session()
        evidence: dict[str, Any] = {
            "session_step_before": session.step_index,
            "scope": deepcopy(dict(workflow_scope)) if workflow_scope is not None else None,
            "normalization": "unavailable",
            "completion": "pending",
            "structured_turns_before": self._turns_used,
            "structured_turn_limit": self._max_turns,
            "episode_steps_before": self._steps_used,
            "episode_step_limit": self._max_episode_steps,
        }
        with self._execution_lock:
            evidence["environment_turn"] = len(self._execution_turns) + 1
            self._execution_turns.append(deepcopy(evidence))
        try:
            transition = self._step(
                action,
                allowed_tool_ids=allowed_tool_ids,
                evidence=evidence,
                external_rejection=external_rejection,
            )
        except BaseException as exc:
            evidence["completion"] = "raised"
            evidence["error"] = {"type": type(exc).__name__, "message": str(exc)}
            self._publish_execution_turn(evidence)
            raise
        evidence["structured_turns_after"] = self._turns_used
        evidence["episode_steps_after"] = self._steps_used
        evidence["completion"] = (
            "failed" if transition.termination_reason == _TERMINATION_INTERNAL else "returned"
        )
        # The transition's existing request/error payload stays authoritative;
        # this ledger adds only occurrence/scope and observed entry boundaries.
        for field in ("tool_error", "tool_response"):
            if field in transition.metadata:
                evidence[field] = deepcopy(transition.metadata[field])
        if transition.termination_reason == _TERMINATION_INTERNAL:
            evidence["error"] = deepcopy(transition.metadata["internal_error"])
        if self._harness is not None:
            self._harness.turn(evidence, transition, self._harness_observation)
            self._harness_observation = None
            pointer = self._harness.take_image_pointer()
            feedback = self._feedback
            if pointer is not None and feedback is not None and feedback.image_blocks:
                # Frames are written only by a step that also set this turn's feedback.
                self._feedback = replace(feedback, image_blocks=(pointer, *feedback.image_blocks))
        self._publish_execution_turn(evidence)
        return replace(
            transition,
            metadata={
                **transition.metadata,
                "robotics_execution": {
                    "schema_version": 1,
                    "episode_execution_id": self._episode_execution_id,
                    "environment_execution_id": self._environment_execution_id,
                    "turn": deepcopy(evidence),
                    "boundaries": self._boundary_journal.snapshot(),
                },
            },
        )

    def _step(
        self,
        action: Any,
        *,
        allowed_tool_ids: frozenset[str] | None,
        evidence: dict[str, Any],
        external_rejection: bool = False,
    ) -> EnvironmentTransition:
        """Validate/dispatch, snapshot the Episode, then publish one turn.

        Prose only requests feedback. ``finish`` records a claim without tool
        execution. Neither is allowed to decide the simulator's success result.
        """

        session = self._require_session()
        session.advance()
        self._recorder.record_action(session, action)
        self._feedback = None
        self._toolset_outcome = None
        request: ToolRequest | None = None
        outcome: ToolResponse | ToolError | None = None
        call_id: str | None = None
        image_blocks: tuple[Mapping[str, Any], ...] | None = None
        program: (
            tuple[int, EnvironmentTransition | None, dict[str, Any] | None, dict[str, Any] | None]
            | None
        ) = None
        workflow_pause: dict[str, Any] | None = None
        workflow_push: dict[str, Any] | None = None
        scope = evidence.get("scope")
        origin = scope.get("origin") if isinstance(scope, Mapping) else None
        is_relayed = isinstance(origin, Mapping) and origin.get("via") == "bash"
        self._pending_action_feedback = None
        self._last_action_feedback = None
        try:
            projected = project_model_action(action)
        except Exception as exc:  # noqa: BLE001 - malformed actions fail only this Episode
            evidence["normalization"] = "error"
            return self._fail_episode(exc, request=request, outcome=outcome)

        if isinstance(projected, ToolRequest):
            # First successful normalization, before budget/catalog/grant gates.
            self._request_sequence += 1
            if self._action_feedback is not None:
                from alphaapollo.domains.robotics.environment.action_feedback import ACTION_TOOL_IDS

                if projected.tool_id in ACTION_TOOL_IDS:
                    self._pending_action_feedback = {
                        "request": projected,
                        "before": self._feedback_observation,
                        "before_steps": self._steps_used,
                        "dispatched": False,
                        "recorded": False,
                    }
            evidence.update(
                normalization="request",
                request_id=f"{self._environment_execution_id}/request/{self._request_sequence}",
                request_sequence=self._request_sequence,
                request=deepcopy(capture_tool_request(projected)),
                disposition="normalized",
            )
        elif isinstance(projected, ToolError):
            evidence.update(normalization="malformed", tool_error=capture_tool_error(projected))
        else:
            evidence["normalization"] = "prose"

        self._publish_execution_turn(evidence)

        # Check existing budgets before consuming another structured decision.
        budget_stop = None
        if self._max_turns is not None and self._turns_used >= self._max_turns:
            budget_stop = _TERMINATION_TURNS
        elif self._remaining_steps() == 0:
            budget_stop = _TERMINATION_STEPS
        if budget_stop is not None:
            evidence.update(disposition="budget_rejected", rejection_reason=budget_stop)
            self._publish_execution_turn(evidence)
            # Retain the received call so Runtime can bind this refusal without
            # implying dispatch or inventing a tool response.
            if isinstance(projected, ToolRequest):
                request = projected
            return self._end_episode(
                budget_stop,
                success=False,
                payload=_stop_payload(),
                request=request,
                outcome=outcome,
            )

        if projected is not None:
            self._turns_used += 1
            if isinstance(projected, ToolError):
                outcome = projected
            else:
                request = projected
                call_id = request.call_id
                outcome = self._tool_request_error(request, allowed_tool_ids)
                if external_rejection:
                    evidence["external_rejection"] = True
                    if outcome is None:
                        # SDK and Environment validators may differ. Never replay
                        # an SDK-refused call as motion, even if our schema accepts it.
                        outcome = ToolError(
                            stage="policy",
                            code="external_tool_rejection",
                            message="the external agent SDK rejected this tool call",
                            tool_id=request.tool_id,
                            call_id=request.call_id,
                        )
                if (
                    outcome is None
                    and self._workflow_control is not None
                    and request.tool_id not in {self._finish_tool_id, "vla_act"}
                ):
                    pre_pause = self._workflow_control.before_tool(
                        request.tool_id, request.arguments, is_relayed=is_relayed
                    )
                    if pre_pause is not None:
                        workflow_pause = pre_pause
                        outcome = ToolError(
                            stage="policy",
                            code="workflow_pause",
                            message=str(pre_pause.get("hint") or "workflow paused before dispatch"),
                            tool_id=request.tool_id,
                            call_id=request.call_id,
                        )

            if isinstance(outcome, ToolError):
                evidence["disposition"] = "rejected"
                evidence["tool_error"] = capture_tool_error(outcome)
                self._publish_execution_turn(evidence)
                call_id = outcome.call_id
                self._recorder.record_tool_rejection(session, outcome)
                if request is not None and request.tool_id in self._observation_tool_ids:
                    image_blocks = ()
                elif request is not None and self._harness is not None:
                    # A rejected workspace call moves nothing either, so it
                    # carries no frames; robot tools keep ``None``.
                    image_blocks = self._harness.image_blocks(request)
            elif request.tool_id == self._finish_tool_id:
                claim = request.arguments.get("status")
                self._agent_claim = claim if isinstance(claim, str) and claim.strip() else None
                evidence["disposition"] = "finish_claim"
                self._publish_execution_turn(evidence)
                self._recorder.record_finish_claim(session, request)
            elif (request.tool_id == "read_feedback" and self._feedback_artifacts is not None) or (
                request.tool_id == "read_robotics_skill" and self._prompt_layers is not None
            ):
                if request.tool_id == "read_feedback":
                    from alphaapollo.domains.robotics.tools._shared import runtime_failure

                    evidence["disposition"] = "local_handler"
                    self._publish_execution_turn(evidence)
                    try:
                        outcome = self._feedback_artifacts.read(request)
                    except Exception as exc:
                        outcome = runtime_failure(request, exc)
                else:
                    from alphaapollo.domains.robotics.prompt_layers import VERSION, skills

                    document = skills(spec.tool_id for spec in self.tool_specs())[
                        request.arguments["name"]
                    ]
                    outcome = ToolResponse(
                        call_id=request.call_id,
                        tool_id=request.tool_id,
                        stdout=json.dumps(
                            {
                                "name": request.arguments["name"],
                                "document": document["document"],
                                "version": VERSION,
                                "simulator_steps_executed": 0,
                            }
                        ),
                    )
                    evidence["disposition"] = "local_handler"
                    evidence["local_handler"] = {
                        "entered": True,
                        "outcome": "success",
                        "handler_id": "server_owned_skill",
                    }
                    self._publish_execution_turn(evidence)
                self._recorder.record_tool_result(
                    session,
                    ToolBridgeResult(
                        request=request,
                        response=outcome,
                        record=ToolCallRecord(
                            tool_id=request.tool_id,
                            args=request.arguments,
                            stdout=outcome.stdout,
                            exit_code=outcome.exit_code,
                        ),
                    ),
                )
            elif request.tool_id in self._observation_tool_ids:
                evidence["disposition"] = "local_handler"
                evidence["local_handler"] = {
                    "handler_id": f"{evidence['request_id']}/handler/1",
                    "entered": True,
                    "outcome": "unknown",
                }
                self._publish_execution_turn(evidence)
                outcome, image_blocks = self._observation_tools.execute(request)
                evidence["local_handler"]["outcome"] = (
                    "success" if outcome.exit_code == 0 else "failure"
                )
                self._publish_execution_turn(evidence)
                self._recorder.record_tool_result(
                    session,
                    ToolBridgeResult(
                        request=request,
                        response=outcome,
                        record=ToolCallRecord(
                            tool_id=request.tool_id,
                            args=request.arguments,
                            stdout=outcome.stdout,
                            exit_code=outcome.exit_code,
                        ),
                    ),
                )
            else:
                try:
                    evidence["disposition"] = "dispatch_entered"
                    if self._pending_action_feedback is not None:
                        self._pending_action_feedback["dispatched"] = True
                    self._publish_execution_turn(evidence)
                    with execution_scope(self._boundary_journal, evidence["request_id"]):
                        outcome = self._execute_tool(request, session)
                    if self._harness is not None:
                        image_blocks = self._harness.image_blocks(request)
                    evidence["disposition"] = "dispatch_returned"
                    program = self._program_calls.pop(request.call_id, None)
                    if program is not None:
                        evidence["program_actions"] = program[0]
                        # The program's own steps used these; this call is not an action.
                        self._pending_action_feedback = None
                        self._last_action_feedback = None
                    self._publish_execution_turn(evidence)
                except Exception as exc:  # noqa: BLE001 - dispatch faults end only this Episode
                    return self._fail_episode(exc, request=request, outcome=outcome)
                if program is not None and program[1] is not None:
                    return self._end_after_program(program[1], request=request, outcome=outcome)
                if session.state is not EnvironmentState.ACTIVE:
                    reason = session.termination_reason or _TERMINATION_ENVIRONMENT
                    extra = (
                        {
                            "internal_error": {
                                "stage": "internal",
                                "code": "environment_internal_error",
                                "message": "robotics environment failed during tool execution",
                            }
                        }
                        if reason == _TERMINATION_INTERNAL
                        else {}
                    )
                    return self._end_after_program(
                        EnvironmentTransition(
                            observation="",
                            reward=0.0,
                            done=True,
                            success=False,
                            termination_reason=reason,
                            metadata=extra,
                        ),
                        request=request,
                        outcome=outcome,
                    )

        # A single status snapshot owns the post-operation step count, including
        # progress made before an observation failure. Text consumes no tool turn.
        try:
            observation, status = self._observe_episode()
            budget_overrun = projected is not None and (
                self._max_episode_steps is not None and self._steps_used > self._max_episode_steps
            )
            steps_exhausted = (
                projected is not None and not status.done and self._remaining_steps() == 0
            )
            proposal_only = is_review_proposal(outcome)
            if status.done or budget_overrun or steps_exhausted or proposal_only:
                image_blocks = ()
            elif program is not None:
                # The program moved the robot: attach the scene as it left it.
                image_blocks = (
                    self._toolset.image_blocks(observation, None, self._load_artifact)
                    if self._toolset is not None
                    else self._load_images(observation)
                )
            elif image_blocks is None and self._toolset is not None:
                image_blocks = self._toolset.image_blocks(observation, outcome, self._load_artifact)
            elif image_blocks is None:
                image_blocks = self._region_overview(observation, outcome)
                if image_blocks is None:
                    image_blocks = self._load_images(
                        observation, overlay=perception_overlay(outcome), request=request
                    )
        except Exception as exc:  # noqa: BLE001 - observation faults end only this Episode
            return self._fail_episode(exc, request=request, outcome=outcome)

        payload = observation_payload(
            outcome,
            request=request,
            observation=observation,
            environment_terminated=status.done,
            environment_success=status.success,
            next_action_required=not status.done,
            feedback_mode=self._feedback_mode,
            externalize_public_result=(
                self._feedback_artifacts.externalize
                if self._feedback_artifacts is not None
                else None
            ),
        )
        if projected is None:
            payload["planner_text"] = capture_model_action(action)
        elif self._agent_claim is not None:
            payload["agent_claim"] = self._agent_claim
        self._add_observation_context(payload, observation, request)
        self._record_action_feedback(payload, observation)
        if program is not None and (program[2] is not None or program[3] is not None):
            workflow_pause = program[2]
            if workflow_pause is None:
                workflow_push = program[3]
        elif (
            self._workflow_control is not None
            and request is not None
            and program is None
            and workflow_pause is None
            and not isinstance(outcome, ToolError)
            and request.tool_id != self._finish_tool_id
        ):
            receipt = getattr(outcome, "public_receipt", None)
            if not isinstance(receipt, Mapping):
                tool_section = payload.get("tool")
                if isinstance(tool_section, Mapping) and isinstance(
                    tool_section.get("result"), Mapping
                ):
                    receipt = tool_section["result"]
            post_pause, post_push = self._workflow_control.after_tool(
                request.tool_id,
                request.arguments,
                receipt if isinstance(receipt, Mapping) else None,
                steps_used=self._steps_used,
                remaining_steps=self._remaining_steps(),
                is_relayed=is_relayed,
            )
            # Hard guard (PR #887): vla_act only resyncs arm telemetry; never attach pause/push.
            if request.tool_id != "vla_act":
                if post_pause is not None:
                    workflow_pause = post_pause
                if post_push is not None:
                    workflow_push = post_push
        if workflow_pause is not None:
            payload["workflow_pause"] = deepcopy(workflow_pause)
            evidence["workflow_pause"] = deepcopy(workflow_pause)
        if workflow_push is not None:
            payload["workflow_push"] = deepcopy(workflow_push)
            evidence["workflow_push"] = deepcopy(workflow_push)
        self._toolset_outcome = outcome

        # An overrun invalidates even backend success; success exactly at the
        # limit is valid. Exhaustion stops only an otherwise live Episode.
        if budget_overrun:
            transition = self._end_episode(
                _TERMINATION_STEPS,
                success=False,
                payload=payload,
                request=request,
                outcome=outcome,
            )
        elif status.done:
            reason = status.termination_reason or (
                _TERMINATION_ENVIRONMENT if status.terminated else "truncated"
            )
            transition = self._end_episode(
                reason,
                success=status.success,
                payload=payload,
                request=request,
                outcome=outcome,
            )
        elif steps_exhausted:
            transition = self._end_episode(
                _TERMINATION_STEPS,
                success=False,
                payload=payload,
                request=request,
                outcome=outcome,
            )
        else:
            transition = self._build_running_transition(payload, request=request, outcome=outcome)
        self._harness_observation = observation
        self._feedback = _TurnFeedback(
            request=request,
            outcome=outcome,
            call_id=call_id,
            observation_text=transition.observation,
            image_blocks=image_blocks,
        )
        return transition

    def record_program_actions(
        self,
        call_id: str,
        actions: int,
        terminal: EnvironmentTransition | None,
        workflow_pause: dict[str, Any] | None = None,
        workflow_push: dict[str, Any] | None = None,
    ) -> None:
        """The robot relay reports the actions a program relayed during one tool call.

        Read once by that call's own step when its dispatch returns: the call then
        carries the current camera images, or ends with the Episode when one of the
        program's actions ended it.
        """

        if actions > 0:
            self._program_calls[call_id] = (actions, terminal, workflow_pause, workflow_push)

    def last_image_blocks(self) -> tuple[Mapping[str, Any], ...]:
        """Model-visible image blocks of the step that just returned."""

        feedback = self._feedback
        if feedback is None or feedback.image_blocks is None:
            return ()
        return tuple(feedback.image_blocks)

    def _end_after_program(
        self,
        terminal: EnvironmentTransition,
        *,
        request: ToolRequest,
        outcome: ToolResponse | ToolError | None,
    ) -> EnvironmentTransition:
        """End the call whose program already ended the Episode; that step recorded it.

        The result is the call's own (the program's output) with the same
        termination fields as a direct call that ends the Episode, without images.
        """

        payload = observation_payload(
            outcome,
            request=request,
            environment_terminated=True,
            environment_success=None,
            next_action_required=False,
            feedback_mode=self._feedback_mode,
            externalize_public_result=(
                self._feedback_artifacts.externalize
                if self._feedback_artifacts is not None
                else None
            ),
        )
        self._add_budget_context(payload)
        self._toolset_outcome = outcome
        self._feedback = None
        metadata = self._build_metadata(payload, request=request, outcome=outcome)
        metadata["termination_reason"] = terminal.termination_reason
        if "internal_error" in terminal.metadata:
            metadata["internal_error"] = deepcopy(terminal.metadata["internal_error"])
        response_format_valid, env_action_valid = _tool_result_validity(outcome)
        return EnvironmentTransition(
            observation=self._format_turn(payload),
            reward=terminal.reward,
            done=True,
            success=terminal.success,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            termination_reason=terminal.termination_reason,
            metadata=metadata,
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        session = self._session
        if session is not None and session.state is EnvironmentState.ACTIVE:
            session.terminate(reason)
            self._recorder.emit(EnvironmentEventKind.TERMINATED, session, {"reason": reason})

    @property
    def records_compaction_summary(self) -> bool:
        """Whether this Environment keeps a workspace that stores summaries."""

        return self._harness is not None

    @property
    def compaction_guide(self) -> str | None:
        """The focus for the agent's context summaries, when the memory aid is on."""

        return self._compaction_guide

    def record_compaction_summary(self, summary: str) -> bool:
        """Write the agent's context-compaction summary to the workspace."""

        if self._harness is None or self._closed:
            return False
        return self._harness.summary(summary)

    def close(self) -> None:
        if self._closed:
            if self._readonly_workspace is not None:
                # A failed engine cleanup stays visible and can be retried even
                # after the native episode/session have already closed.
                self._readonly_workspace.close()
            return
        self._closed = True
        if self._observation_tools is not None:
            self._observation_tools.close()
        if self._feedback_artifacts is not None:
            self._feedback_artifacts.close()
        session = self._session
        cleanup_errors = session.cleanup_errors if session is not None else []
        if self._harness is not None and self._workspace_archive_dir is not None:
            # Archive before the workspace container and its files are removed.
            from pathlib import Path

            target = Path(self._workspace_archive_dir) / self._environment_execution_id
            self._harness.export(target)
        if self._harness is not None:
            self._harness.report_incomplete()
        try:
            close = getattr(self._tool_bridge, "close", None)
            if callable(close):
                close()
        except Exception as exc:  # noqa: BLE001 - later cleanup must still run
            message = f"{type(exc).__name__}: tool bridge cleanup failed"
            cleanup_errors.append(message)
            logger.exception("tool bridge cleanup failed before environment close")
        try:
            self._episode.close()
        except Exception as exc:  # noqa: BLE001 - the session must still close
            message = f"{type(exc).__name__}: episode cleanup failed"
            cleanup_errors.append(message)
            logger.exception("episode cleanup failed before environment close")
        if session is not None and session.state is not EnvironmentState.CLOSED:
            session.close()
        self._recorder.emit(
            EnvironmentEventKind.CLOSED,
            session,
            {
                "cleanup_errors": list(cleanup_errors),
                "event_errors": list(session.event_errors) if session is not None else [],
                **(
                    {self._workspace_evidence_key: self._readonly_workspace.execution_evidence}
                    if self._readonly_workspace is not None
                    else {}
                ),
            },
        )

    # ------------------------------------------------------------------
    # Runtime projection
    # ------------------------------------------------------------------
    def project_termination_reason(self, _reason: str) -> str:
        """Keep task verdicts private in external bridges after the episode ends."""

        return _TERMINATION_ENVIRONMENT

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

    # ------------------------------------------------------------------
    # Tool execution and episode observation
    # ------------------------------------------------------------------
    def _tool_request_error(
        self, request: ToolRequest, allowed_tool_ids: frozenset[str] | None
    ) -> ToolError | None:
        """Apply role grants and the declared schema before any handler runs."""

        # Local finish/history handlers share the executable bridge's grants.
        if allowed_tool_ids is not None and request.tool_id not in allowed_tool_ids:
            return ToolError(
                stage="policy",
                code="tool_not_allowed",
                message=f"tool {request.tool_id!r} is not granted to this agent",
                tool_id=request.tool_id,
                call_id=request.call_id,
            )
        if (
            allowed_tool_ids is not None
            and (
                request.tool_id == "grasp_plan"
                or (request.tool_id == "move_to" and "target_ref" in request.arguments)
            )
            and "back_project" not in allowed_tool_ids
        ):
            return ToolError(
                stage="policy",
                code="tool_not_allowed",
                message=f"{request.tool_id} with target_ref requires the back_project grant",
                tool_id=request.tool_id,
                call_id=request.call_id,
            )
        catalog = self._finish_catalog if request.tool_id == self._finish_tool_id else self._catalog
        resolved = catalog.resolve(request)
        if isinstance(resolved, ToolError):
            return resolved
        if self._action_feedback is not None and "expect" in request.arguments:
            from alphaapollo.domains.robotics.environment.action_feedback import (
                validate_expectation,
            )

            try:
                validate_expectation(request.arguments["expect"])
            except ValueError:
                return ToolError(
                    stage="policy",
                    code="invalid_arguments",
                    message="expect requires declared measurable fields and explicit tolerances",
                    tool_id=request.tool_id,
                    call_id=request.call_id,
                )
        return None

    def _execute_tool(
        self,
        request: ToolRequest,
        session: EnvironmentSession,
    ) -> ToolResponse | ToolError:
        """Dispatch a validated call and record its result without deciding the Episode."""

        dispatched_request = request
        if self._action_feedback is not None:
            from alphaapollo.domains.robotics.environment.action_feedback import without_expect

            dispatched_request = without_expect(request)
        timeout_s = self._tool_timeout_s
        # A workspace tool that sets its own limit (a container ``bash`` command,
        # which may drive the robot for longer than one action) gets that limit
        # instead of the per-action tool timeout.
        own_limit = getattr(self._readonly_workspace, "call_timeout_s", None)
        own_timeout_s = own_limit(request.tool_id) if callable(own_limit) else None
        if own_timeout_s is not None:
            timeout_s = own_timeout_s
        if self._deadline_monotonic is not None:
            remaining = max(1.0, self._deadline_monotonic - time.monotonic() - _DEADLINE_MARGIN_S)
            timeout_s = remaining if timeout_s is None else min(timeout_s, remaining)
        result = self._tool_bridge.dispatch(
            _bridge_action(dispatched_request),
            session.execution_context(timeout_s=timeout_s, max_steps=self._remaining_steps()),
        )
        if not isinstance(result, ToolBridgeResult):
            raise TypeError(
                f"tool bridge returned {type(result).__name__}, expected ToolBridgeResult"
            )
        self._recorder.record_tool_result(session, result)
        if result.refused:
            return ToolError(
                stage="policy",
                code=result.refusal_code or "tool_refused",
                message=result.refusal_message or "tool refused",
                call_id=result.request.call_id if result.request else None,
                tool_id=result.request.tool_id if result.request else None,
            )
        outcome = result.error if result.error is not None else result.response
        if outcome is None:
            # None means an accepted advisory finish only, never a dispatched
            # call for which the bridge supplied no evidence of an outcome.
            raise RuntimeError(
                f"tool bridge returned no outcome for {request.tool_id!r} call {request.call_id!r}"
            )
        return outcome

    def format_turn(self, payload: Mapping[str, Any]) -> str:
        """Model-visible text of a turn payload, for a wrapper that ends the episode itself."""

        return self._format_turn(payload)

    def _format_turn(self, payload: Mapping[str, Any]) -> str:
        """Model-visible text for a turn; an opt-in toolset reduces the payload."""

        if self._toolset is None:
            return format_observation(payload)
        projected = self._toolset.project(payload, self._toolset_outcome)
        for key in ("workflow_pause", "workflow_push"):
            if key in payload:
                projected[key] = payload[key]
        return format_observation(projected)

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

    def _load_images(
        self,
        observation: PublicRobotObservation,
        overlay: Mapping[str, Any] | None = None,
        request: ToolRequest | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        if self._load_artifact is None:
            if observation.rgb_views:
                raise RuntimeError(
                    "robot observation contains image artifacts, but no artifact "
                    "loader is configured"
                )
            return ()
        if self._feedback_budget is not None:
            observation = self._feedback_budget.views(observation, request)
            # An overlay is included only when its source view was selected.
            if overlay is not None and not any(
                v.name == overlay.get("camera") for v in observation.rgb_views
            ):
                overlay = None
        return load_observation_image_blocks(
            observation, self._load_artifact, overlay=overlay, image_frame=self._image_frame
        )

    def _region_overview(
        self, observation: PublicRobotObservation, outcome: ToolResponse | ToolError | None
    ) -> tuple[Mapping[str, Any], ...] | None:
        """Annotated measurement view for locate_objects; never fails the Episode."""

        if self._load_artifact is None or self._image_frame != "upright":
            return None
        try:
            return region_overview_blocks(
                observation, self._load_artifact, outcome, identify=self._identify_regions
            )
        except Exception:  # noqa: BLE001 - fall back to the ordinary feedback views
            return None

    def _observe_episode(self) -> tuple[PublicRobotObservation, RobotEpisodeStatus]:
        """Snapshot status once and retain consumed steps even if observation fails."""

        status = self._episode.status()
        self._steps_used = status.episode_steps_used
        return self._episode.observe(), status

    def _record_action_feedback(self, payload, observation, *, uncertain=False):
        pending = self._pending_action_feedback
        if self._action_feedback is None:
            return
        if pending is not None and not pending["recorded"]:
            from alphaapollo.domains.robotics.environment.projection import attach_action_feedback

            request = pending["request"]
            public_tool = payload.get("tool", {})
            feedback = self._action_feedback.record(
                request,
                public_tool=public_tool,
                before_observation=pending["before"],
                after_observation=observation,
                before_steps=pending["before_steps"],
                after_steps=None if uncertain else self._steps_used,
                dispatched=pending["dispatched"],
                remaining_steps=self._remaining_steps(),
                uncertain=uncertain,
            )
            pending["recorded"] = True
            self._last_action_feedback = feedback
            payload.setdefault("tool", {"tool_id": request.tool_id, "call_id": request.call_id})
            attach_action_feedback(payload, feedback)
        self._feedback_observation = observation

    def _add_observation_context(
        self,
        payload: dict[str, Any],
        observation: PublicRobotObservation,
        request: ToolRequest | None = None,
    ) -> None:
        self._add_budget_context(payload)
        if self._receipt_hints is not None:
            payload["receipt_hints"] = self._receipt_hints.update(payload, request)
        if self._direct_pose_feedback:
            payload["observation"]["proprio"] = direct_pose_proprioception(observation)
        if self._observation_tools is not None:
            payload["observation_id"] = self._observation_tools.record(
                observation,
                self._steps_used,
                request,
            )
            if self._feedback_budget is not None:
                selected = self._feedback_budget.views(observation, request)
                payload["observation"]["visible_views"] = [v.name for v in selected.rgb_views]
                payload["observation"]["image_references"] = self._feedback_budget.references(
                    observation, payload["observation_id"]
                )

    def _add_budget_context(self, payload: dict[str, Any]) -> None:
        """Publish the same counters that enforce this Environment's budgets."""

        payload["episode_steps_used"] = self._steps_used
        payload["max_episode_steps"] = self._max_episode_steps
        payload["remaining_steps"] = self._remaining_steps()
        if self._deadline_monotonic is not None and self._publish_remaining_time:
            payload["remaining_time_s"] = max(
                0, math.ceil(self._deadline_monotonic - time.monotonic())
            )
        # Structured decisions include rejected calls and finish claims, but
        # exclude planner prose; this is not a Workflow or Runtime turn budget.
        payload["turns_used"] = self._turns_used
        payload["max_turns"] = self._max_turns
        payload["remaining_calls"] = (
            None if self._max_turns is None else max(0, self._max_turns - self._turns_used)
        )

    # Transition construction: continue, finish normally, or fail the session.

    def _build_running_transition(
        self,
        payload: dict[str, Any],
        *,
        request: ToolRequest | None,
        outcome: ToolResponse | ToolError | None,
    ) -> EnvironmentTransition:
        """Build a nonterminal result without advancing or changing session state."""

        response_format_valid, env_action_valid = _tool_result_validity(outcome)
        return EnvironmentTransition(
            observation=self._format_turn(payload),
            reward=0.0,
            done=False,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            metadata=self._build_metadata(payload, request=request, outcome=outcome),
        )

    def _end_episode(
        self,
        reason: str,
        *,
        success: bool | None,
        payload: dict[str, Any],
        request: ToolRequest | None,
        outcome: ToolResponse | ToolError | None,
    ) -> EnvironmentTransition:
        payload = dict(payload)
        self._add_budget_context(payload)
        # The model sees that control has ended, while the task verdict stays
        # in the private transition/recorder. Budget and native stops use the
        # same public shape; neither publishes an evaluation label.
        payload.update(
            {
                "environment_terminated": True,
                "environment_success": None,
                "next_action_required": False,
            }
        )
        session = self._session
        if session is not None and session.state is EnvironmentState.ACTIVE:
            session.terminate(reason)
        observation = self._format_turn(payload)
        self._recorder.record_episode_end(
            session, reason=reason, success=success, observation_text=observation
        )
        metadata = self._build_metadata(payload, request=request, outcome=outcome)
        metadata["termination_reason"] = reason
        response_format_valid, env_action_valid = _tool_result_validity(outcome)
        return EnvironmentTransition(
            observation=observation,
            reward=1.0 if success is True else 0.0,
            done=True,
            success=success,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            termination_reason=reason,
            metadata=metadata,
        )

    def _fail_episode(
        self,
        exc: Exception,
        *,
        request: ToolRequest | None,
        outcome: ToolResponse | ToolError | None,
    ) -> EnvironmentTransition:
        if self._closed:
            raise EnvironmentLifecycleError("environment is closed")
        if self._session is None:
            raise EnvironmentLifecycleError("operation requires an initialized environment")
        session = self._session
        if session.state is EnvironmentState.ACTIVE:
            session.fail(_TERMINATION_INTERNAL)
        payload = _stop_payload()
        self._add_budget_context(payload)
        private_error = {
            "stage": "internal",
            "code": "environment_internal_error",
            "message": str(exc),
            "traceback": "".join(traceback.TracebackException.from_exception(exc).format()),
        }
        payload["error"] = {
            "stage": "internal",
            "code": "environment_internal_error",
            "message": "robotics environment failed; this episode has stopped",
        }
        self._recorder.emit(
            EnvironmentEventKind.FAILED,
            session,
            {
                "error_type": type(exc).__name__,
                "error_code": "environment_internal_error",
                "error": private_error,
            },
        )
        self._record_action_feedback(payload, None, uncertain=True)
        metadata = self._build_metadata(payload, request=request, outcome=outcome)
        metadata["internal_error"] = private_error
        metadata["termination_reason"] = _TERMINATION_INTERNAL
        response_format_valid, env_action_valid = _tool_result_validity(outcome)
        return EnvironmentTransition(
            observation=self._format_turn(payload),
            reward=0.0,
            done=True,
            success=False,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            termination_reason=_TERMINATION_INTERNAL,
            metadata=metadata,
        )

    def _build_metadata(
        self,
        payload: dict[str, Any],
        *,
        request: ToolRequest | None,
        outcome: ToolResponse | ToolError | None,
    ) -> dict[str, Any]:
        session = self._session
        metadata: dict[str, Any] = {
            "observation": payload,
            "session": session.snapshot() if session is not None else {},
            "turns_used": self._turns_used,
            "episode_steps_used": self._steps_used,
        }
        if request is not None:
            metadata["tool_request"] = capture_tool_request(request)
        if isinstance(outcome, ToolResponse):
            metadata["tool_response"] = capture_tool_response(outcome)
        elif isinstance(outcome, ToolError):
            metadata["tool_error"] = capture_tool_error(outcome)
        return metadata


def _stop_payload() -> dict[str, Any]:
    return {
        "environment_terminated": True,
        "environment_success": None,
        "next_action_required": False,
    }
