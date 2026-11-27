# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Episode task, tools, memory, and evidence independent of execution strategy."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from alphacore.generation.vla.base import PublicVLAAdapter

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction, _EpisodeDeadline
from alphaapollo.domains.robotics.planning.methods._agentic.idle_fallback import (
    IdleFallbackEnvironment,
    IdleFallbackPolicy,
)
from alphaapollo.domains.robotics.tools.locate_tool import LocatePolicy, locate_spec
from alphaapollo.domains.robotics.tools.perception import (
    PerceptionCapabilities,
    perception_tool_spec,
)
from alphaapollo.domains.robotics.tools.vla import VLAStallPolicy
from alphaapollo.tool_execution.environments import EnvironmentState

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.controller import EpisodeResult
    from alphaapollo.domains.robotics.planning.verification import StopReviewState
    from alphaapollo.domains.robotics.tools.perception import PerceptionProvider
from alphaapollo.domains.robotics.planning.methods._agentic.finish_environment import (
    _EvaluationFinishEnvironment,
)
from alphaapollo.domains.robotics.planning.methods._agentic.grants import (
    _DEFAULT_TOOL_IDS,
    _PERCEPTION_TOOL_IDS,
    validate_evaluation_tool_ids,
)
from alphaapollo.domains.robotics.planning.methods._agentic.outcome import (
    AgenticRunFailure,
    AgenticRunOutcome,
    _positive_int,
    agent_usage,
)
from alphaapollo.domains.robotics.planning.methods._agentic.vla_provider import (
    AgenticVLAProvider,
)
from alphaapollo.reasoning.agents import AgentResult, AgentTask


class _DetachedPerceptionProvider:
    """Forward perception calls without owning the run-scoped transport.

    ``PerceptionTools.close()`` closes its provider, and Episode teardown
    closes every tool, so handing the shared provider to each Episode would
    close it after the first one and leave every later ``segment`` call
    reporting a recoverable tool failure against a dead transport. The run
    owns the real provider; an Episode only borrows it.
    """

    __slots__ = ("_provider",)

    def __init__(self, provider: PerceptionProvider) -> None:
        self._provider = provider

    def inspect(self, request: Any) -> Any:
        return self._provider.inspect(request)

    def close(self) -> None:
        """Detach only: ``RobotEvaluationResources`` closes the real provider."""

        return None


def _episode_task_key(task: Any, backend_metadata: Mapping[str, Any]) -> str:
    """Return the benchmark task identity shared by every rollout of a task.

    Mirrors the evaluator's ``task_uid`` (suite, task index, task name). Falls
    back to the prepared row id when a backend does not carry the fields, which
    scopes evidence to that row rather than silently widening it.
    """

    suite = backend_metadata.get("suite")
    task_index = backend_metadata.get("task_index")
    task_name = backend_metadata.get("task_name")
    if isinstance(suite, str) and suite and isinstance(task_index, int):
        name = task_name if isinstance(task_name, str) and task_name else "task"
        return f"{suite}:{task_index}:{name}"
    return str(task.task_id)


@runtime_checkable
class EpisodeMemory(Protocol):
    """Carry evidence between episodes of one task.

    Implemented in the Workflows layer, which owns the memory session; this
    layer only states what it needs and stays free of Workflow imports.
    ``recall`` returns the agent-facing context block for the episode about to
    run, empty when there is nothing to inject. ``task_key`` is the benchmark
    task the episodes are attempts at -- not the prepared row id, which
    changes with the initial state -- so a later rollout recalls an earlier
    one.

    Writing is two steps, because the runner is not the authority on whether an
    episode happened. ``stage`` offers a finished Agent trajectory and holds
    it; ``settle`` stores it only once the evaluator has accepted the Episode
    as valid and persisted it. An OpenPI outage, a backend protocol violation,
    or any other invalidation is infrastructure noise, not evidence about the
    task, and under ``cross_run`` a single stored one would steer every later
    run. Invalid episodes are also retried, so an unsettled stage is replaced
    rather than accumulated.

    No call may raise: a memory fault must not discard an evaluated episode.
    """

    def recall(self, *, task_key: str, instruction: str, episode_id: str) -> str: ...

    def stage(
        self,
        *,
        task_key: str,
        instruction: str,
        episode_id: str,
        result: object,
    ) -> None: ...

    def settle(self, *, episode_id: str, accepted: bool) -> None: ...


class AgentEpisodeSession:
    """Run-owned configuration and resources with one active episode scope."""

    def __init__(
        self,
        *,
        adapter: PublicVLAAdapter | None,
        load_artifact: Callable[[Any], bytes],
        system_prompt: str,
        prediction_horizon: int,
        replan_steps: int,
        max_vla_actions: int,
        tool_timeout_s: float | None,
        runtime_max_turns: int | None,
        quarantine: Callable[[BaseException], None] | None,
        memory: EpisodeMemory | None = None,
        tool_ids: Sequence[str] = _DEFAULT_TOOL_IDS,
        perception_provider: PerceptionProvider | None = None,
        perception_capabilities: PerceptionCapabilities | None = None,
        perception_provider_identity: Mapping[str, Any] | None = None,
        image_frame: str = "upright",
        vla_review: bool = False,
        require_original_vla_instruction: bool = False,
        action_feedback: bool = False,
        act_motion_policies: bool = False,
        vla_action_receipts: bool = False,
        public_time_budget: bool = False,
        arm_names: tuple[str, ...] = (),
        min_vla_actions: int | None = None,
        idle_fallback: IdleFallbackPolicy | None = None,
        vla_stall_policy: VLAStallPolicy | None = None,
        workspace: Mapping[str, Any] | None = None,
        locate_policy: LocatePolicy | None = None,
        prompt_layers=None,
        identify_regions: Callable[[str], Mapping[int, str] | None] | None = None,
        task_requirements: Mapping[str, Sequence[str]] | None = None,
        toolset: str | None = None,
        locate_service: str | None = None,
        locate_service_identity: Mapping[str, str] | None = None,
        vla_service: Mapping[str, Any] | None = None,
        model_image_format: str | None = None,
    ) -> None:
        # Declared per-task requirement lines (by native task name), appended to the
        # system prompt as their own section. An opt-in observation condition: the
        # lines are public-language clarifications, recorded in method identity.
        self._task_requirements = {
            str(name): tuple(str(line) for line in lines)
            for name, lines in (task_requirements or {}).items()
        }
        self._identify_regions = identify_regions
        # An opt-in toolset brings its own tools, descriptions and system prompt.
        self._toolset = toolset
        self._locate_service = locate_service
        # Encoding of the images a toolset sends to the model (None: the toolset's PNG).
        self._model_image_format = model_image_format
        # What the service reported at run start; every episode start must see the same.
        self._locate_service_identity = (
            dict(locate_service_identity) if locate_service_identity is not None else None
        )
        # A shared VLA service a vla_act toolset attaches to: its loopback port and the
        # identity it reported at run start (checked again at every episode start).
        self._vla_service = None
        if vla_service is not None:
            if set(vla_service) != {"port", "checkpoint_sha256", "identity"}:
                raise ValueError("vla_service needs port, checkpoint_sha256 and identity")
            self._vla_service = {
                "port": vla_service["port"],
                "checkpoint_sha256": vla_service["checkpoint_sha256"],
                "identity": dict(vla_service["identity"]),
            }
        if toolset is not None:
            from alphaapollo.domains.robotics.tools import default_toolset

            if toolset not in default_toolset.TOOLSET_IDS:
                raise ValueError(f"unknown robotics toolset {toolset!r}")
            if (toolset in default_toolset.SINGLE_VIEW_TOOLSET_IDS) != (locate_service is not None):
                raise ValueError(
                    "locate_service is required by, and only allowed with, single view"
                )
            # The v1 family checks its locate service (/health identity); v0 does not.
            checked = (
                locate_service is not None and toolset in default_toolset.V1_FAMILY_TOOLSET_IDS
            )
            if checked != (locate_service_identity is not None):
                raise ValueError(
                    "a v1 single-view locate_service needs the identity its /health "
                    "reported; v0 takes none"
                )
            self._tool_ids = default_toolset.validate_tool_ids(tool_ids, toolset)
            # The toolset owns its vla_act contract (bounds, receipts, instruction).
            vla_options = {
                "vla_review": vla_review,
                "require_original_vla_instruction": require_original_vla_instruction,
                "vla_action_receipts": vla_action_receipts,
                "min_vla_actions": min_vla_actions is not None,
                "idle_fallback": idle_fallback is not None,
                "vla_stall_policy": vla_stall_policy is not None,
            }
            clashing = sorted(name for name, value in vla_options.items() if value)
            if clashing:
                raise ValueError(f"the robotics toolset owns vla_act; remove {clashing}")
            if vla_service is not None and toolset not in default_toolset.VLA_TOOLSET_IDS:
                raise ValueError("vla_service is only allowed with a vla_act toolset")
            if toolset in default_toolset.V1_FAMILY_TOOLSET_IDS:
                if (
                    toolset == default_toolset.TOOLSET_GENERAL_V1_2_4_ID
                    and workspace is not None
                    and workspace.get("skills")
                ):
                    raise ValueError(f"toolset {toolset!r} has no skills")
                # A v1 prompt depends on the grant (general tools, skills), which the
                # caller knows; it must still be one the toolset builds.
                if not default_toolset.is_system_prompt(toolset, system_prompt):
                    raise ValueError(
                        f"toolset {toolset!r} needs a prompt from default_toolset.system_prompt"
                    )
            else:
                system_prompt = default_toolset.SYSTEM_PROMPT_BY_TOOLSET[toolset]
            public_time_budget = True
        else:
            self._tool_ids = validate_evaluation_tool_ids(tool_ids)
        # Opt-in per-episode workspace (image, python, timeout_s, archive_dir, memory_aids).
        self._workspace = dict(workspace) if workspace is not None else None
        self._prompt_layers = None
        if prompt_layers is not None:
            from alphaapollo.domains.robotics.prompt_layers import check_skill_grant, normalize
            from alphaapollo.domains.robotics.prompt_layers import system_prompt as layered_system

            self._prompt_layers = normalize(prompt_layers)
            check_skill_grant(self._prompt_layers, self._tool_ids)
            system_prompt = layered_system(system_prompt, self._prompt_layers, self._tool_ids)
        elif "read_robotics_skill" in self._tool_ids:
            raise ValueError("read_robotics_skill requires opt-in L4")
        if type(vla_review) is not bool:
            raise TypeError("vla_review must be a boolean")
        if vla_review and set(self._tool_ids) not in (
            {"control_arm", "vla_act"},
            {"control_arm", "control_body", "vla_act"},
        ):
            raise ValueError("VLA review requires control_arm and vla_act, optionally control_body")
        self._vla_review = vla_review
        if type(require_original_vla_instruction) is not bool:
            raise TypeError("require_original_vla_instruction must be a boolean")
        if require_original_vla_instruction and "vla_act" not in self._tool_ids:
            raise ValueError("require_original_vla_instruction requires vla_act")
        self._require_original_vla_instruction = require_original_vla_instruction
        if type(action_feedback) is not bool:
            raise TypeError("action_feedback must be a boolean")
        self._action_feedback = action_feedback
        if type(act_motion_policies) is not bool:
            raise TypeError("act_motion_policies must be a boolean")
        if act_motion_policies and "act" not in self._tool_ids:
            raise ValueError("act_motion_policies requires an explicit act grant")
        self._act_motion_policies = act_motion_policies
        if type(vla_action_receipts) is not bool:
            raise TypeError("vla_action_receipts must be a boolean")
        if vla_action_receipts and ("vla_act" not in self._tool_ids or vla_review):
            raise ValueError("vla_action_receipts requires vla_act without VLA review")
        self._vla_action_receipts = vla_action_receipts
        if min_vla_actions is not None:
            min_vla_actions = _positive_int(min_vla_actions, name="min_vla_actions")
            if "vla_act" not in self._tool_ids or vla_review:
                raise ValueError("min_vla_actions requires unreviewed vla_act")
            if min_vla_actions > max_vla_actions:
                raise ValueError("min_vla_actions must be <= max_vla_actions")
        self._min_vla_actions = min_vla_actions
        if idle_fallback is not None:
            if not isinstance(idle_fallback, IdleFallbackPolicy):
                raise TypeError("idle_fallback must be IdleFallbackPolicy")
            if "vla_act" not in self._tool_ids or vla_review:
                raise ValueError("idle_fallback requires unreviewed vla_act")
        self._idle_fallback = idle_fallback
        if vla_stall_policy is not None:
            if not isinstance(vla_stall_policy, VLAStallPolicy):
                raise TypeError("vla_stall_policy must be VLAStallPolicy")
            if "vla_act" not in self._tool_ids or vla_review:
                raise ValueError("vla_stall_policy requires unreviewed vla_act")
        self._vla_stall_policy = vla_stall_policy
        if type(public_time_budget) is not bool:
            raise TypeError("public_time_budget must be a boolean")
        self._public_time_budget = public_time_budget
        self._arm_names = arm_names
        self._image_frame = image_frame
        if toolset is None and ("locate" in self._tool_ids) != (locate_policy is not None):
            raise ValueError("locate requires an explicit grant and operator policy together")
        if locate_policy is not None and not isinstance(locate_policy, LocatePolicy):
            raise TypeError("locate_policy must be LocatePolicy")
        self._locate_policy = locate_policy
        locate_segment = locate_policy is not None and "segment" in locate_policy.methods
        granted_perception = tuple(id_ for id_ in _PERCEPTION_TOOL_IDS if id_ in self._tool_ids)
        if perception_provider is not None:
            from alphaapollo.domains.robotics.tools.perception import (
                PerceptionProvider,
            )

            if not isinstance(perception_provider, PerceptionProvider):
                raise TypeError("perception_provider must implement PerceptionProvider")
        # Both directions are configuration errors rather than silent no-ops: a
        # grant without a provider would fail at the first call, mid-episode,
        # and a provider without a grant means an operator asked for perception
        # and the Agent will never see it.
        if (granted_perception or locate_segment) and perception_provider is None:
            raise ValueError(f"granting {list(granted_perception)} requires a perception provider")
        if perception_provider is not None and not (granted_perception or locate_segment):
            raise ValueError(
                "a perception provider was supplied but no perception tool is granted; "
                f"grant one of {list(_PERCEPTION_TOOL_IDS)} or remove the provider"
            )
        self._perception_provider = perception_provider
        if perception_capabilities is None:
            perception_capabilities = PerceptionCapabilities(point_prompts=False)
        if not isinstance(perception_capabilities, PerceptionCapabilities):
            raise TypeError("perception_capabilities must be PerceptionCapabilities")
        self._perception_capabilities = perception_capabilities
        self._perception_provider_identity = perception_provider_identity
        if adapter is None and "vla_act" in self._tool_ids:
            raise ValueError("vla_act requires a VLA adapter")
        if adapter is not None and not isinstance(adapter, PublicVLAAdapter):
            raise TypeError("adapter must expose infer(observation=..., prompt=...)")
        if memory is not None and not isinstance(memory, EpisodeMemory):
            raise TypeError("memory must implement recall(), stage(), and settle()")
        if not callable(load_artifact):
            raise TypeError("load_artifact must be callable")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be non-empty")
        self._adapter = adapter
        self._load_artifact = load_artifact
        self._system_prompt = system_prompt.strip()
        self._prediction_horizon = _positive_int(
            prediction_horizon,
            name="prediction_horizon",
        )
        if vla_review and self._prediction_horizon > 50:
            raise ValueError("VLA review requires prediction_horizon in 1..50")
        self._replan_steps = _positive_int(replan_steps, name="replan_steps")
        if self._replan_steps > self._prediction_horizon:
            raise ValueError("replan_steps cannot exceed prediction_horizon")
        self._max_vla_actions = _positive_int(max_vla_actions, name="max_vla_actions")
        if vla_review and self._max_vla_actions != 15:
            raise ValueError("VLA review executes at most 15 VLA actions per decision")
        self._tool_timeout_s = tool_timeout_s
        self._runtime_max_turns = (
            None
            if runtime_max_turns is None
            else _positive_int(runtime_max_turns, name="runtime_max_turns")
        )
        if quarantine is not None and not callable(quarantine):
            raise TypeError("quarantine must be callable")
        self._quarantine = quarantine
        self._memory = memory
        self._tool_specs = self._resolve_tool_specs()
        if action_feedback:
            from alphaapollo.domains.robotics.environment.action_feedback import feedback_spec

            self._tool_specs = tuple(feedback_spec(spec) for spec in self._tool_specs)
        self._current_episode: AgentEpisode | None = None

    def settle_episode_memory(self, *, episode_id: str, accepted: bool) -> None:
        """Store or drop the trajectory staged for one Episode.

        The evaluator owns this call: only it knows whether the controller
        judged the Episode valid and whether persistence succeeded. Without
        memory configured there is nothing staged and nothing to do.
        """

        if self._memory is None:
            return
        self._memory.settle(episode_id=episode_id, accepted=accepted)

    def settle_episode_result(self, *, result: EpisodeResult, accepted: bool) -> None:
        """Prefer controller-aware memory while retaining existing EpisodeMemory implementations."""

        if self._memory is None:
            return
        settle_result = getattr(self._memory, "settle_result", None)
        if callable(settle_result):
            settle_result(result=result, accepted=accepted)
        else:
            self.settle_episode_memory(episode_id=result.spec.episode_id, accepted=accepted)

    def tool_spec_by_id(self, tool_id: str) -> Any:
        if self._toolset is not None:
            from alphaapollo.domains.robotics.tools.default_toolset import SPECS_BY_TOOLSET

            return SPECS_BY_TOOLSET[self._toolset][tool_id]
        return None

    def tool_specs(self) -> tuple[Any, ...]:
        """Return run-scoped templates; each episode may narrow its schemas."""

        return self._tool_specs

    def _resolve_tool_specs(self) -> tuple[Any, ...]:
        if self._toolset is not None:
            from alphaapollo.domains.robotics.tools.default_toolset import SPECS_BY_TOOLSET

            specs = SPECS_BY_TOOLSET[self._toolset]
            return tuple(specs[tool_id] for tool_id in self._tool_ids)
        if self._vla_review:
            from alphaapollo.domains.robotics.tools.review import (
                reviewed_control_specs,
            )

            return reviewed_control_specs(body_control="control_body" in self._tool_ids)

        from alphaapollo.domains.robotics.tools import (
            ROBOTICS_TOOL_SPECS,
            vla_act_spec,
        )
        from alphaapollo.domains.robotics.tools.catalog import ROBOTICS_EXPERIMENTAL_SPECS

        granted = tuple(
            spec
            for spec in (*ROBOTICS_TOOL_SPECS, *ROBOTICS_EXPERIMENTAL_SPECS)
            if spec.tool_id in self._tool_ids
        )
        if self._locate_policy is not None:
            granted = tuple(
                locate_spec(self._locate_policy) if spec.tool_id == "locate" else spec
                for spec in granted
            )
        if "read_robotics_skill" in self._tool_ids:
            from alphaapollo.domains.robotics.prompt_layers import skill_spec

            granted += (skill_spec(self._tool_ids),)
        narrowed = vla_act_spec(
            max_actions_limit=self._max_vla_actions, action_receipts=self._vla_action_receipts
        )
        published = tuple(
            narrowed if spec.tool_id == narrowed.tool_id else spec for spec in granted
        )
        from alphaapollo.domains.robotics.tools.grasp import GROUNDED_TOOL_IDS

        grounded = bool(GROUNDED_TOOL_IDS.intersection(self._tool_ids))
        if grounded:
            from alphaapollo.domains.robotics.tools.primitives import grounded_primitive_spec

            published = tuple(grounded_primitive_spec(spec) for spec in published)
        if self._arm_names:
            from alphaapollo.domains.robotics.tools.control_arm import control_arm_spec
            from alphaapollo.domains.robotics.tools.primitives import primitive_spec

            published = tuple(
                control_arm_spec(self._arm_names)
                if spec.tool_id == "control_arm"
                else primitive_spec(spec, self._arm_names, grounded=grounded)
                if spec.tool_id in {"set_gripper", "retreat", "move_to", "rotate_wrist"}
                else spec
                for spec in published
            )
        if "back_project" in self._tool_ids:
            from alphaapollo.domains.robotics.tools.primitives import measured_move_spec

            published = tuple(
                measured_move_spec(spec) if spec.tool_id == "move_to" else spec
                for spec in published
            )
        published = tuple(
            perception_tool_spec(spec, self._perception_capabilities) for spec in published
        )
        if self._prompt_layers is not None:
            from alphaapollo.domains.robotics.prompt_layers import enabled, tool_spec

            if enabled(self._prompt_layers, "L3"):
                published = tuple(tool_spec(spec) for spec in published)
        return published

    @contextmanager
    def episode(self, interaction: EpisodeInteraction) -> Iterator[AgentEpisode]:
        """Bind task preparation, execution evidence, and cleanup to one episode."""

        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        if self._current_episode is not None:
            raise RuntimeError("Agent episode runner is single-consumer")
        episode = self._new_episode(interaction)
        self._current_episode = episode
        try:
            episode.prepare()
            yield episode
        except _EpisodeDeadline as exc:
            # Preserve acknowledged calls before closing the environment. An interrupted
            # generation has no completed model response or reliable token usage.
            exc.evidence = episode.completed_evidence()
            raise
        except Exception as exc:
            failure = episode.failure(exc)
            if failure is exc:
                raise
            cause = (exc.__cause__ or exc) if isinstance(exc, AgenticRunFailure) else exc
            raise failure from cause
        finally:
            try:
                episode.close()
            finally:
                self._current_episode = None

    def _new_episode(self, interaction: EpisodeInteraction) -> AgentEpisode:
        return AgentEpisode(self, interaction)

    def _bound_episode(self) -> AgentEpisode:
        if self._current_episode is None:
            raise RuntimeError("Agent Environment requested outside a bound Episode")
        return self._current_episode

    def environment_factory(self, task: object) -> object:
        return self._bound_episode().environment_factory(task)

    def controller_terminated(self) -> bool:
        return self._bound_episode().controller_terminated()

    def stop_review_state(self) -> StopReviewState:
        """Copy the bound controller's public facts for an explicit stop review."""

        from alphaapollo.domains.robotics.planning.verification import StopReviewState

        interaction = self._bound_episode().interaction
        interaction.raise_if_fatal()
        return StopReviewState(
            policy_horizon=interaction.policy_horizon,
            policy_steps=interaction.policy_steps,
            environment_terminated=interaction.terminal,
            environment_success=interaction.success,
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
            or {"grasp_plan", "execute_grasp"}.intersection(self._session._tool_ids)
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
        """Refuse to start against a dead or different single-view locate service.

        Raised before the model sees the task, so the episode is infrastructure-invalid
        (retried or recorded as missing), never a model failure or a silent two-view run.
        """

        url = self._session._locate_service
        if url is None or self._session._locate_service_identity is None:
            return
        from alphaapollo.domains.robotics.tools.default_toolset import (
            SingleViewClient,
            SingleViewServiceError,
        )

        identity = SingleViewClient(url).health()
        if identity != self._session._locate_service_identity:
            raise SingleViewServiceError(
                f"single-view locate service {url} now reports {identity}, not the "
                f"{self._session._locate_service_identity} this run started with"
            )

    def _check_vla_service(self) -> None:
        """Refuse to start against a dead or different shared VLA service.

        Raised before the model sees the task, so the episode is infrastructure-invalid
        (retried or recorded as missing), never a model failure.
        """

        service = self._session._vla_service
        if service is None:
            return
        from alphaapollo.domains.robotics.policy.serving.robodojo import (
            SharedPolicyServiceError,
            shared_policy_identity,
        )

        identity = shared_policy_identity(
            port=service["port"], checkpoint_sha256=service["checkpoint_sha256"]
        )
        if identity != service["identity"]:
            raise SharedPolicyServiceError(
                f"shared VLA service now reports {identity}, not the "
                f"{service['identity']} this run started with"
            )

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
        from alphaapollo.domains.robotics.tools import (
            RoboticsToolExecutor,
            build_robotics_tool_executors,
        )
        from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
        from alphaapollo.tool_execution.tools import ToolCatalog, ToolExecutor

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

        provider = (
            None
            if self._session._adapter is None
            else AgenticVLAProvider(
                adapter=self._session._adapter,
                fixed_native_instruction=(
                    interaction.task.instruction
                    if interaction.task.benchmark == "robodojo"
                    and self._session._require_original_vla_instruction
                    else None
                ),
                prediction_horizon=self._session._prediction_horizon,
                replan_steps=(
                    self._session._prediction_horizon
                    if self._session._vla_review
                    else self._session._replan_steps
                ),
                remaining_policy_steps=(
                    None
                    if self._session._vla_review
                    else lambda: interaction.remaining_policy_steps
                ),
                poison=poison,
            )
        )
        self._provider = provider

        # All reviewed tools share one proposal cache, including body corrections.
        # The common builder owns all ordinary tool-family bindings and limits.
        overrides: dict[str, ToolExecutor] = {}
        if self._session._vla_review:
            from alphaapollo.domains.robotics.tools.review import (
                ReviewedVLAControl,
            )

            reviewed = ReviewedVLAControl(
                provider=provider,
                episode=episode,
                instruction=interaction.task.instruction,
                prediction_horizon=self._session._prediction_horizon,
                preview_actions=episode.preview_actions,
                poison=poison,
            )
            overrides.update(control_arm=reviewed, vla_act=reviewed)
            if "control_body" in self._session._tool_ids:
                overrides["control_body"] = reviewed
        toolset = None
        if self._session._toolset is not None:
            from alphaapollo.domains.robotics.tools.default_toolset import (
                TOOLSET_ID,
                TOOLSET_V1_ID,
                V1_FAMILY_TOOLSET_IDS,
                DefaultToolset,
                SingleViewClient,
                toolset_behavior,
            )

            service = self._session._locate_service
            vla = None
            if "vla_act" in self._session._tool_ids:
                # vla_act reuses the common executor and its action capability check;
                # the toolset only shapes arguments and receipts.
                from alphaapollo.domains.robotics.tools.default_toolset import (
                    VLA_DEFAULT_ACTIONS,
                    VLA_MAX_ACTIONS,
                )

                vla = RoboticsToolExecutor(
                    build_robotics_tool_executors(
                        episode=episode,
                        tool_ids=("vla_act",),
                        vla_provider=provider,
                        vla_default_max_actions=VLA_DEFAULT_ACTIONS,
                        vla_max_actions_limit=VLA_MAX_ACTIONS,
                        vla_action_receipts=True,
                    ),
                    enforce_action_capabilities=interaction.supports_action_capabilities,
                )
            toolset = DefaultToolset(
                episode,
                single_view=SingleViewClient(service) if service else None,
                single_view_faults=self._session._toolset in V1_FAMILY_TOOLSET_IDS,
                provider=(
                    TOOLSET_V1_ID if self._session._toolset in V1_FAMILY_TOOLSET_IDS else TOOLSET_ID
                ),
                vla=vla,
                vla_task_instruction=None if vla is None else interaction.task.instruction,
                behavior=toolset_behavior(self._session._toolset),
                image_format=self._session._model_image_format or "png",
            )
            toolset_executors = {
                tool_id: toolset for tool_id in self._session._tool_ids if tool_id != "finish"
            }
            self._toolset = toolset
        executors = (
            toolset_executors
            if toolset is not None
            else build_robotics_tool_executors(
                episode=episode,
                tool_ids=tuple(t for t in self._session._tool_ids if t != "read_robotics_skill"),
                vla_provider=provider,
                perception_provider=(
                    None
                    if self._session._perception_provider is None
                    else _DetachedPerceptionProvider(self._session._perception_provider)
                ),
                perception_capabilities=self._session._perception_capabilities,
                perception_provider_identity=self._session._perception_provider_identity,
                vla_default_max_actions=self._session._max_vla_actions,
                vla_max_actions_limit=self._session._max_vla_actions,
                vla_action_receipts=self._session._vla_action_receipts,
                vla_min_actions=self._session._min_vla_actions,
                vla_deadline_monotonic=(
                    interaction.deadline_monotonic if self._session._idle_fallback else None
                ),
                vla_stall_policy=self._session._vla_stall_policy,
                overrides=overrides,
                locate_policy=self._session._locate_policy,
                episode_deadline_monotonic=interaction.deadline_monotonic,
                act_motion_policies=self._session._act_motion_policies,
                act_episode_deadline_monotonic=interaction.deadline_monotonic,
            )
        )

        bridge = ExecutorToolBridge(
            RoboticsToolExecutor(
                executors,
                enforce_action_capabilities=(
                    interaction.supports_action_capabilities and toolset is None
                ),
            ),
            allowed_tool_ids=tuple(executors),
        )
        tool_specs = list(self._session.tool_specs())
        if (
            "vla_act" in self._session._tool_ids
            and not self._session._vla_review
            and toolset is None
        ):
            from alphaapollo.domains.robotics.tools import vla_act_spec
            from alphaapollo.domains.robotics.tools._shared import thaw_json

            # Discovery must not turn an optional malformed descriptor into an
            # unrecorded execution failure. The action boundary still validates
            # capabilities and records its refusal before any handler/motion.
            try:
                capabilities = interaction.action_capabilities()
            except Exception:
                capabilities = None
            layout = capabilities.native_layout if capabilities is not None else None
            narrowed = vla_act_spec(
                max_actions_limit=self._session._max_vla_actions,
                action_receipts=self._session._vla_action_receipts,
                supports_gripper_handoff=(
                    layout is not None and layout.binary_gripper_channel is not None
                ),
            )
            if self._session._require_original_vla_instruction:
                parameters = thaw_json(narrowed.parameters)
                parameters["properties"]["instruction"]["enum"] = [self._planner_instruction()]
                narrowed = replace(narrowed, parameters=parameters)
            tool_specs = [narrowed if spec.tool_id == "vla_act" else spec for spec in tool_specs]
        environment = RobotEnvironment(
            episode=episode,
            instruction=self._planner_instruction(),
            task_id=interaction.task.task_id,
            benchmark=interaction.task.benchmark,
            tool_bridge=bridge,
            catalog=ToolCatalog(tuple(tool_specs)),
            finish_tool_id="finish" if "finish" in self._session._tool_ids else None,
            max_turns=self._session._runtime_max_turns,
            max_episode_steps=interaction.policy_horizon,
            deadline_monotonic=interaction.deadline_monotonic,
            publish_remaining_time=self._session._public_time_budget,
            tool_timeout_s=self._session._tool_timeout_s,
            load_artifact=self._session._load_artifact,
            image_frame=self._session._image_frame,
            action_feedback=self._session._action_feedback,
            identify_regions=self._session._identify_regions,
            episode_execution_id=interaction.episode_execution_id,
            **self._episode_workspace(),
            act_motion_policies=self._session._act_motion_policies,
            **(
                {
                    "toolset": toolset,
                    "toolset_finish_spec": self._session.tool_spec_by_id("finish"),
                }
                if toolset is not None
                else {}
            ),
            **(
                {
                    "prompt_layers": self._session._prompt_layers,
                    "original_time_budget_s": interaction.public_time_budget_s,
                    "vla_public_facts": {
                        "prediction_horizon": self._session._prediction_horizon,
                        "replan_steps": self._session._prediction_horizon
                        if self._session._vla_review
                        else self._session._replan_steps,
                    }
                    if "vla_act" in self._session._tool_ids
                    else None,
                }
                if self._session._prompt_layers is not None
                else {}
            ),
        )
        self._evidence_environment = environment
        return environment

    def _episode_workspace(self) -> dict[str, Any]:
        """Build this episode's own workspace; it is never shared between episodes."""

        options = self._session._workspace
        if options is None:
            return {}
        import hashlib
        import shutil
        import tempfile
        from pathlib import Path

        from alphaapollo.tool_execution.tools.episode_workspace import (
            PodmanEpisodeWorkspaceExecutor,
            compaction_guide,
            workspace_readme,
        )
        from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
        from alphaapollo.tool_execution.tools.pi_shell_tools import PiShellTools, ShellOptions

        aids = set(options.get("memory_aids", ()))
        pi_tools = (
            PiFileTools(options["node"], options["pi_package"])
            if options.get("file_tools") == "pi"
            else None
        )
        # Validated options: with the robot module, shell.robot_timeout_s is
        # robot_cli.bash_timeout_s (one value for the relay and the command limit).
        shell = (
            PiShellTools(pi_tools, ShellOptions(**options["shell"]))
            if options.get("shell") is not None
            else None
        )
        robot_cli = options.get("robot_cli")
        readme = workspace_readme(
            facts_guide="facts_guide" in aids,
            shell=shell,
            robot_cli=robot_cli is not None,
            robot_stop=bool(robot_cli and robot_cli.get("stop_after_failure")),
        )
        kit = Path(tempfile.mkdtemp(prefix="apollo-robokit-"))
        try:
            (kit / "robokit").mkdir()
            (kit / "robokit/README.md").write_text(readme, encoding="utf-8")
            files = {"robokit/README.md": readme}
            skills_opt = options.get("skills")
            if skills_opt:
                # Read-only at /workspace/skills, like the README beside it.
                from alphaapollo.domains.robotics.skills import skill_files

                selected_files = (
                    skill_files()
                    if skills_opt is True
                    else skill_files(names=skills_opt.get("names"))
                )
                for name, text in selected_files.items():
                    (kit / name).parent.mkdir(parents=True, exist_ok=True)
                    (kit / name).write_text(text, encoding="utf-8")
                    files[name] = text
            # The executor keeps the registered text; the directory is not needed after.
            workspace = PodmanEpisodeWorkspaceExecutor(
                str(kit),
                {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()},
                image=options["image"],
                python_executable=options.get("python", "/usr/local/bin/python"),
                timeout_s=options.get("timeout_s", 20),
                keep_key_frames="protect_key_frames" in aids,
                pi_tools=pi_tools,
                shell=shell,
            )
            if robot_cli is not None:
                # Programs run by the container bash reach the robot through this relay.
                from alphaapollo.domains.robotics.environment.robot_relay import RobotRelay

                workspace.attach_robot(RobotRelay(**robot_cli))
        finally:
            shutil.rmtree(kit)
        return {
            "workspace": workspace,
            "workspace_archive_dir": options.get("archive_dir"),
            "workspace_image_pointers": "image_pointers" in aids,
            "workspace_compaction_guide": (
                compaction_guide(facts_guide="facts_guide" in aids)
                if "compaction_guide" in aids
                else None
            ),
        }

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
        """The service identity and this episode's single-view calls, when it has them.

        ``locate_service.service_faults > 0`` marks an episode in which single-view
        locate failed for a service reason at least once.
        """

        if self._session._locate_service_identity is None or self._toolset is None:
            return {}
        return {
            "locate_service": {
                **self._session._locate_service_identity,
                **deepcopy(self._toolset.single_view_audit),
            }
        }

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
