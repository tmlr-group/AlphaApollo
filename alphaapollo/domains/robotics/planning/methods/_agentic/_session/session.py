# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Run-scoped Agent episode session configuration and single-consumer scoping."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from alphacore.generation.vla.base import PublicVLAAdapter

from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction, _EpisodeDeadline
from alphaapollo.domains.robotics.planning.methods._agentic._session.episode import AgentEpisode
from alphaapollo.domains.robotics.planning.methods._agentic._session.memory import EpisodeMemory
from alphaapollo.domains.robotics.planning.methods._agentic._session.specs import (
    resolve_session_tool_specs,
    toolset_spec_by_id,
)
from alphaapollo.domains.robotics.planning.methods._agentic.grants import (
    _DEFAULT_TOOL_IDS,
    _PERCEPTION_TOOL_IDS,
    validate_evaluation_tool_ids,
)
from alphaapollo.domains.robotics.planning.methods._agentic.idle_fallback import IdleFallbackPolicy
from alphaapollo.domains.robotics.planning.methods._agentic.outcome import (
    AgenticRunFailure,
    _positive_int,
)
from alphaapollo.domains.robotics.tools.vla import VLAStallPolicy

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.controller import EpisodeResult
    from alphaapollo.domains.robotics.planning.verification import StopReviewState
    from alphaapollo.domains.robotics.tools.perception import (
        PerceptionCapabilities,
        PerceptionProvider,
    )


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a boolean")
    return value


def _require_unreviewed_vla(tool_ids: tuple[str, ...], vla_review: bool, name: str) -> None:
    if "vla_act" not in tool_ids or vla_review:
        raise ValueError(f"{name} requires unreviewed vla_act")


def _normalize_vla_service(vla_service: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if vla_service is None:
        return None
    if set(vla_service) != {"port", "checkpoint_sha256", "identity"}:
        raise ValueError("vla_service needs port, checkpoint_sha256 and identity")
    return {
        "port": vla_service["port"],
        "checkpoint_sha256": vla_service["checkpoint_sha256"],
        "identity": dict(vla_service["identity"]),
    }


def _validate_toolset_options(
    *,
    toolset: str,
    tool_ids: Sequence[str],
    system_prompt: str,
    locate_service: str | None,
    locate_service_identity: Mapping[str, str] | None,
    vla_service: Mapping[str, Any] | None,
    workspace: Mapping[str, Any] | None,
    vla_review: bool,
    require_original_vla_instruction: bool,
    vla_action_receipts: bool,
    min_vla_actions: int | None,
    idle_fallback: IdleFallbackPolicy | None,
    vla_stall_policy: VLAStallPolicy | None,
) -> tuple[str, ...]:
    from alphaapollo.domains.robotics.tools import default_toolset

    default_toolset.check_toolset(toolset)
    if (toolset in default_toolset.SINGLE_VIEW_TOOLSET_IDS) != (locate_service is not None):
        raise ValueError("locate_service is required by, and only allowed with, single view")
    if (locate_service is not None) != (locate_service_identity is not None):
        raise ValueError("a single-view locate_service needs the identity its /health reported")
    validated_tool_ids = default_toolset.validate_tool_ids(tool_ids, toolset)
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
    if (
        toolset == default_toolset.TOOLSET_GENERAL_ID
        and workspace is not None
        and workspace.get("skills")
    ):
        raise ValueError(f"toolset {toolset!r} has no skills")
    # A toolset prompt depends on the grant (general tools, skills), which the
    # caller knows; it must still be one the toolset builds.
    if not default_toolset.is_system_prompt(toolset, system_prompt):
        raise ValueError(f"toolset {toolset!r} needs a prompt from default_toolset.system_prompt")
    return validated_tool_ids


def _validate_perception_options(
    *,
    tool_ids: tuple[str, ...],
    perception_provider: PerceptionProvider | None,
    perception_capabilities: PerceptionCapabilities | None,
) -> PerceptionCapabilities | None:
    granted_perception = tuple(id_ for id_ in _PERCEPTION_TOOL_IDS if id_ in tool_ids)
    if perception_provider is not None:
        from alphaapollo.domains.robotics.tools.perception import PerceptionProvider

        if not isinstance(perception_provider, PerceptionProvider):
            raise TypeError("perception_provider must implement PerceptionProvider")
    # Both directions are configuration errors rather than silent no-ops: a
    # grant without a provider would fail at the first call, mid-episode,
    # and a provider without a grant means an operator asked for perception
    # and the Agent will never see it.
    if granted_perception and perception_provider is None:
        raise ValueError(f"granting {list(granted_perception)} requires a perception provider")
    if perception_provider is not None and not granted_perception:
        raise ValueError(
            "a perception provider was supplied but no perception tool is granted; "
            f"grant one of {list(_PERCEPTION_TOOL_IDS)} or remove the provider"
        )
    if perception_capabilities is None:
        if not granted_perception:
            return None
        from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities

        return PerceptionCapabilities(point_prompts=False)
    from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities

    if not isinstance(perception_capabilities, PerceptionCapabilities):
        raise TypeError("perception_capabilities must be PerceptionCapabilities")
    return perception_capabilities


def _resolve_prompt_layers(
    prompt_layers: Any,
    *,
    tool_ids: tuple[str, ...],
    system_prompt: str,
) -> tuple[Any, str]:
    if prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import check_skill_grant, normalize
        from alphaapollo.domains.robotics.prompt_layers import system_prompt as layered_system

        normalized = normalize(prompt_layers)
        check_skill_grant(normalized, tool_ids)
        return normalized, layered_system(system_prompt, normalized, tool_ids)
    if "read_robotics_skill" in tool_ids:
        raise ValueError("read_robotics_skill requires opt-in L4")
    return None, system_prompt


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
        vla_action_receipts: bool = False,
        public_time_budget: bool = False,
        arm_names: tuple[str, ...] = (),
        control_arm_limits: Any = None,
        min_vla_actions: int | None = None,
        idle_fallback: IdleFallbackPolicy | None = None,
        vla_stall_policy: VLAStallPolicy | None = None,
        workspace: Mapping[str, Any] | None = None,
        prompt_layers=None,
        task_requirements: Mapping[str, Sequence[str]] | None = None,
        toolset: str | None = None,
        locate_service: str | None = None,
        locate_service_identity: Mapping[str, str] | None = None,
        vla_service: Mapping[str, Any] | None = None,
        model_image_format: str | None = None,
    ) -> None:
        public_time_budget, system_prompt = self._configure_tools_and_vla(
            task_requirements=task_requirements,
            toolset=toolset,
            tool_ids=tool_ids,
            system_prompt=system_prompt,
            locate_service=locate_service,
            locate_service_identity=locate_service_identity,
            vla_service=vla_service,
            model_image_format=model_image_format,
            workspace=workspace,
            prompt_layers=prompt_layers,
            public_time_budget=public_time_budget,
            vla_review=vla_review,
            require_original_vla_instruction=require_original_vla_instruction,
            action_feedback=action_feedback,
            vla_action_receipts=vla_action_receipts,
            min_vla_actions=min_vla_actions,
            max_vla_actions=max_vla_actions,
            idle_fallback=idle_fallback,
            vla_stall_policy=vla_stall_policy,
        )
        self._configure_runtime_and_budgets(
            adapter=adapter,
            load_artifact=load_artifact,
            system_prompt=system_prompt,
            prediction_horizon=prediction_horizon,
            replan_steps=replan_steps,
            max_vla_actions=max_vla_actions,
            tool_timeout_s=tool_timeout_s,
            runtime_max_turns=runtime_max_turns,
            quarantine=quarantine,
            memory=memory,
            perception_provider=perception_provider,
            perception_capabilities=perception_capabilities,
            perception_provider_identity=perception_provider_identity,
            image_frame=image_frame,
            arm_names=arm_names,
            public_time_budget=public_time_budget,
        )
        # None keeps control_arm's own per-call bounds.
        self._control_arm_limits = control_arm_limits
        self._tool_specs = self._resolve_tool_specs()
        self._current_episode: AgentEpisode | None = None

    def _configure_tools_and_vla(
        self,
        *,
        task_requirements: Mapping[str, Sequence[str]] | None,
        toolset: str | None,
        tool_ids: Sequence[str],
        system_prompt: str,
        locate_service: str | None,
        locate_service_identity: Mapping[str, str] | None,
        vla_service: Mapping[str, Any] | None,
        model_image_format: str | None,
        workspace: Mapping[str, Any] | None,
        prompt_layers: Any,
        public_time_budget: bool,
        vla_review: bool,
        require_original_vla_instruction: bool,
        action_feedback: bool,
        vla_action_receipts: bool,
        min_vla_actions: int | None,
        max_vla_actions: int,
        idle_fallback: IdleFallbackPolicy | None,
        vla_stall_policy: VLAStallPolicy | None,
    ) -> tuple[bool, str]:
        # Declared per-task requirement lines (by native task name), appended to the
        # system prompt as their own section. An opt-in observation condition: the
        # lines are public-language clarifications, recorded in method identity.
        self._task_requirements = {
            str(name): tuple(str(line) for line in lines)
            for name, lines in (task_requirements or {}).items()
        }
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
        self._vla_service = _normalize_vla_service(vla_service)
        if toolset is not None:
            self._tool_ids = _validate_toolset_options(
                toolset=toolset,
                tool_ids=tool_ids,
                system_prompt=system_prompt,
                locate_service=locate_service,
                locate_service_identity=locate_service_identity,
                vla_service=vla_service,
                workspace=workspace,
                vla_review=vla_review,
                require_original_vla_instruction=require_original_vla_instruction,
                vla_action_receipts=vla_action_receipts,
                min_vla_actions=min_vla_actions,
                idle_fallback=idle_fallback,
                vla_stall_policy=vla_stall_policy,
            )
            public_time_budget = True
        else:
            self._tool_ids = validate_evaluation_tool_ids(tool_ids)
        # Opt-in per-episode workspace (image, python, timeout_s, archive_dir, memory_aids).
        self._workspace = dict(workspace) if workspace is not None else None
        self._prompt_layers, system_prompt = _resolve_prompt_layers(
            prompt_layers,
            tool_ids=self._tool_ids,
            system_prompt=system_prompt,
        )
        self._configure_vla_options(
            vla_review=vla_review,
            require_original_vla_instruction=require_original_vla_instruction,
            action_feedback=action_feedback,
            vla_action_receipts=vla_action_receipts,
            min_vla_actions=min_vla_actions,
            max_vla_actions=max_vla_actions,
            idle_fallback=idle_fallback,
            vla_stall_policy=vla_stall_policy,
        )
        return public_time_budget, system_prompt

    def _configure_vla_options(
        self,
        *,
        vla_review: bool,
        require_original_vla_instruction: bool,
        action_feedback: bool,
        vla_action_receipts: bool,
        min_vla_actions: int | None,
        max_vla_actions: int,
        idle_fallback: IdleFallbackPolicy | None,
        vla_stall_policy: VLAStallPolicy | None,
    ) -> None:
        self._vla_review = _require_bool(vla_review, "vla_review")
        if vla_review and set(self._tool_ids) not in (
            {"control_arm", "vla_act"},
            {"control_arm", "control_body", "vla_act"},
        ):
            raise ValueError("VLA review requires control_arm and vla_act, optionally control_body")
        self._require_original_vla_instruction = _require_bool(
            require_original_vla_instruction,
            "require_original_vla_instruction",
        )
        if require_original_vla_instruction and "vla_act" not in self._tool_ids:
            raise ValueError("require_original_vla_instruction requires vla_act")
        self._action_feedback = _require_bool(action_feedback, "action_feedback")
        self._vla_action_receipts = _require_bool(vla_action_receipts, "vla_action_receipts")
        if vla_action_receipts and ("vla_act" not in self._tool_ids or vla_review):
            raise ValueError("vla_action_receipts requires vla_act without VLA review")
        if min_vla_actions is not None:
            min_vla_actions = _positive_int(min_vla_actions, name="min_vla_actions")
            _require_unreviewed_vla(self._tool_ids, vla_review, "min_vla_actions")
            if min_vla_actions > max_vla_actions:
                raise ValueError("min_vla_actions must be <= max_vla_actions")
        self._min_vla_actions = min_vla_actions
        if idle_fallback is not None:
            if not isinstance(idle_fallback, IdleFallbackPolicy):
                raise TypeError("idle_fallback must be IdleFallbackPolicy")
            _require_unreviewed_vla(self._tool_ids, vla_review, "idle_fallback")
        self._idle_fallback = idle_fallback
        if vla_stall_policy is not None:
            if not isinstance(vla_stall_policy, VLAStallPolicy):
                raise TypeError("vla_stall_policy must be VLAStallPolicy")
            _require_unreviewed_vla(self._tool_ids, vla_review, "vla_stall_policy")
        self._vla_stall_policy = vla_stall_policy

    def _configure_runtime_and_budgets(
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
        memory: EpisodeMemory | None,
        perception_provider: PerceptionProvider | None,
        perception_capabilities: PerceptionCapabilities | None,
        perception_provider_identity: Mapping[str, Any] | None,
        image_frame: str,
        arm_names: tuple[str, ...],
        public_time_budget: bool,
    ) -> None:
        self._public_time_budget = _require_bool(public_time_budget, "public_time_budget")
        self._arm_names = arm_names
        self._image_frame = image_frame
        self._perception_capabilities = _validate_perception_options(
            tool_ids=self._tool_ids,
            perception_provider=perception_provider,
            perception_capabilities=perception_capabilities,
        )
        self._perception_provider = perception_provider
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
        if self._vla_review and self._prediction_horizon > 50:
            raise ValueError("VLA review requires prediction_horizon in 1..50")
        self._replan_steps = _positive_int(replan_steps, name="replan_steps")
        if self._replan_steps > self._prediction_horizon:
            raise ValueError("replan_steps cannot exceed prediction_horizon")
        self._max_vla_actions = _positive_int(max_vla_actions, name="max_vla_actions")
        if self._vla_review and self._max_vla_actions != 15:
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
        return toolset_spec_by_id(self._toolset, tool_id)

    def tool_specs(self) -> tuple[Any, ...]:
        """Return run-scoped templates; each episode may narrow its schemas."""

        return self._tool_specs

    def _resolve_tool_specs(self) -> tuple[Any, ...]:
        return resolve_session_tool_specs(
            tool_ids=self._tool_ids,
            toolset=self._toolset,
            vla_review=self._vla_review,
            max_vla_actions=self._max_vla_actions,
            vla_action_receipts=self._vla_action_receipts,
            arm_names=self._arm_names,
            control_arm_limits=self._control_arm_limits,
            perception_capabilities=self._perception_capabilities,
            prompt_layers=self._prompt_layers,
            action_feedback=self._action_feedback,
        )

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
