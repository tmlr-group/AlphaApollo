# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Episode-scoped VLA provider, tool executor, and RobotEnvironment assembly."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods._agentic._session.services import (
    _DetachedPerceptionProvider,
)
from alphaapollo.domains.robotics.planning.methods._agentic._session.specs import (
    narrow_episode_tool_specs,
)
from alphaapollo.domains.robotics.planning.methods._agentic.vla_provider import (
    AgenticVLAProvider,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.methods._agentic._session.session import (
        AgentEpisodeSession,
    )


def effective_replan_steps(session: AgentEpisodeSession) -> int:
    """Return the active replan step count (full horizon under VLA review)."""

    return session._prediction_horizon if session._vla_review else session._replan_steps


def build_vla_provider(
    session: AgentEpisodeSession,
    interaction: EpisodeInteraction,
    *,
    poison: Callable[[BaseException], None],
) -> AgenticVLAProvider | None:
    """Construct the episode-scoped VLA provider when an adapter is configured."""

    if session._adapter is None:
        return None
    return AgenticVLAProvider(
        adapter=session._adapter,
        fixed_native_instruction=(
            interaction.task.instruction
            if interaction.task.benchmark == "robodojo"
            and session._require_original_vla_instruction
            else None
        ),
        prediction_horizon=session._prediction_horizon,
        replan_steps=effective_replan_steps(session),
        remaining_policy_steps=(
            None if session._vla_review else lambda: interaction.remaining_policy_steps
        ),
        poison=poison,
    )


def build_tool_executors(
    session: AgentEpisodeSession,
    interaction: EpisodeInteraction,
    *,
    episode: Any,
    provider: AgenticVLAProvider | None,
    poison: Callable[[BaseException], None],
) -> tuple[Mapping[str, Any], Any]:
    """Bind episode tool executors and return ``(executors, optional_toolset)``."""

    from alphaapollo.domains.robotics.tools import (
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )
    from alphaapollo.tool_execution.tools import ToolExecutor

    if session._toolset is not None:
        from alphaapollo.domains.robotics.tools.default_toolset import (
            PROVENANCE_PROVIDER,
            DefaultToolset,
            SingleViewClient,
            toolset_behavior,
        )

        service = session._locate_service
        vla = None
        if "vla_act" in session._tool_ids:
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
            single_view_faults=True,
            provider=PROVENANCE_PROVIDER,
            vla=vla,
            vla_task_instruction=None if vla is None else interaction.task.instruction,
            behavior=toolset_behavior(session._toolset),
            image_format=session._model_image_format or "png",
        )
        toolset_executors = {
            tool_id: toolset for tool_id in session._tool_ids if tool_id != "finish"
        }
        return toolset_executors, toolset

    # All reviewed tools share one proposal cache, including body corrections.
    # The common builder owns all ordinary tool-family bindings and limits.
    overrides: dict[str, ToolExecutor] = {}
    if session._vla_review:
        from alphaapollo.domains.robotics.tools.review import ReviewedVLAControl

        reviewed = ReviewedVLAControl(
            provider=provider,
            episode=episode,
            instruction=interaction.task.instruction,
            prediction_horizon=session._prediction_horizon,
            preview_actions=episode.preview_actions,
            poison=poison,
        )
        overrides.update(control_arm=reviewed, vla_act=reviewed)
        if "control_body" in session._tool_ids:
            overrides["control_body"] = reviewed

    executors = build_robotics_tool_executors(
        episode=episode,
        tool_ids=tuple(t for t in session._tool_ids if t != "read_robotics_skill"),
        vla_provider=provider,
        perception_provider=(
            None
            if session._perception_provider is None
            else _DetachedPerceptionProvider(session._perception_provider)
        ),
        perception_capabilities=session._perception_capabilities,
        perception_provider_identity=session._perception_provider_identity,
        vla_default_max_actions=session._max_vla_actions,
        vla_max_actions_limit=session._max_vla_actions,
        vla_action_receipts=session._vla_action_receipts,
        vla_min_actions=session._min_vla_actions,
        vla_deadline_monotonic=(interaction.deadline_monotonic if session._idle_fallback else None),
        vla_stall_policy=session._vla_stall_policy,
        control_arm_limits=session._control_arm_limits,
        overrides=overrides,
    )
    return executors, None


def build_robot_environment(
    session: AgentEpisodeSession,
    interaction: EpisodeInteraction,
    *,
    episode: Any,
    executors: Mapping[str, Any],
    toolset: Any,
    planner_instruction: str,
    workspace_kwargs: Mapping[str, Any],
) -> RobotEnvironment:
    """Assemble the episode's public ``RobotEnvironment`` and narrowed tool catalog."""

    from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
    from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
    from alphaapollo.tool_execution.tools import ToolCatalog

    bridge = ExecutorToolBridge(
        RoboticsToolExecutor(
            executors,
            enforce_action_capabilities=(
                interaction.supports_action_capabilities and toolset is None
            ),
        ),
        allowed_tool_ids=tuple(executors),
    )
    tool_specs = narrow_episode_tool_specs(
        session.tool_specs(),
        interaction=interaction,
        tool_ids=session._tool_ids,
        vla_review=session._vla_review,
        has_toolset=toolset is not None,
        max_vla_actions=session._max_vla_actions,
        vla_action_receipts=session._vla_action_receipts,
        require_original_vla_instruction=session._require_original_vla_instruction,
        planner_instruction=planner_instruction,
    )
    return RobotEnvironment(
        episode=episode,
        instruction=planner_instruction,
        task_id=interaction.task.task_id,
        benchmark=interaction.task.benchmark,
        tool_bridge=bridge,
        catalog=ToolCatalog(tool_specs),
        finish_tool_id="finish" if "finish" in session._tool_ids else None,
        max_turns=session._runtime_max_turns,
        max_episode_steps=interaction.policy_horizon,
        deadline_monotonic=interaction.deadline_monotonic,
        publish_remaining_time=session._public_time_budget,
        tool_timeout_s=session._tool_timeout_s,
        load_artifact=session._load_artifact,
        image_frame=session._image_frame,
        action_feedback=session._action_feedback,
        episode_execution_id=interaction.episode_execution_id,
        **workspace_kwargs,
        **(
            {
                "toolset": toolset,
                "toolset_finish_spec": session.tool_spec_by_id("finish"),
            }
            if toolset is not None
            else {}
        ),
        **(
            {
                "prompt_layers": session._prompt_layers,
                "original_time_budget_s": interaction.public_time_budget_s,
                "vla_public_facts": {
                    "prediction_horizon": session._prediction_horizon,
                    "replan_steps": effective_replan_steps(session),
                }
                if "vla_act" in session._tool_ids
                else None,
            }
            if session._prompt_layers is not None
            else {}
        ),
    )
