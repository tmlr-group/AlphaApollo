# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Run-scoped and episode-scoped tool specification resolution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods._agentic.grants import (
    _PERCEPTION_TOOL_IDS,
    _PRIMITIVE_TOOL_IDS,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities


def toolset_spec_by_id(toolset: str | None, tool_id: str) -> Any:
    """Look up a single tool specification from an active robotics toolset."""

    if toolset is not None:
        from alphaapollo.domains.robotics.tools.default_toolset import SPECS_BY_TOOLSET

        return SPECS_BY_TOOLSET[toolset][tool_id]
    return None


def resolve_session_tool_specs(
    *,
    tool_ids: tuple[str, ...],
    toolset: str | None,
    vla_review: bool,
    max_vla_actions: int,
    vla_action_receipts: bool,
    arm_names: tuple[str, ...],
    perception_capabilities: PerceptionCapabilities | None,
    prompt_layers: Any,
    action_feedback: bool,
    control_arm_limits: Any = None,
) -> tuple[Any, ...]:
    """Build run-scoped tool spec templates from validated session grants and options."""

    published = _base_tool_specs(
        tool_ids=tool_ids,
        toolset=toolset,
        vla_review=vla_review,
        max_vla_actions=max_vla_actions,
        vla_action_receipts=vla_action_receipts,
        arm_names=arm_names,
        control_arm_limits=control_arm_limits,
        perception_capabilities=perception_capabilities,
        prompt_layers=prompt_layers,
    )
    if action_feedback:
        from alphaapollo.domains.robotics.environment.action_feedback import feedback_spec

        published = tuple(feedback_spec(spec) for spec in published)
    return published


def _base_tool_specs(
    *,
    tool_ids: tuple[str, ...],
    toolset: str | None,
    vla_review: bool,
    max_vla_actions: int,
    vla_action_receipts: bool,
    arm_names: tuple[str, ...],
    control_arm_limits: Any,
    perception_capabilities: PerceptionCapabilities | None,
    prompt_layers: Any,
) -> tuple[Any, ...]:
    if toolset is not None:
        from alphaapollo.domains.robotics.tools.default_toolset import SPECS_BY_TOOLSET

        specs = SPECS_BY_TOOLSET[toolset]
        return tuple(specs[tool_id] for tool_id in tool_ids)
    if vla_review:
        from alphaapollo.domains.robotics.tools.review import reviewed_control_specs

        return reviewed_control_specs(body_control="control_body" in tool_ids)

    from alphaapollo.domains.robotics.tools.catalog import robotics_tool_specs
    from alphaapollo.domains.robotics.tools.vla import vla_act_spec

    granted = robotics_tool_specs(tool_ids)
    if "read_robotics_skill" in tool_ids:
        from alphaapollo.domains.robotics.prompt_layers import skill_spec

        granted += (skill_spec(tool_ids),)
    narrowed = vla_act_spec(
        max_actions_limit=max_vla_actions,
        action_receipts=vla_action_receipts,
    )
    published = tuple(narrowed if spec.tool_id == narrowed.tool_id else spec for spec in granted)
    grounded = "back_project" in tool_ids
    has_primitives = any(tool_id in _PRIMITIVE_TOOL_IDS for tool_id in tool_ids)
    if grounded and has_primitives:
        from alphaapollo.domains.robotics.tools.primitives import grounded_primitive_spec

        published = tuple(grounded_primitive_spec(spec) for spec in published)
    if "control_arm" in tool_ids and (arm_names or control_arm_limits is not None):
        from alphaapollo.domains.robotics.tools.control_arm import (
            DEFAULT_CONTROL_ARM_LIMITS,
            control_arm_spec,
        )

        custom = control_arm_spec(arm_names, control_arm_limits or DEFAULT_CONTROL_ARM_LIMITS)
        published = tuple(custom if spec.tool_id == "control_arm" else spec for spec in published)
    if arm_names:
        if has_primitives:
            from alphaapollo.domains.robotics.tools.primitives import primitive_spec

            published = tuple(
                primitive_spec(spec, arm_names, grounded=grounded)
                if spec.tool_id in _PRIMITIVE_TOOL_IDS
                else spec
                for spec in published
            )
    if grounded and "move_to" in tool_ids:
        from alphaapollo.domains.robotics.tools.primitives import measured_move_spec

        published = tuple(
            measured_move_spec(spec) if spec.tool_id == "move_to" else spec for spec in published
        )
    if any(spec.tool_id in _PERCEPTION_TOOL_IDS for spec in published):
        from alphaapollo.domains.robotics.tools.perception import (
            PerceptionCapabilities,
            perception_tool_spec,
        )

        capabilities = (
            perception_capabilities
            if perception_capabilities is not None
            else PerceptionCapabilities(point_prompts=False)
        )
        published = tuple(perception_tool_spec(spec, capabilities) for spec in published)
    if prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import enabled, tool_spec

        if enabled(prompt_layers, "L3"):
            published = tuple(tool_spec(spec) for spec in published)
    return published


def narrow_episode_tool_specs(
    tool_specs: Sequence[Any],
    *,
    interaction: EpisodeInteraction,
    tool_ids: tuple[str, ...],
    vla_review: bool,
    has_toolset: bool,
    max_vla_actions: int,
    vla_action_receipts: bool,
    require_original_vla_instruction: bool,
    planner_instruction: str,
) -> tuple[Any, ...]:
    """Narrow episode-local ``vla_act`` schema against live backend capabilities and instruction."""

    if "vla_act" not in tool_ids or vla_review or has_toolset:
        return tuple(tool_specs)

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
        max_actions_limit=max_vla_actions,
        action_receipts=vla_action_receipts,
        supports_gripper_handoff=(layout is not None and layout.binary_gripper_channel is not None),
    )
    if require_original_vla_instruction:
        parameters = thaw_json(narrowed.parameters)
        parameters["properties"]["instruction"]["enum"] = [planner_instruction]
        narrowed = replace(narrowed, parameters=parameters)
    return tuple(narrowed if spec.tool_id == "vla_act" else spec for spec in tool_specs)
