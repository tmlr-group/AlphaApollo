# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Public observation payloads, budget context, images, and action feedback."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.environment.projection import (
    direct_pose_proprioception,
    format_observation,
    is_review_proposal,
    load_observation_image_blocks,
    observation_payload,
    perception_overlay,
)
from alphaapollo.domains.robotics.runtime import PublicRobotObservation
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse


@dataclass(slots=True)
class PendingActionFeedback:
    """One normalized action awaiting dispatch and measured feedback."""

    request: ToolRequest
    before_observation: PublicRobotObservation | None
    before_steps: int
    dispatched: bool = False
    recorded: bool = False


@dataclass(frozen=True, slots=True)
class TurnFeedback:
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


def build_observation_payload(
    env: Any,
    outcome: ToolResponse | ToolError | None,
    *,
    request: ToolRequest | None = None,
    observation: PublicRobotObservation | None = None,
    environment_terminated: bool,
    environment_success: bool | None,
    next_action_required: bool,
) -> dict[str, Any]:
    """Project an observation/tool result using this environment's feedback settings."""

    externalize = (
        env._feedback_artifacts.externalize if env._feedback_artifacts is not None else None
    )
    return observation_payload(
        outcome,
        request=request,
        observation=observation,
        environment_terminated=environment_terminated,
        environment_success=environment_success,
        next_action_required=next_action_required,
        feedback_mode=env._feedback_mode,
        externalize_public_result=externalize,
    )


def format_turn(env: Any, payload: Mapping[str, Any]) -> str:
    """Model-visible text for a turn; an opt-in toolset reduces the payload."""

    if env._toolset is None:
        return format_observation(payload)
    projected = env._toolset.project(payload, env._toolset_outcome)
    for key in ("workflow_pause", "workflow_push"):
        if key in payload:
            projected[key] = payload[key]
    return format_observation(projected)


def load_images(
    env: Any,
    observation: PublicRobotObservation,
    overlay: Mapping[str, Any] | None = None,
    request: ToolRequest | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Load model-visible image blocks respecting feedback-budget view selection."""

    if env._load_artifact is None:
        if observation.rgb_views:
            raise RuntimeError(
                "robot observation contains image artifacts, but no artifact loader is configured"
            )
        return ()
    if env._feedback_budget is not None:
        observation = env._feedback_budget.views(observation, request)
        # An overlay is included only when its source view was selected.
        if overlay is not None and not any(
            v.name == overlay.get("camera") for v in observation.rgb_views
        ):
            overlay = None
    return load_observation_image_blocks(
        observation, env._load_artifact, overlay=overlay, image_frame=env._image_frame
    )


def select_step_images(
    env: Any,
    observation: PublicRobotObservation,
    *,
    done: bool,
    budget_overrun: bool,
    steps_exhausted: bool,
    outcome: ToolResponse | ToolError | None,
    program: tuple[Any, ...] | None,
    request: ToolRequest | None,
    image_blocks: tuple[Mapping[str, Any], ...] | None,
) -> tuple[Mapping[str, Any], ...]:
    """Select the post-step image blocks for continuation."""

    proposal_only = is_review_proposal(outcome)
    if done or budget_overrun or steps_exhausted or proposal_only:
        return ()
    if program is not None:
        # The program moved the robot: attach the scene as it left it.
        if env._toolset is not None:
            return env._toolset.image_blocks(observation, None, env._load_artifact)
        return load_images(env, observation)
    if image_blocks is None:
        if env._toolset is not None:
            return env._toolset.image_blocks(observation, outcome, env._load_artifact)
        return load_images(env, observation, overlay=perception_overlay(outcome), request=request)
    return image_blocks


def add_budget_context(env: Any, payload: dict[str, Any]) -> None:
    """Publish the same counters that enforce this Environment's budgets."""

    payload["episode_steps_used"] = env._steps_used
    payload["max_episode_steps"] = env._max_episode_steps
    payload["remaining_steps"] = env._remaining_steps()
    if env._deadline_monotonic is not None and env._publish_remaining_time:
        payload["remaining_time_s"] = max(0, math.ceil(env._deadline_monotonic - time.monotonic()))
    # Structured decisions include rejected calls and finish claims, but
    # exclude planner prose; this is not a Workflow or Runtime turn budget.
    payload["turns_used"] = env._turns_used
    payload["max_turns"] = env._max_turns
    payload["remaining_calls"] = (
        None if env._max_turns is None else max(0, env._max_turns - env._turns_used)
    )


def add_observation_context(
    env: Any,
    payload: dict[str, Any],
    observation: PublicRobotObservation,
    request: ToolRequest | None = None,
) -> None:
    """Attach budget counters, receipt hints, direct pose, and observation refs."""

    add_budget_context(env, payload)
    if env._receipt_hints is not None:
        payload["receipt_hints"] = env._receipt_hints.update(payload, request)
    if env._direct_pose_feedback:
        payload["observation"]["proprio"] = direct_pose_proprioception(observation)
    if env._observation_tools is not None:
        payload["observation_id"] = env._observation_tools.record(
            observation,
            env._steps_used,
            request,
        )
        if env._feedback_budget is not None:
            selected = env._feedback_budget.views(observation, request)
            payload["observation"]["visible_views"] = [v.name for v in selected.rgb_views]
            payload["observation"]["image_references"] = env._feedback_budget.references(
                observation, payload["observation_id"]
            )


def record_action_feedback(
    env: Any,
    payload: dict[str, Any],
    observation: PublicRobotObservation | None,
    *,
    uncertain: bool = False,
) -> None:
    """Record pending action-expectation feedback onto the public turn payload."""

    pending = env._pending_action_feedback
    if env._action_feedback is None:
        return
    if pending is not None and not pending.recorded:
        from alphaapollo.domains.robotics.environment.projection import attach_action_feedback

        request = pending.request
        public_tool = payload.get("tool", {})
        feedback = env._action_feedback.record(
            request,
            public_tool=public_tool,
            before_observation=pending.before_observation,
            after_observation=observation,
            before_steps=pending.before_steps,
            after_steps=None if uncertain else env._steps_used,
            dispatched=pending.dispatched,
            remaining_steps=env._remaining_steps(),
            uncertain=uncertain,
        )
        pending.recorded = True
        env._last_action_feedback = feedback
        payload.setdefault("tool", {"tool_id": request.tool_id, "call_id": request.call_id})
        attach_action_feedback(payload, feedback)
    env._feedback_observation = observation
