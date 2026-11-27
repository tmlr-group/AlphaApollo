# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Public observation, proprioception, and action-feedback formatting."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from alphaapollo.domains.robotics.environment._projection.tool_results import (
    _copy_fields,
    agent_tool_response_payload,
)
from alphaapollo.domains.robotics.runtime import PublicRobotObservation
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.default.projection import FeedbackMode


def agent_observation_payload(observation: PublicRobotObservation) -> dict[str, Any]:
    """Return the complete allowlist for an implicitly model-visible observation.

    Image bytes are attached as separate content blocks. The JSON record names
    those blocks without exposing artifact identifiers or any generic Backend
    state, timestamp, or metadata.
    """

    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    return {"visible_views": [view.name for view in observation.rgb_views]}


def observation_to_payload(observation: PublicRobotObservation) -> dict[str, Any]:
    """Compatibility name for the Agent-visible observation projection."""

    return agent_observation_payload(observation)


def direct_pose_proprioception(observation: PublicRobotObservation) -> dict[str, Any]:
    """Expose only the robot measurements needed to choose an absolute EEF target."""

    if observation.arms:
        return {
            "arms": {
                name: {
                    "joint_positions_rad": list(arm.joint_positions_rad),
                    "end_effector_position_m": list(arm.end_effector_position_m),
                    "end_effector_quaternion_xyzw": list(arm.end_effector_quaternion_xyzw),
                    "end_effector_frame": arm.end_effector_frame,
                    "gripper_opening": arm.gripper_opening,
                }
                for name, arm in observation.arms.items()
            }
        }
    proprio = observation.proprioception
    if (
        proprio is None
        or proprio.end_effector_position_m is None
        or proprio.end_effector_quaternion_xyzw is None
    ):
        raise ValueError("control_arm requires measured EEF position and orientation in feedback")
    result = {
        "end_effector_position_m": list(proprio.end_effector_position_m),
        "end_effector_quaternion_xyzw": list(proprio.end_effector_quaternion_xyzw),
        "end_effector_frame": proprio.end_effector_frame,
        "gripper_joint_positions_m": (
            None
            if proprio.gripper_joint_positions_m is None
            else list(proprio.gripper_joint_positions_m)
        ),
    }
    for name in (
        "base_position_m",
        "base_quaternion_xyzw",
        "torso_joint_positions_m",
        "torso_joint_limits_m",
    ):
        value = getattr(proprio, name)
        if value is not None:
            result[name] = list(value)
    if proprio.gripper_closed is not None:
        result["gripper_closed"] = proprio.gripper_closed
    return result


def attach_action_feedback(payload: dict[str, Any], feedback: Mapping[str, Any]) -> None:
    """Attach only the Environment-owned feedback fields, never arbitrary tool stdout."""
    tool = payload.get("tool")
    if not isinstance(tool, dict):
        return
    execution = feedback.get("execution", {})
    outcome = feedback.get("outcome", {})
    attempt = feedback.get("attempt", {})
    public_outcome = _copy_fields(outcome, {"grasp", "matched", "reason", "basis"})
    expected = outcome.get("expected")
    public_outcome["expected"] = (
        _copy_fields(
            expected,
            {
                "description",
                "arm",
                "frame",
                "position_m",
                "position_tolerance_m",
                "jaw_opening_m",
                "jaw_tolerance_m",
                "grasp",
            },
        )
        if isinstance(expected, Mapping)
        else None
    )
    public_outcome["checks"] = [
        _copy_fields(
            item, {"criterion", "matched", "position_error_m", "measured_jaw_opening_m", "observed"}
        )
        for item in outcome.get("checks", [])
        if isinstance(item, Mapping)
    ][:3]
    public_attempt = _copy_fields(
        attempt,
        {
            "sequence",
            "fingerprint",
            "previous_same_attempt",
            "retained_same_attempts",
            "retained_definite_failures",
            "measured_pose_progress",
            "history_evicted_groups",
        },
    )
    public_attempt["recent_same_attempts"] = [
        _copy_fields(
            item, {"sequence", "execution", "matched", "known_incomplete_outcome", "steps_used"}
        )
        for item in attempt.get("recent_same_attempts", [])
        if isinstance(item, Mapping)
    ][-4:]
    warning = attempt.get("warning")
    public_attempt["warning"] = (
        _copy_fields(warning, {"code", "previous_attempt", "definite_failures", "message"})
        if isinstance(warning, Mapping)
        else None
    )
    tool["feedback"] = {
        "schema_version": 1,
        "execution": _copy_fields(
            execution,
            {
                "status",
                "stop_reason",
                "acknowledged",
                "action_executed",
                "steps_used",
                "episode_steps_used",
                "remaining_steps",
            },
        ),
        "outcome": public_outcome,
        "attempt": public_attempt,
    }


def observation_payload(
    result: ToolResponse | ToolError | None,
    *,
    request: ToolRequest | None = None,
    observation: PublicRobotObservation | None = None,
    environment_terminated: bool,
    environment_success: bool | None,
    next_action_required: bool,
    feedback_mode: FeedbackMode = "differentiated",
    externalize_public_result: Callable[[str, dict[str, Any]], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Build the JSON-safe observation recorded after one planner action.

    ``result`` is None for initial observations, planner text and advisory calls.
    With a request but no result, the tool is recorded as advisory (``finish``).
    The environment fields describe the episode; ``tool`` describes only the
    current operation. ``environment_success`` is retained as an input for
    compatibility, but task verdicts are evaluator evidence and never appear
    in model-visible feedback, including after native termination.
    """

    payload: dict[str, Any] = {
        "environment_terminated": bool(environment_terminated),
        "environment_success": None,
        "next_action_required": bool(next_action_required),
    }
    if result is not None:
        payload["tool"] = agent_tool_response_payload(
            result,
            request=request,
            feedback_mode=feedback_mode,
            externalize_public_result=externalize_public_result,
        )
    elif request is not None:
        payload["tool"] = {
            "ok": True,
            "call_id": request.call_id,
            "tool_id": request.tool_id,
            "advisory": True,
        }
    if observation is not None:
        payload["observation"] = agent_observation_payload(observation)
    return payload


def format_observation(payload: Mapping[str, Any]) -> str:
    """Encode one observation payload for the next planner turn."""

    if not isinstance(payload, Mapping):
        raise TypeError("observation payload must be a mapping")
    return json.dumps(dict(payload), sort_keys=True)
