# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Stateless LIBERO action previews and EEF-pose conversion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from alphaapollo.common.execution.robotics.backends.libero.validation import ACTION_DIM, _Invalid
from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotActionCapabilities,
    RobotObservation,
    to_public_robot_observation,
)


def _controller(environment: Any) -> Any:
    robots = getattr(environment, "robots", ())
    if len(robots) != 1:
        raise ValueError("LIBERO arm control requires exactly one robot")
    return robots[0].controller


def action_capabilities(environment: Any) -> RobotActionCapabilities:
    """Validate the official arm/gripper layout before publishing capabilities."""
    from alphaapollo.common.execution.robotics.pose import osc_action_layout

    robots = getattr(environment, "robots", ())
    native = environment if hasattr(environment, "action_dim") else environment.env
    if len(robots) != 1 or native.action_dim != 7 or robots[0].gripper.dof != 1:
        raise ValueError("LIBERO action capabilities require one six-channel arm and one gripper")
    return RobotActionCapabilities(
        native_layout=osc_action_layout(robots[0].controller),
        semantic_actions=frozenset({"eef_pose.world_m.quaternion_xyzw.gripper_closed_bool.v1"}),
    )


def preview_actions(
    values: Sequence[Sequence[float]],
    *,
    environment: Any,
    observation: RobotObservation,
) -> dict[str, Any]:
    from alphaapollo.common.execution.robotics.pose import osc_target_preview

    proprio = to_public_robot_observation(observation).proprioception
    if proprio is None or proprio.end_effector_frame != "world":
        raise ValueError("LIBERO preview requires measured world-frame EEF pose")
    return osc_target_preview(
        _controller(environment),
        values,
        current_position=proprio.end_effector_position_m,
        current_quaternion=proprio.end_effector_quaternion_xyzw,
    )


def pose_action_values(
    action: RobotAction,
    *,
    environment: Any,
    observation: RobotObservation,
) -> tuple[float, ...]:
    from alphaapollo.common.execution.robotics.pose import osc_action

    proprio = to_public_robot_observation(observation).proprioception
    if proprio is None or proprio.end_effector_frame != "world":
        raise ValueError("control_arm requires measured world-frame EEF pose")
    return tuple(
        osc_action(
            _controller(environment),
            position=action.arguments["position"],
            quaternion_xyzw=action.arguments["quaternion_xyzw"],
            gripper_closed=action.arguments["gripper_closed"],
            current_position=proprio.end_effector_position_m,
            current_quaternion=proprio.end_effector_quaternion_xyzw,
        )
    )


def action_values(action: RobotAction) -> tuple[float, ...]:
    values = action.arguments.get("values")
    if action.kind != "continuous" or (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or len(values) != ACTION_DIM
    ):
        raise _Invalid("LIBERO harness requires a continuous 7-D delta action")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in values
    ):
        raise _Invalid("LIBERO action values must be finite numbers")
    return tuple(float(value) for value in values)


__all__ = ["action_capabilities", "action_values", "pose_action_values", "preview_actions"]
