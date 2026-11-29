# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Pose kinematics, target resolution, and bounded servo step synthesis."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from alphaapollo.domains.robotics.runtime import RobotEpisode, is_robot_inspection_episode
from alphaapollo.domains.robotics.runtime.pose import (
    local_to_world,
    quaternion,
    rotate_quaternion,
    x5_orientation,
)
from alphaapollo.domains.robotics.tools._shared import ToolArgumentError, back_project_pixel
from alphaapollo.tool_execution.tools.base import ToolRequest

# Conservative normalized-command bounds; the closed loop absorbs scale error.
_POS_METERS_PER_UNIT = 0.05
_ROT_RADIANS_PER_UNIT = 0.5
_POS_COMMAND_CLIP = 0.6
_ROT_COMMAND_CLIP = 0.25


def clip(value: float, bound: float) -> float:
    return max(-bound, min(bound, value))


def yaw_from_quat(quat: Sequence[float]) -> float:
    """World-frame yaw from an xyzw quaternion via atan2(R[1,0], R[0,0])."""

    x, y, z, w = (float(v) for v in quat)
    r10 = 2.0 * (x * y + w * z)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(r10, r00)


def distance_3d(target: tuple[float, float, float], current: tuple[float, float, float]) -> float:
    return math.sqrt(sum((target[i] - current[i]) ** 2 for i in range(3)))


def profile_step_limits(profile: str) -> tuple[float, float]:
    """Return per-step (translation_m, rotation_rad) limits for a motion profile."""
    return (0.01, 0.05) if profile == "precision" else (0.03, 0.125)


def default_move_tolerance(profile: str | None) -> float:
    """Return default arrival tolerance in meters for a motion profile."""
    return 0.005 if profile == "precision" else 0.01


def compute_servo_step(
    *,
    target: tuple[float, float, float],
    current: tuple[float, float, float],
    current_quat: Sequence[float],
    rotation: np.ndarray,
    position_error: float,
    orientation_error: float,
    grip: float,
    translation_limit: float,
    rotation_limit: float,
) -> tuple[list[float], list[float], list[float]]:
    """Compute one bounded 7-channel OSC command and semantic pose step."""
    command = (
        [
            clip((target[axis] - current[axis]) / _POS_METERS_PER_UNIT, _POS_COMMAND_CLIP)
            for axis in range(3)
        ]
        + [clip(float(v) / _ROT_RADIANS_PER_UNIT, _ROT_COMMAND_CLIP) for v in rotation]
        + [grip]
    )
    delta = np.asarray(target) - np.asarray(current)
    delta *= min(1.0, translation_limit / max(position_error, 1e-12))
    bounded_rotation = rotation * min(1.0, rotation_limit / max(orientation_error, 1e-12))
    next_position = (np.asarray(current) + delta).tolist()
    next_orientation = rotate_quaternion(current_quat, bounded_rotation)
    return command, next_position, next_orientation


def resolve_move_target(
    request: ToolRequest,
    *,
    episode: RobotEpisode,
    start_pos: tuple[float, float, float],
    read_eef_quat: Callable[[], list[float]],
    initial_steps_used: int,
) -> tuple[tuple[float, float, float], list[float] | None]:
    """Resolve a move_to request into an absolute XYZ target and optional quaternion."""
    target = np.array([request.arguments[axis] for axis in ("x", "y", "z")], dtype=float)
    mode = request.arguments.get("mode", "absolute")
    orientation_arg = request.arguments.get("quaternion_xyzw")
    goal_orientation = quaternion(orientation_arg).tolist() if orientation_arg is not None else None
    axes = request.arguments.get("grasp_axes")
    if axes is not None:
        if goal_orientation is not None:
            raise ToolArgumentError("choose grasp_axes or quaternion_xyzw")
        goal_orientation = x5_orientation(axes["approach"], axes["jaw"])
    ref = request.arguments.get("target_ref")
    if ref is not None:
        if mode != "absolute" or ref["episode_steps_used"] != initial_steps_used:
            raise ToolArgumentError("target_ref requires absolute mode and the current step")
        if not is_robot_inspection_episode(episode):
            raise ToolArgumentError("target_ref requires a calibrated depth observation")
        point = back_project_pixel(episode, ref["camera"], ref["pixel"])
        if point.steps_used != initial_steps_used:
            raise ToolArgumentError("stale measured target")
        target += point.world_xyz
    elif mode != "absolute":
        if mode == "gripper_relative":
            target = local_to_world(target, read_eef_quat())
        target += start_pos
    if "tool_point_local_m" in request.arguments:
        offset = request.arguments["tool_point_local_m"]
        start_orientation = read_eef_quat()
        if mode != "absolute":
            target += local_to_world(offset, start_orientation)
        target -= local_to_world(offset, goal_orientation or start_orientation)
    return tuple(target.tolist()), goal_orientation
