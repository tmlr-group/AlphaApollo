"""Reach checking, pose errors, step interpolation, and post-release departure."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    DEPART_M,
    DEPART_MIN_M,
    PROFILES,
    REACH_PLAN_TOL_M,
    STALL_PROGRESS_M,
    UNREACHABLE_M,
    UNREACHABLE_RAD,
)
from alphaapollo.domains.robotics.tools._default_toolset.geometry import (
    _slowdown_step,
    link_target,
    site_rotation,
)


def _departure(
    toolset: Any, observation: Any, goals: Mapping[str, list[float]]
) -> dict[str, list[float]]:
    """Straight back-out poses for just-released arms whose target needs one.

    The back-out runs along the gripper axis (from the fingertips toward the wrist),
    at most DEPART_M and no further than the target lies in that direction, and only
    when the target is at least DEPART_MIN_M behind the fingertips and DEPART_MIN_M to
    the side, the case where a straight line drags the open fingers sideways.
    A back-out the robot-only reach prediction places beyond REACH_PLAN_TOL_M (the
    edge of the arm's reach, where the elbow straightens) is halved, then dropped:
    backing out must not push the arm into a pose it cannot leave.
    """

    poses = {}
    for arm, goal in goals.items():
        if arm not in toolset._released:
            continue
        pose = toolset._arm_pose(observation, arm)
        axis = site_rotation(pose).apply([1.0, 0.0, 0.0])
        offset = np.asarray(goal[:3]) - np.asarray(pose[:3])
        back = float(-offset @ axis)
        side = float(np.linalg.norm(offset + back * axis))
        if back < DEPART_MIN_M or side < DEPART_MIN_M:
            continue
        distance = min(back, DEPART_M)
        while distance >= DEPART_MIN_M:
            point = [*(np.asarray(pose[:3]) - axis * distance).tolist(), *pose[3:6]]
            if _within_reach(toolset, arm, point):
                poses[arm] = point
                break
            distance /= 2
    return poses


def _within_reach(toolset: Any, arm: str, pose: Any) -> bool:
    """The robot-only reach prediction gets this arm within REACH_PLAN_TOL_M of pose."""

    check = getattr(toolset.episode, "reach_check", None)
    if not callable(check):
        return True
    position, quat = link_target(pose[:3], site_rotation(pose))
    try:
        (result,) = check(arm=arm, waypoints=[{"position": position, "quaternion_xyzw": quat}])
    except RuntimeError:
        return True
    except ValueError:
        return False
    return float(result.get("position_error_m", 0.0)) <= REACH_PLAN_TOL_M


def _errors(
    toolset: Any,
    observation: Any,
    goals: Mapping[str, list[float]],
    goal_rotations: Mapping[str, Any],
) -> dict[str, tuple[float, float]]:
    from scipy.spatial.transform import Rotation

    errors = {}
    for arm, goal in goals.items():
        pose = toolset._arm_pose(observation, arm)
        current = Rotation.from_quat(
            np.asarray(observation.arms[arm].end_effector_quaternion_xyzw, dtype=float)
        )
        errors[arm] = (
            float(np.linalg.norm(np.asarray(goal[:3]) - np.asarray(pose[:3]))),
            float((goal_rotations[arm] * current.inv()).magnitude()),
        )
    return errors


def _interpolate(
    toolset: Any,
    observation: Any,
    arm: str,
    goal: list[float],
    goal_rotation: Any,
    profile: Mapping[str, float],
    *,
    slowdown: bool = False,
) -> tuple[list, list]:
    """Next link target: at most one profile step from the measured site pose.

    With ``slowdown`` (M2) the translation and the turn each take precision steps once
    they are within MOVE_SLOW_ZONE_STEPS precision steps of the goal.
    """

    from scipy.spatial.transform import Rotation

    state = observation.arms[arm]
    current = Rotation.from_quat(np.asarray(state.end_effector_quaternion_xyzw, dtype=float))
    site = np.asarray(toolset._arm_pose(observation, arm)[:3])
    delta = np.asarray(goal[:3]) - site
    distance = float(np.linalg.norm(delta))
    turn = (goal_rotation * current.inv()).as_rotvec()
    angle = float(np.linalg.norm(turn))
    step_m, step_rad = profile["step_m"], profile["step_rad"]
    if slowdown:
        # Fast steps stop at the edge of the slow zone; inside it, precision steps.
        near = PROFILES["precision"]
        step_m = _slowdown_step(distance, step_m, near["step_m"])
        step_rad = _slowdown_step(angle, step_rad, near["step_rad"])
    if distance > step_m:
        delta *= step_m / distance
    if angle > step_rad:
        turn *= step_rad / angle
    rotation = Rotation.from_rotvec(turn) * current
    return link_target(site + delta, rotation)


def _unreachable(
    toolset: Any, goals: Mapping[str, list[float]], goal_rotations: Mapping[str, Any]
) -> list[str]:
    """Arms whose target the robot-only reach prediction cannot get to."""

    toolset._reach_residual = {}
    check = getattr(toolset.episode, "reach_check", None)
    if not callable(check):
        return []
    failed = []
    for arm, goal in goals.items():
        position, quat = link_target(goal[:3], goal_rotations[arm])
        try:
            (result,) = check(arm=arm, waypoints=[{"position": position, "quaternion_xyzw": quat}])
        except RuntimeError:
            return []
        except ValueError:
            failed.append(arm)
            continue
        toolset._reach_residual[arm] = float(result.get("position_error_m", 0.0))
        if (
            float(result.get("position_error_m", 0.0)) > UNREACHABLE_M
            or float(result.get("orientation_error_rad", 0.0)) > UNREACHABLE_RAD
        ):
            failed.append(arm)
    return failed


def _reach_limit(toolset: Any, arm: str) -> float:
    """How close this arm is predicted to get to the current move target."""

    return max(REACH_PLAN_TOL_M, toolset._reach_residual.get(arm, 0.0) + STALL_PROGRESS_M)
