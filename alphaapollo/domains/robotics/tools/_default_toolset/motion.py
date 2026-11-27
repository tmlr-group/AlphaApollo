"""Arm motion, gripper actuation, reach checking, departure, and hold-step execution."""

# ruff: noqa: E501 - model-facing error messages keep reviewed wording.
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    ARMS,
    CONTACT_MIN_OPENING_M,
    DEPART_M,
    DEPART_MIN_M,
    GRIPPER_DEFAULT_STEPS,
    GRIPPER_MAX_OPENING_M,
    GRIPPER_MAX_STEPS,
    GRIPPER_MIN_STEPS,
    GRIPPER_SETTLED_M,
    MOVE_DISTANCE_MAX_STEPS,
    MOVE_MAX_STEPS,
    PROFILES,
    REACH_PLAN_TOL_M,
    RELEASE_MIN_STEPS,
    STALL_PROGRESS_M,
    STALL_PROGRESS_RAD,
    STALL_WINDOW,
    UNREACHABLE_M,
    UNREACHABLE_RAD,
    WAIT_MAX_STEPS,
    _fmt,
)
from alphaapollo.domains.robotics.tools._default_toolset.geometry import (
    _slowdown_step,
    link_target,
    move_budget,
    site_rotation,
)
from alphaapollo.domains.robotics.tools._default_toolset.specs import (
    ToolsetResponse,
    _EpisodeEnded,
    _ModelError,
)


def _budget(requested: int, remaining_steps: int | None) -> int:
    if remaining_steps is None:
        return requested
    return max(0, min(requested, int(remaining_steps)))


def _send(
    toolset: Any,
    targets: Mapping[str, tuple[list, list]],
    *,
    deadline: float | None = None,
) -> Any:
    """Send one control step; targets map arm -> (link position, link xyzw).

    Every step repeats each gripper's current command: closed or open, or the
    opening an arm was partly released to.
    """

    from alphaapollo.domains.robotics.runtime import RobotAction
    from alphaapollo.domains.robotics.runtime.episode import execute_with_dispatch_guard

    if deadline is not None and time.monotonic() >= deadline:
        return None
    # The simulator may end the episode on any step (success ends it at once). A
    # backend refuses actions after that, so nothing more is sent.
    if toolset._episode_over():
        raise _EpisodeEnded
    if not toolset._partial:
        arguments = {
            arm: {
                "position": list(map(float, position)),
                "quaternion_xyzw": list(map(float, quat)),
                "gripper_closed": bool(toolset._closed[arm]),
            }
            for arm, (position, quat) in targets.items()
        }
        action = RobotAction(
            kind="eef_pose",
            arguments={"targets": arguments},
            provenance={"provider": toolset.provider},
        )
    else:
        from alphaapollo.domains.robotics.runtime.gripper_commands import (
            NUMERIC_GRIPPER_EEF_KIND,
        )

        arguments = {
            arm: {
                "position": list(map(float, position)),
                "quaternion_xyzw": list(map(float, quat)),
                "gripper_command": toolset._partial.get(arm, 0.0 if toolset._closed[arm] else 1.0),
            }
            for arm, (position, quat) in targets.items()
        }
        action = RobotAction(
            kind=NUMERIC_GRIPPER_EEF_KIND,
            arguments={"targets": arguments},
            provenance={"provider": toolset.provider},
        )
    try:
        return execute_with_dispatch_guard(toolset.episode, action, None)
    except RuntimeError:
        # Only the backend's refusal of an action on a finished episode is absorbed.
        if toolset._episode_over():
            raise _EpisodeEnded from None
        raise


def _hold_targets(observation: Any) -> dict[str, tuple[list, list]]:
    return {
        arm: (
            list(observation.arms[arm].end_effector_position_m),
            list(observation.arms[arm].end_effector_quaternion_xyzw),
        )
        for arm in ARMS
    }


def _parse_move_args(
    toolset: Any,
    request: Any,
) -> tuple[dict[str, list[float]], Mapping[str, float], Mapping[str, float], bool, int | None]:
    """Validate ``move`` arguments and return ``(goals, profile, tolerance, slowdown, max_steps)``."""

    args = request.arguments
    targets = args.get("targets")
    if not isinstance(targets, list) or not 1 <= len(targets) <= 2:
        raise _ModelError("bad_argument", "targets must list one or two arm targets")
    goals: dict[str, list[float]] = {}
    for index, target in enumerate(targets):
        if not isinstance(target, Mapping) or target.get("arm") not in ARMS:
            raise _ModelError("bad_argument", f"targets[{index}].arm must be left or right")
        pose = target.get("pose")
        if (
            not isinstance(pose, list)
            or len(pose) != 6
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in pose
            )
        ):
            raise _ModelError(
                "bad_argument",
                f"targets[{index}].pose must be six numbers [x, y, z, roll, pitch, yaw]",
            )
        if target["arm"] in goals:
            raise _ModelError("bad_argument", "each arm may appear only once in targets")
        goals[target["arm"]] = [float(v) for v in pose]
    profile_name = args.get("profile", "approach")
    if profile_name not in PROFILES:
        raise _ModelError("bad_argument", f"profile must be one of {list(PROFILES)}")
    profile = PROFILES[profile_name]
    # M2: "approach" ends in precision steps and arrives within the precision tolerance.
    slowdown = toolset.behavior.move_slowdown and profile_name == "approach"
    tolerance = PROFILES["precision"] if slowdown else profile
    if toolset.behavior.move_distance_budget:
        max_steps = args.get("max_steps")
        if max_steps is not None and (
            type(max_steps) is not int or not 1 <= max_steps <= MOVE_DISTANCE_MAX_STEPS
        ):
            raise _ModelError(
                "bad_argument",
                f"max_steps = {max_steps!r} must be an integer from 1 to "
                f"{MOVE_DISTANCE_MAX_STEPS}, or omitted",
            )
    else:
        max_steps = args.get("max_steps", MOVE_MAX_STEPS)
        if type(max_steps) is not int or not 1 <= max_steps <= MOVE_MAX_STEPS:
            raise _ModelError(
                "bad_argument",
                f"max_steps = {max_steps!r} must be an integer from 1 to {MOVE_MAX_STEPS}",
            )
    return goals, profile, tolerance, slowdown, max_steps


def _resolve_move_budget(
    toolset: Any,
    start: Any,
    goals: Mapping[str, list[float]],
    goal_rotations: Mapping[str, Any],
    departure: Mapping[str, list[float]],
    profile: Mapping[str, float],
    *,
    slowdown: bool,
    max_steps: int | None,
    remaining_steps: int | None,
) -> int:
    """Compute the control-step budget for a move, including any release departure leg."""

    if toolset.behavior.move_distance_budget:
        # M1: the budget follows the distance and the turn still to go.
        errors = _errors(toolset, start, goals, goal_rotations)
        if departure:
            back = [
                (
                    float(
                        np.linalg.norm(
                            np.subtract(departure[arm][:3], toolset._arm_pose(start, arm)[:3])
                        )
                    ),
                    0.0,
                )
                for arm in departure
            ]
            errors = {
                arm: (
                    float(np.linalg.norm(np.subtract(goals[arm][:3], departure[arm][:3]))),
                    angle,
                )
                if arm in departure
                else (distance, angle)
                for arm, (distance, angle) in errors.items()
            }
            needed = move_budget(back, PROFILES["approach"], slowdown=False)
        else:
            needed = 0
        needed += move_budget(errors.values(), profile, slowdown=slowdown)
        needed = min(needed, MOVE_DISTANCE_MAX_STEPS)
        max_steps = needed if max_steps is None else min(needed, max_steps)
    assert max_steps is not None
    return _budget(max_steps, remaining_steps)


def _execute_move_legs(
    toolset: Any,
    start: Any,
    goals: Mapping[str, list[float]],
    goal_rotations: Mapping[str, Any],
    departure: Mapping[str, list[float]],
    profile: Mapping[str, float],
    tolerance: Mapping[str, float],
    *,
    budget: int,
    deadline: float | None,
    slowdown: bool,
) -> tuple[str, int, dict[str, float]]:
    """Run the optional release-departure leg followed by the main target drive."""

    used = 0
    stop_reason = "max_steps"
    departed: dict[str, float] = {}
    if departure:
        # The back-out point only needs clearing, not precise arrival; a stop on the
        # way (something behind the hand) still goes on to the target.
        stop_reason, used = _drive(
            toolset,
            departure,
            {arm: site_rotation(pose) for arm, pose in departure.items()},
            PROFILES["approach"],
            PROFILES["approach"],
            budget=budget,
            deadline=deadline,
            reach_limit=False,
        )
        after = toolset.episode.observe()
        for arm in departure:
            departed[arm] = round(
                float(
                    np.linalg.norm(
                        np.asarray(toolset._arm_pose(after, arm)[:3])
                        - np.asarray(toolset._arm_pose(start, arm)[:3])
                    )
                ),
                3,
            )
    toolset._released -= set(goals)
    if stop_reason not in ("episode_ended", "timeout"):
        stop_reason, more = _drive(
            toolset,
            goals,
            goal_rotations,
            profile,
            tolerance,
            budget=budget - used,
            deadline=deadline,
            slowdown=slowdown,
        )
        used += more
    return stop_reason, used, departed


def _build_move_receipt(
    toolset: Any,
    final: Any,
    goals: Mapping[str, list[float]],
    goal_rotations: Mapping[str, Any],
    tolerance: Mapping[str, float],
    *,
    stop_reason: str,
    used: int,
    departed: Mapping[str, float],
) -> dict[str, Any]:
    """Assemble the per-arm arrival metrics and move action receipt."""

    errors = _errors(toolset, final, goals, goal_rotations)
    per_arm = {
        arm: {
            "pose_reached": errors[arm][0] <= tolerance["tol_m"]
            and errors[arm][1] <= tolerance["tol_rad"],
            "position_error_m": round(errors[arm][0], 4),
            "orientation_error_rad": round(errors[arm][1], 3),
        }
        for arm in goals
    }
    if stop_reason == "reached" and toolset.behavior.move_reach_limit:
        for values in per_arm.values():
            if not values["pose_reached"]:
                values.update(pose_reached=True, at_reach_limit=True)
    for arm, distance in departed.items():
        per_arm[arm]["departed_m"] = distance
    receipt = toolset._action_receipt(
        final, executed=used > 0, stop_reason=stop_reason, steps_used=used
    )
    for arm, values in per_arm.items():
        receipt["arms"][arm].update(values)
    return receipt


def execute_move(
    toolset: Any,
    request: Any,
    *,
    deadline: float | None,
    remaining_steps: int | None,
) -> ToolsetResponse:
    """Validate and execute one ``move`` call."""

    goals, profile, tolerance, slowdown, max_steps = _parse_move_args(toolset, request)
    start = toolset.episode.observe()
    goal_rotations = {arm: site_rotation(pose) for arm, pose in goals.items()}
    # v1.2.3: a just-released arm may back out first (a detour the budget includes).
    departure = (
        _departure(toolset, start, goals) if toolset.behavior.move_depart_after_release else {}
    )
    budget = _resolve_move_budget(
        toolset,
        start,
        goals,
        goal_rotations,
        departure,
        profile,
        slowdown=slowdown,
        max_steps=max_steps,
        remaining_steps=remaining_steps,
    )
    unreachable = _unreachable(toolset, goals, goal_rotations)
    if unreachable:
        arm = unreachable[0]
        message = (
            f"unreachable: no joint solution for the {arm} arm at this pose. Nothing moved. "
            "Try the other arm, a pose closer to that arm's base, or a different orientation."
        )
        return ToolsetResponse(
            request,
            toolset._action_receipt(
                start,
                executed=False,
                stop_reason="unreachable",
                steps_used=0,
                extra={"error": message, "unreachable_arms": unreachable},
            ),
            failed=True,
            cameras=toolset._action_cameras(goals),
        )
    stop_reason, used, departed = _execute_move_legs(
        toolset,
        start,
        goals,
        goal_rotations,
        departure,
        profile,
        tolerance,
        budget=budget,
        deadline=deadline,
        slowdown=slowdown,
    )
    final = toolset.episode.observe()
    receipt = _build_move_receipt(
        toolset,
        final,
        goals,
        goal_rotations,
        tolerance,
        stop_reason=stop_reason,
        used=used,
        departed=departed,
    )
    return ToolsetResponse(request, receipt, cameras=toolset._action_cameras(goals))


def _departure(
    toolset: Any, observation: Any, goals: Mapping[str, list[float]]
) -> dict[str, list[float]]:
    """v1.2.3: straight back-out poses for just-released arms whose target needs one.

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
    """v1.2.3: the robot-only reach prediction gets this arm within REACH_PLAN_TOL_M of pose."""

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


def _drive(
    toolset: Any,
    goals: Mapping[str, list[float]],
    goal_rotations: Mapping[str, Any],
    profile: Mapping[str, float],
    tolerance: Mapping[str, float],
    *,
    budget: int,
    deadline: float | None,
    slowdown: bool = False,
    reach_limit: bool = True,
) -> tuple[str, int]:
    """Step every arm in ``goals`` toward its pose; the others hold. (stop_reason, steps)."""

    hold = _hold_targets(toolset.episode.observe())
    used = 0
    stop_reason = "max_steps"
    best: dict[str, tuple[float, float]] = {}
    last_progress = 0
    while True:
        observation = toolset.episode.observe()
        errors = _errors(toolset, observation, goals, goal_rotations)
        if all(p <= tolerance["tol_m"] and r <= tolerance["tol_rad"] for p, r in errors.values()):
            stop_reason = "reached"
            break
        improved = False
        for arm, (p, r) in errors.items():
            bp, br = best.get(arm, (math.inf, math.inf))
            if p < bp - STALL_PROGRESS_M or r < br - STALL_PROGRESS_RAD:
                improved = True
            best[arm] = (min(p, bp), min(r, br))
        if improved:
            last_progress = used
        elif used - last_progress >= STALL_WINDOW:
            stop_reason = "stalled"
            if (
                reach_limit
                and toolset.behavior.move_reach_limit
                and all(
                    p <= _reach_limit(toolset, arm) and r <= tolerance["tol_rad"]
                    for arm, (p, r) in errors.items()
                )
            ):
                # v1.2.2: as close as the arm gets here, nothing in the way.
                stop_reason = "reached"
            break
        if used >= budget:
            stop_reason = "max_steps"
            break
        step_targets = dict(hold)
        for arm in goals:
            step_targets[arm] = _interpolate(
                toolset,
                observation,
                arm,
                goals[arm],
                goal_rotations[arm],
                profile,
                slowdown=slowdown,
            )
        try:
            transition = _send(toolset, step_targets, deadline=deadline)
        except _EpisodeEnded:
            stop_reason = "episode_ended"
            break
        if transition is None:
            stop_reason = "timeout"
            break
        used += int(transition.simulator_steps_executed)
        if transition.done:
            stop_reason = "episode_ended"
            break
    return stop_reason, used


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
    """v1.2.2: how close this arm is predicted to get to the current move target."""

    return max(REACH_PLAN_TOL_M, toolset._reach_residual.get(arm, 0.0) + STALL_PROGRESS_M)


def _arms_argument(request: Any) -> list[str]:
    arms = request.arguments.get("arms")
    if (
        not isinstance(arms, list)
        or not 1 <= len(arms) <= 2
        or any(arm not in ARMS for arm in arms)
        or len(set(arms)) != len(arms)
    ):
        raise _ModelError("bad_argument", "arms must list left and/or right once each")
    return arms


def _gripper_steps(request: Any) -> int:
    steps = request.arguments.get("steps", GRIPPER_DEFAULT_STEPS)
    if type(steps) is not int or not 1 <= steps <= GRIPPER_MAX_STEPS:
        raise _ModelError(
            "bad_argument",
            f"steps = {steps!r} must be an integer from 1 to {GRIPPER_MAX_STEPS}",
        )
    return steps


def _hold_steps(
    toolset: Any,
    requested: int,
    remaining_steps: int | None,
    *,
    deadline: float | None,
    settle: Mapping[str, float | None] | None = None,
    min_steps: int | None = None,
    steady: int = 1,
) -> tuple[int, str]:
    """Hold both arms still for ``requested`` steps, or fewer if the episode ends.

    ``settle`` (G1) maps arms to a target opening in metres (or None): the hold then
    also ends, as "settled", once after at least GRIPPER_MIN_STEPS steps every listed
    arm's opening changed by at most GRIPPER_SETTLED_M in the last step or is that
    close to its target.
    """

    steps = _budget(requested, remaining_steps)
    start = toolset.episode.observe()
    hold = _hold_targets(start)
    last = None if settle is None else {arm: toolset._opening(start, arm) for arm in settle}
    least = GRIPPER_MIN_STEPS if min_steps is None else min_steps
    calm = 0  # consecutive steps that met the settle condition
    used, stop_reason = 0, "completed"
    while used < steps:
        try:
            transition = _send(toolset, hold, deadline=deadline)
        except _EpisodeEnded:
            stop_reason = "episode_ended"
            break
        if transition is None:
            stop_reason = "timeout"
            break
        used += int(transition.simulator_steps_executed)
        if transition.done:
            stop_reason = "episode_ended"
            break
        if settle is not None:
            now = toolset.episode.observe()
            openings = {arm: toolset._opening(now, arm) for arm in settle}
            calm = (
                calm + 1
                if all(
                    abs(openings[arm] - last[arm]) <= GRIPPER_SETTLED_M
                    or (target is not None and abs(openings[arm] - target) <= GRIPPER_SETTLED_M)
                    for arm, target in settle.items()
                )
                else 0
            )
            if used >= least and calm >= steady:
                stop_reason = "settled"
                break
            last = openings
    if stop_reason == "completed" and steps < requested:
        # The episode had fewer steps left than requested and they are now used up.
        stop_reason = "episode_ended"
    return used, stop_reason


def _partial_opening_supported(toolset: Any) -> bool:
    """Whether this episode's robot interface takes a numeric gripper opening."""

    read = getattr(toolset.episode, "gripper_command_specs", None)
    if not callable(read):
        return False
    try:
        return bool(read())
    except ValueError:  # the adapter declares no numeric gripper channel
        return False


def execute_grasp(
    toolset: Any,
    request: Any,
    *,
    deadline: float | None,
    remaining_steps: int | None,
) -> ToolsetResponse:
    """Validate and execute one ``grasp`` call."""

    arms = _arms_argument(request)
    steps = _gripper_steps(request)
    for arm in arms:
        toolset._closed[arm] = True
        toolset._partial.pop(arm, None)
        toolset._released.discard(arm)
    settle = dict.fromkeys(arms) if toolset.behavior.gripper_settle else None
    used, stop_reason = _hold_steps(
        toolset,
        steps,
        remaining_steps,
        deadline=deadline,
        settle=settle,
        steady=2 if toolset.behavior.grasp_two_steady else 1,
    )
    observation = toolset.episode.observe()
    receipt = toolset._action_receipt(
        observation, executed=used > 0, stop_reason=stop_reason, steps_used=used
    )
    for arm in arms:
        receipt["arms"][arm]["contact"] = toolset._opening(observation, arm) > CONTACT_MIN_OPENING_M
    return ToolsetResponse(request, receipt, cameras=toolset._action_cameras(arms))


def execute_release(
    toolset: Any,
    request: Any,
    *,
    deadline: float | None,
    remaining_steps: int | None,
) -> ToolsetResponse:
    """Validate and execute one ``release`` call."""

    arms = _arms_argument(request)
    steps = _gripper_steps(request)
    opening = request.arguments.get("opening_m")
    if opening is not None:
        if (
            isinstance(opening, bool)
            or not isinstance(opening, (int, float))
            or not math.isfinite(opening)
            or not 0 <= opening <= GRIPPER_MAX_OPENING_M
        ):
            raise _ModelError(
                "bad_argument",
                f"opening_m = {opening!r} must be from 0 to {_fmt(GRIPPER_MAX_OPENING_M)}",
            )
        if not _partial_opening_supported(toolset):
            raise _ModelError(
                "bad_argument",
                "opening_m is not available in this episode: the gripper can only open "
                "fully or close. Nothing moved. Omit opening_m to open fully.",
            )
    for arm in arms:
        toolset._closed[arm] = False
        toolset._released.add(arm)
        if opening is None:
            toolset._partial.pop(arm, None)
        else:
            toolset._partial[arm] = float(opening) / GRIPPER_MAX_OPENING_M
    settle = None
    if toolset.behavior.gripper_settle:
        target = GRIPPER_MAX_OPENING_M if opening is None else float(opening)
        settle = dict.fromkeys(arms, target)
    used, stop_reason = _hold_steps(
        toolset,
        steps,
        remaining_steps,
        deadline=deadline,
        settle=settle,
        min_steps=RELEASE_MIN_STEPS if toolset.behavior.release_fall_wait else None,
    )
    observation = toolset.episode.observe()
    receipt = toolset._action_receipt(
        observation, executed=used > 0, stop_reason=stop_reason, steps_used=used
    )
    return ToolsetResponse(request, receipt, cameras=toolset._action_cameras(arms))


def execute_wait(
    toolset: Any,
    request: Any,
    *,
    deadline: float | None,
    remaining_steps: int | None,
) -> ToolsetResponse:
    """Validate and execute one ``wait`` call."""

    steps = request.arguments.get("steps")
    if type(steps) is not int or not 1 <= steps <= WAIT_MAX_STEPS:
        raise _ModelError(
            "bad_argument", f"steps = {steps!r} must be an integer from 1 to {WAIT_MAX_STEPS}"
        )
    used, stop_reason = _hold_steps(toolset, steps, remaining_steps, deadline=deadline)
    return ToolsetResponse(
        request,
        {"executed": used > 0, "stop_reason": stop_reason, "steps_used": used},
        cameras=["head"],
    )
