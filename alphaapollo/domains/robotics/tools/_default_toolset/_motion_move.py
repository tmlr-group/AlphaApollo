"""Arm move validation, budgeting, multi-leg drive loop, and arrival receipt assembly."""

# ruff: noqa: E501 - model-facing error messages keep reviewed wording.
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from alphaapollo.domains.robotics.tools._default_toolset._motion_gripper import (
    _budget,
    _hold_targets,
    _send,
)
from alphaapollo.domains.robotics.tools._default_toolset._motion_kinematics import (
    _departure,
    _errors,
    _interpolate,
    _reach_limit,
    _unreachable,
)
from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    ARMS,
    MOVE_DISTANCE_MAX_STEPS,
    MOVE_MAX_STEPS,
    PROFILES,
    STALL_PROGRESS_M,
    STALL_PROGRESS_RAD,
    STALL_WINDOW,
)
from alphaapollo.domains.robotics.tools._default_toolset.geometry import (
    move_budget,
    site_rotation,
)
from alphaapollo.domains.robotics.tools._default_toolset.specs import (
    ToolsetResponse,
    _EpisodeEnded,
    _ModelError,
)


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


def _update_stall_progress(
    errors: Mapping[str, tuple[float, float]],
    best: dict[str, tuple[float, float]],
) -> bool:
    improved = False
    for arm, (p, r) in errors.items():
        bp, br = best.get(arm, (math.inf, math.inf))
        if p < bp - STALL_PROGRESS_M or r < br - STALL_PROGRESS_RAD:
            improved = True
        best[arm] = (min(p, bp), min(r, br))
    return improved


def _stalled_stop_reason(
    toolset: Any,
    errors: Mapping[str, tuple[float, float]],
    tolerance: Mapping[str, float],
    *,
    reach_limit: bool,
) -> str:
    if (
        reach_limit
        and toolset.behavior.move_reach_limit
        and all(
            p <= _reach_limit(toolset, arm) and r <= tolerance["tol_rad"]
            for arm, (p, r) in errors.items()
        )
    ):
        # As close as the arm gets here, nothing in the way.
        return "reached"
    return "stalled"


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
        if _update_stall_progress(errors, best):
            last_progress = used
        elif used - last_progress >= STALL_WINDOW:
            stop_reason = _stalled_stop_reason(toolset, errors, tolerance, reach_limit=reach_limit)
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
    # A just-released arm may back out first (a detour the budget includes).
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
