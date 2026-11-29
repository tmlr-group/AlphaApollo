"""Control-step dispatch, hold-step settling, gripper actuation, and wait execution."""

# ruff: noqa: E501 - model-facing error messages keep reviewed wording.
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    ARMS,
    CONTACT_MIN_OPENING_M,
    GRIPPER_DEFAULT_STEPS,
    GRIPPER_MAX_OPENING_M,
    GRIPPER_MAX_STEPS,
    GRIPPER_MIN_STEPS,
    GRIPPER_SETTLED_M,
    RELEASE_MIN_STEPS,
    WAIT_MAX_STEPS,
    _fmt,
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
