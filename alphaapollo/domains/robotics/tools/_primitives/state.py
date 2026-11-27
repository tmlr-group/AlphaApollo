# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Proprioception guards, gripper-intent preconditions, and action assembly."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from alphaapollo.domains.robotics.runtime import (
    PublicRobotArmState,
    PublicRobotObservation,
    PublicRobotProprioception,
    RobotAction,
    RobotEpisode,
)
from alphaapollo.domains.robotics.runtime.pose import quaternion
from alphaapollo.domains.robotics.tools._primitives.kinematics import yaw_from_quat
from alphaapollo.domains.robotics.tools._primitives.specs import SET_GRIPPER_SPEC
from alphaapollo.domains.robotics.tools._shared import ToolArgumentError, last_gripper_command
from alphaapollo.tool_execution.tools.base import ToolRequest


class PrimitiveFault(RuntimeError):
    """A primitive could not run against this backend's observation contract."""


class GripperCommandRequired(ToolArgumentError):
    """Public parameter names only; no measured state or private exception detail."""

    def __init__(self, parameters: tuple[str, ...]) -> None:
        self.parameters = parameters
        super().__init__("gripper command is unknown; specify " + ", ".join(parameters))


def read_gripper_commands(episode: RobotEpisode) -> Mapping[str, Any]:
    read = getattr(episode, "gripper_commands", None)
    commands = read() if callable(read) else {}
    return commands if isinstance(commands, Mapping) else {}


def last_grip_command(episode: RobotEpisode, named_arm: str | None) -> bool | None:
    if named_arm is None:
        return last_gripper_command(episode)
    value = read_gripper_commands(episode).get(named_arm)
    return value if type(value) is bool else None


def grip_change_required(
    episode: RobotEpisode,
    request: ToolRequest,
    *,
    named_arm: str | None,
    other_targets: Mapping[str, Mapping[str, Any]],
) -> bool:
    explicit = request.arguments.get("hold_gripper_closed")
    if explicit is not None and last_grip_command(episode, named_arm) is not explicit:
        return True
    if named_arm is not None:
        known = read_gripper_commands(episode)
        return any(
            known.get(name) is not target["gripper_closed"]
            for name, target in other_targets.items()
        )
    return False


def prepare_named_arms(
    episode: RobotEpisode,
    request: ToolRequest,
    observation: PublicRobotObservation,
    *,
    grounded: bool,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Validate named-arm preconditions and return (selected_arm, held_other_targets)."""
    selected_arm = request.arguments["arm"]
    known = read_gripper_commands(episode)
    overrides = request.arguments.get("other_grippers_closed", {})
    other_names = set(observation.arms) - {selected_arm}
    if "other_gripper_closed" in request.arguments:
        if len(other_names) != 1 or "other_grippers_closed" in request.arguments:
            raise ToolArgumentError("use one gripper override form for the opposite arm")
        overrides = dict.fromkeys(other_names, request.arguments["other_gripper_closed"])
    if set(overrides) - other_names:
        raise ToolArgumentError("other_grippers_closed must name only non-selected arms")
    if any(state.end_effector_frame != "environment_origin" for state in observation.arms.values()):
        raise PrimitiveFault("named-arm primitives require environment_origin poses")
    missing: list[str] = []
    if (
        request.tool_id != SET_GRIPPER_SPEC.tool_id
        and "hold_gripper_closed" not in request.arguments
        and type(known.get(selected_arm)) is not bool
    ):
        missing.append("hold_gripper_closed")
    if any(type(overrides.get(name, known.get(name))) is not bool for name in other_names):
        missing.append(
            "other_gripper_closed"
            if grounded and len(other_names) == 1
            else "other_grippers_closed"
        )
    if missing:
        raise GripperCommandRequired(tuple(missing))
    other_targets: dict[str, dict[str, Any]] = {}
    for name, state in observation.arms.items():
        if name == selected_arm:
            continue
        grip = overrides.get(name, known.get(name))
        if type(grip) is not bool:
            raise ToolArgumentError(
                f"gripper command for {name!r} is unknown; specify "
                + (
                    "other_gripper_closed"
                    if grounded and len(other_names) == 1
                    else "other_grippers_closed"
                )
            )
        other_targets[name] = {
            "position": list(state.end_effector_position_m),
            "quaternion_xyzw": list(state.end_effector_quaternion_xyzw),
            "gripper_closed": grip,
        }
    return selected_arm, other_targets


def resolve_grip_command(
    episode: RobotEpisode,
    request: ToolRequest,
    *,
    named_arm: str | None,
) -> float:
    if "hold_gripper_closed" in request.arguments:
        closed = request.arguments["hold_gripper_closed"]
        if type(closed) is not bool:
            raise PrimitiveFault("hold_gripper_closed must be a boolean")
    else:
        closed = last_grip_command(episode, named_arm)
        if type(closed) is not bool:
            raise GripperCommandRequired(("hold_gripper_closed",))
    return 1.0 if closed else -1.0


def read_proprio(
    episode: RobotEpisode,
    named_arm: str | None,
) -> PublicRobotProprioception | PublicRobotArmState:
    observation = episode.observe()
    if named_arm is not None:
        source = observation.arms.get(named_arm)
        if source is None or source.end_effector_frame != "environment_origin":
            raise PrimitiveFault("selected arm lost its environment_origin pose")
        return source
    if observation.arms:
        raise PrimitiveFault("primitives require a single arm; use control_arm with named targets")
    source = observation.proprioception
    if source is None or source.end_effector_position_m is None:
        raise PrimitiveFault(
            "this episode does not expose end-effector position proprioception; "
            "primitives require a measured single-arm pose"
        )
    if source.end_effector_frame != "world":
        raise PrimitiveFault("primitives require world-frame end-effector proprioception")
    return source


def read_eef_quat(episode: RobotEpisode, named_arm: str | None) -> list[float]:
    return quaternion(read_proprio(episode, named_arm).end_effector_quaternion_xyzw).tolist()


def read_eef_pos(episode: RobotEpisode, named_arm: str | None) -> tuple[float, float, float]:
    pos = read_proprio(episode, named_arm).end_effector_position_m
    assert pos is not None
    return (float(pos[0]), float(pos[1]), float(pos[2]))


def read_eef_yaw(episode: RobotEpisode, named_arm: str | None) -> float:
    quat = read_proprio(episode, named_arm).end_effector_quaternion_xyzw
    if not isinstance(quat, Sequence) or len(quat) != 4:
        raise PrimitiveFault("this episode does not expose end-effector quaternion")
    return yaw_from_quat(quat)


def build_primitive_action(
    tool_id: str,
    values: Sequence[float],
    *,
    semantic_pose: bool,
    named_arm: str | None,
    other_targets: Mapping[str, Mapping[str, Any]],
    position: Sequence[float] | None,
    orientation: Sequence[float] | None,
    read_pose: Callable[[], tuple[tuple[float, float, float], list[float]]],
) -> RobotAction:
    """Build either a native continuous action or a semantic EEF pose action."""
    action = RobotAction(
        kind="continuous",
        arguments={"values": [float(v) for v in values]},
        provenance={"provider": "primitive", "primitive": tool_id},
    )
    if not semantic_pose:
        return action
    if position is None or orientation is None:
        position, orientation = read_pose()
    action = RobotAction(
        kind="eef_pose",
        arguments={
            "position": list(position),
            "quaternion_xyzw": list(orientation),
            "gripper_closed": values[-1] > 0,
        },
        provenance=action.provenance,
    )
    if named_arm is not None:
        action = RobotAction(
            kind="eef_pose",
            arguments={
                "targets": {
                    **other_targets,
                    named_arm: action.to_dict()["arguments"],
                }
            },
            provenance={**action.provenance, "arm": named_arm},
        )
    return action
