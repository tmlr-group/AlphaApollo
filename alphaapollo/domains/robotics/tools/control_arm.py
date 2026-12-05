"""Model-selected EEF targets; each native step belongs to the public Episode."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from alphacore.environments.robotics.schemas import RobotActionRequirements

from alphaapollo.domains.robotics.runtime import RobotAction, RobotEpisode, is_robot_episode
from alphaapollo.domains.robotics.runtime.episode import ActionDispatchExpired
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.pose import rotation_error, vector
from alphaapollo.domains.robotics.tools._shared import (
    ToolArgumentError,
    object_schema,
    runtime_failure,
)
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)

_TARGET_FIELDS = ("position", "quaternion_xyzw", "gripper_closed")
_COMMON_FIELDS = ("steps", "episode_steps_used", "reason")
_TARGET_SCHEMA = object_schema(
    {
        "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "quaternion_xyzw": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 4,
        },
        "gripper_closed": {"type": "boolean"},
    },
    required=_TARGET_FIELDS,
)

EEF_POSE_WORLD_ACTION = "eef_pose.world_m.quaternion_xyzw.gripper_closed_bool.v1"

CONTROL_ARM_ACTION_REQUIREMENTS = RobotActionRequirements(
    source="control_arm",
    semantic_actions=frozenset({EEF_POSE_WORLD_ACTION}),
)


@dataclass(frozen=True)
class ControlArmLimits:
    """Per-call bounds of ``control_arm``.

    The defaults suit simulators whose native step is one short control tick. A run
    widens them with ``driver.options.control_arm_limits`` where one native step
    covers more, as in a simulator that executes a whole straight move per step.
    """

    max_steps: int = 10
    max_distance_m: float = 0.05
    max_rotation_rad: float = 0.35

    def __post_init__(self) -> None:
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        for name in ("max_distance_m", "max_rotation_rad"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < float("inf"):
                raise ValueError(f"{name} must be a positive number")


DEFAULT_CONTROL_ARM_LIMITS = ControlArmLimits()


def _single_arm_spec(limits: ControlArmLimits) -> ToolSpec:
    return ToolSpec(
        tool_id="control_arm",
        description=(
            "Control the robot in the latest observation's EEF frame. "
            "Supply an absolute XYZ target (meters), absolute unit quaternion in xyzw order, "
            f"gripper command, and 1–{limits.max_steps} native steps. "
            f"Targets must be within {limits.max_distance_m:g} m and "
            f"{limits.max_rotation_rad:g} rad of the current EEF pose. "
            "The environment backend converts the target to native control each step; "
            "reaching the target is not guaranteed. "
            "command_completed reports duration completion, not target arrival; stop_reason "
            "distinguishes completion, step limits, timeout and episode termination. "
            "Copy episode_steps_used from the latest observation to prevent stale actions."
            " For observations with named arms, instead supply targets mapping EVERY observed "
            "arm name to position/quaternion_xyzw/gripper_closed; both arms move in the same "
            "native step. Never mix targets with the single-arm fields."
        ),
        parameters=object_schema(
            {
                "position": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "quaternion_xyzw": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "gripper_closed": {"type": "boolean"},
                "steps": {"type": "integer", "minimum": 1, "maximum": limits.max_steps},
                "episode_steps_used": {"type": "integer", "minimum": 0},
                "reason": {
                    "type": "string",
                    "description": "Non-empty explanation of this action.",
                },
            },
            required=(*_TARGET_FIELDS, *_COMMON_FIELDS),
        ),
        source="AlphaApollo robot arm control",
    )


CONTROL_ARM_SPEC = _single_arm_spec(DEFAULT_CONTROL_ARM_LIMITS)


def control_arm_spec(
    arm_names: tuple[str, ...] = (), limits: ControlArmLimits = DEFAULT_CONTROL_ARM_LIMITS
) -> ToolSpec:
    """Specialize the tool schema for the run's limits and the backend's measured arms."""
    base = _single_arm_spec(limits)
    if not arm_names:
        return base
    if len(set(arm_names)) != len(arm_names):
        raise ValueError("arm_names must be unique")
    common = {key: base.parameters["properties"][key] for key in _COMMON_FIELDS}
    return ToolSpec(
        tool_id=base.tool_id,
        description=base.description,
        parameters=object_schema(
            {
                **common,
                "targets": object_schema(
                    {name: _TARGET_SCHEMA for name in arm_names},
                    required=arm_names,
                ),
            },
            required=(*_COMMON_FIELDS, "targets"),
        ),
        source=base.source,
    )


@dataclass
class DirectPoseTool:
    episode: RobotEpisode
    limits: ControlArmLimits = field(default=DEFAULT_CONTROL_ARM_LIMITS)

    def __post_init__(self) -> None:
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        used = 0
        in_flight = False
        try:
            if request.tool_id != CONTROL_ARM_SPEC.tool_id:
                raise ToolArgumentError("DirectPoseTool only executes control_arm")
            args = request.arguments
            initial = self.episode.status()
            if initial.done:
                raise ToolArgumentError("the episode is already terminal")
            try:
                dual = "targets" in args
                expected = set(_COMMON_FIELDS) | ({"targets"} if dual else set(_TARGET_FIELDS))
                if set(args) != expected:
                    raise ValueError("control_arm requires exactly its declared arguments")
                limits = self.limits
                if type(args["steps"]) is not int or not 1 <= args["steps"] <= limits.max_steps:
                    raise ValueError(f"steps must be an integer from 1 to {limits.max_steps}")
                if (
                    type(args["episode_steps_used"]) is not int
                    or args["episode_steps_used"] != initial.episode_steps_used
                ):
                    raise ValueError("stale episode_steps_used; inspect the latest observation")
                if not isinstance(args["reason"], str) or not args["reason"].strip():
                    raise ValueError("reason must be non-empty")
                observation = self.episode.observe()
                if dual:
                    targets = args["targets"]
                    if (
                        not isinstance(targets, Mapping)
                        or not observation.arms
                        or set(targets) != set(observation.arms)
                    ):
                        raise ValueError("targets must name every observed arm exactly once")
                    pairs = [(targets[name], state) for name, state in observation.arms.items()]
                    action_arguments = {"targets": targets}
                else:
                    if observation.arms:
                        raise ValueError("named-arm observations require explicit targets")
                    pairs = [(args, observation.proprioception)]
                    action_arguments = {key: args[key] for key in _TARGET_FIELDS}
                for target, proprio in pairs:
                    if proprio is None:
                        raise ValueError("control_arm requires EEF proprioception")
                    if dual and (
                        not isinstance(target, Mapping) or set(target) != set(_TARGET_FIELDS)
                    ):
                        raise ValueError(
                            "each arm target requires exactly position, "
                            "quaternion_xyzw and gripper_closed"
                        )
                    if not isinstance(target["gripper_closed"], bool):
                        raise ValueError("gripper_closed must be a boolean")
                    position = vector(target["position"], 3, "position")
                    delta = position - vector(
                        proprio.end_effector_position_m, 3, "current_position"
                    )
                    rotation = rotation_error(
                        target["quaternion_xyzw"], proprio.end_effector_quaternion_xyzw
                    )
                    if (
                        np.linalg.norm(delta) > limits.max_distance_m + 1e-9
                        or np.linalg.norm(rotation) > limits.max_rotation_rad + 1e-9
                    ):
                        raise ValueError(
                            f"target exceeds the {limits.max_distance_m:g} m / "
                            f"{limits.max_rotation_rad:g} rad per-call bounds"
                        )
            except (ValueError, TypeError, KeyError) as exc:
                raise ToolArgumentError(str(exc)) from exc
            limit = context.effective_max_steps(args["steps"])
            if limit is None or limit < 1:
                raise TimeoutError("no native-step budget remains")
            timeout = context.effective_timeout_s()
            deadline = None if timeout is None else time.monotonic() + timeout
            stop_reason = "command_completed" if limit == args["steps"] else "step_limit"
            while used < limit:
                if deadline is not None and time.monotonic() >= deadline:
                    if used == 0:
                        raise TimeoutError("control_arm timed out before execution")
                    stop_reason = "timeout"
                    break
                in_flight = True
                try:
                    transition = self.episode.execute(
                        RobotAction(
                            kind="eef_pose",
                            arguments=action_arguments,
                            provenance={
                                "provider": "direct_eef",
                                "tool": "control_arm",
                                "reason": args["reason"],
                            },
                        )
                    )
                except ActionDispatchExpired:
                    # Refused before dispatch (the Episode closed): nothing moved.
                    in_flight = False
                    if used == 0:
                        raise
                    stop_reason = "timeout"
                    break
                if transition.simulator_steps_executed != 1:
                    raise RuntimeError("control_arm requires exactly one native step per execute")
                used += 1
                in_flight = False
                if transition.done:
                    stop_reason = "episode_terminal"
                    break
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(
                    {
                        "simulator_steps_executed": used,
                        "episode_steps_used": self.episode.status().episode_steps_used,
                        "stop_reason": stop_reason,
                        "command_completed": used == args["steps"],
                    }
                ),
            )
        except Exception as exc:
            return runtime_failure(
                request,
                exc,
                executed={}
                if in_flight
                else {
                    "simulator_steps_executed": used,
                },
                progress_uncertain=in_flight,
            )

    def close(self) -> None:
        """The environment owns the Episode."""
