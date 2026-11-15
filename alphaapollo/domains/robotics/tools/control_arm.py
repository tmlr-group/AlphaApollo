"""Model-selected EEF targets; each native step belongs to the public Episode."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from alphacore.environments.robotics.schemas import RobotActionRequirements

from alphaapollo.domains.robotics.runtime import RobotAction, RobotEpisode, is_robot_episode
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.pose import rotate_quaternion, rotation_error, vector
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


CONTROL_ARM_SPEC = ToolSpec(
    tool_id="control_arm",
    description=(
        "Control one or both measured end effectors in free space. Supply absolute XYZ "
        "(metres in the observation frame), unit quaternion xyzw and explicit grip for "
        "each arm. Copy episode_steps_used to reject stale targets. For named arms, "
        "targets must include EVERY arm; both move in the same native step. "
        "Choose mode=until_reached for a full pose: steps is a cap of 1–200, each "
        "command is bounded, and feedback reports measured pose error, arrival, stall "
        "or budget stop. Arrival tolerances are 1 cm and 0.05 rad for every arm. "
        "Default mode=duration holds a nearby target (within 0.05 m and 0.35 rad) "
        "for 1–10 steps. Neither mode provides collision avoidance or verifies a grasp."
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
            "steps": {"type": "integer", "minimum": 1, "maximum": 200},
            "mode": {"type": "string", "enum": ["duration", "until_reached"]},
            "episode_steps_used": {"type": "integer", "minimum": 0},
            "reason": {"type": "string", "description": "Non-empty explanation of this action."},
        },
        required=(*_TARGET_FIELDS, *_COMMON_FIELDS),
    ),
    source="AlphaApollo robot arm control",
)


def control_arm_spec(arm_names: tuple[str, ...]) -> ToolSpec:
    """Specialize the existing tool schema for the backend's measured arms."""
    if not arm_names or len(set(arm_names)) != len(arm_names):
        raise ValueError("arm_names must be nonempty and unique")
    common = {
        key: CONTROL_ARM_SPEC.parameters["properties"][key] for key in (*_COMMON_FIELDS, "mode")
    }
    return ToolSpec(
        tool_id=CONTROL_ARM_SPEC.tool_id,
        description=CONTROL_ARM_SPEC.description,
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
        source=CONTROL_ARM_SPEC.source,
    )


def _pose_step(args, observation):
    """Resolve a bounded next command and the remaining error for each measured arm."""
    dual = "targets" in args
    targets = args["targets"] if dual else {"primary": args}
    states = observation.arms if dual else {"primary": observation.proprioception}
    commands, errors = {}, {}
    for name, target in targets.items():
        state = states[name]
        position = vector(state.end_effector_position_m, 3, "measured position")
        delta = vector(target["position"], 3, "position") - position
        rotation = rotation_error(target["quaternion_xyzw"], state.end_effector_quaternion_xyzw)
        distance, angle = float(np.linalg.norm(delta)), float(np.linalg.norm(rotation))
        errors[name] = {"position_error_m": distance, "orientation_error_rad": angle}
        commands[name] = {
            "position": (position + delta * min(1.0, 0.03 / max(distance, 1e-12))).tolist(),
            "quaternion_xyzw": rotate_quaternion(
                state.end_effector_quaternion_xyzw, rotation * min(1.0, 0.125 / max(angle, 1e-12))
            ),
            "gripper_closed": target["gripper_closed"],
        }
    error = max(
        max(e["position_error_m"] / 0.01, e["orientation_error_rad"] / 0.05)
        for e in errors.values()
    )
    return ({"targets": commands} if dual else commands["primary"]), errors, error


_HOLD_POSITION_M = 0.005
_HOLD_ROTATION_RAD = 0.05
_HOLD_NOTE_AFTER = 3


@dataclass
class DirectPoseTool:
    episode: RobotEpisode
    _holds: int = field(default=0, init=False, repr=False)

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
                if set(args) - {"mode"} != expected:
                    raise ValueError("control_arm requires exactly its declared arguments")
                mode = args.get("mode", "duration")
                if mode not in ("duration", "until_reached"):
                    raise ValueError("unknown control_arm mode")
                servo = mode == "until_reached"
                cap = 200 if servo else 10
                if type(args["steps"]) is not int or not 1 <= args["steps"] <= cap:
                    raise ValueError(f"steps must be an integer from 1 to {cap}")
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
                # A duration command whose targets are the current poses holds still.
                still = not servo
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
                    if not servo and (
                        np.linalg.norm(delta) > 0.05 + 1e-9
                        or np.linalg.norm(rotation) > 0.35 + 1e-9
                    ):
                        raise ValueError("target exceeds the 0.05 m / 0.35 rad per-call bounds")
                    still = still and (
                        np.linalg.norm(delta) <= _HOLD_POSITION_M
                        and np.linalg.norm(rotation) <= _HOLD_ROTATION_RAD
                    )
            except (ValueError, TypeError, KeyError) as exc:
                raise ToolArgumentError(str(exc)) from exc
            limit = context.effective_max_steps(args["steps"])
            if limit is None or limit < 1:
                raise TimeoutError("no native-step budget remains")
            timeout = context.effective_timeout_s()
            deadline = None if timeout is None else time.monotonic() + timeout
            stop_reason = "command_completed" if limit == args["steps"] else "step_limit"
            receipt = {}
            if servo:
                stop_reason = "step_limit"
                action_arguments, errors, best_error = _pose_step(args, observation)
                last_progress = 0
            while used < limit:
                if deadline is not None and time.monotonic() >= deadline:
                    if used == 0:
                        raise TimeoutError("control_arm timed out before execution")
                    stop_reason = "timeout"
                    break
                in_flight = True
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
                if transition.simulator_steps_executed != 1:
                    raise RuntimeError("control_arm requires exactly one native step per execute")
                used += 1
                in_flight = False
                if servo:
                    action_arguments, errors, error = _pose_step(args, transition.observation)
                    receipt = {"pose_errors": errors, "reached": error <= 1.0}
                if transition.done:
                    stop_reason = "episode_terminal"
                    break
                if servo:
                    if error <= 1.0:
                        stop_reason = "target_reached"
                        break
                    if error < best_error - 0.05:
                        best_error, last_progress = error, used
                    elif used - last_progress >= 20:
                        stop_reason = "stalled"
                        break
            self._holds = self._holds + 1 if still and stop_reason != "episode_terminal" else 0
            if self._holds >= _HOLD_NOTE_AFTER:
                receipt["repeated_hold"] = (
                    f"{self._holds} holds in a row while the episode continues. The environment "
                    "ends the episode as soon as the task is achieved, so it is not achieved yet "
                    "and holding will not change that. Measure again and fix what is not exactly "
                    "as the task requires."
                )
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(
                    {
                        "simulator_steps_executed": used,
                        "episode_steps_used": self.episode.status().episode_steps_used,
                        "stop_reason": stop_reason,
                        "command_completed": receipt.get("reached", used == args["steps"]),
                        **receipt,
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
