"""Experimental measured-pose act; explicitly grant it to opt in.

Pose targets name their control point and frame. This controller reuses the
primitive small-step loop; it does not certify collision clearance or grasp
retention. Scene references are resolved by a server-owned admission authority.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np
from alphacore.environments.robotics.protocol import require_action_capabilities
from alphacore.environments.robotics.schemas import RobotActionRequirements

from alphaapollo.domains.robotics.runtime import RobotAction, read_robot_action_capabilities
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.grasp_geometry import read_grasp_geometry
from alphaapollo.domains.robotics.runtime.gripper_commands import (
    NUMERIC_GRIPPER_COMMAND_ACTION,
    NUMERIC_GRIPPER_EEF_ACTION,
    NUMERIC_GRIPPER_EEF_KIND,
    GripperCommandResolver,
    GripperCommandUnavailable,
    gripper_channels,
    gripper_command_receipt,
)
from alphaapollo.domains.robotics.runtime.pose import (
    local_to_world,
    quaternion,
    rotation_error,
    vector,
)
from alphaapollo.domains.robotics.tools._shared import object_schema, thaw_json
from alphaapollo.domains.robotics.tools.control_arm import EEF_POSE_WORLD_ACTION
from alphaapollo.domains.robotics.tools.primitives import (
    NAMED_ARM_REQUIREMENTS,
    PRIMITIVE_ACTION_LAYOUT,
    PRIMITIVE_ACTION_REQUIREMENTS,
    PrimitiveTools,
)
from alphaapollo.tool_execution.tools.base import ToolError, ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.registry import ToolCatalog

_VECTOR = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
_TARGET = object_schema(
    {
        "mode": {"type": "string", "enum": ["absolute", "relative", "reference"]},
        "position_m": _VECTOR,
        "offset_m": _VECTOR,
        "ref_id": {"type": "string"},
        "quaternion_xyzw": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {"type": "number"},
        },
    },
    required=("mode",),
)
ACT_SPEC = ToolSpec(
    tool_id="act",
    source="Experimental capability-qualified measured-pose controller",
    description=(
        "Move a declared control point through bounded pose waypoints in the measured frame. "
        "Absolute uses position_m; relative uses offset_m from the preceding target (first: "
        "measured pose); reference uses a server-issued ref_id plus offset_m. Quaternion is "
        "absolute in that frame, omitted to retain orientation. check_only validates input "
        "and prerequisites with zero actions; it does not certify reachability or collision "
        "clearance. Explicit gripper commands are required when command intent is unknown."
    ),
    parameters=object_schema(
        {
            "arm": {"type": "string"},
            "frame": {"type": "string"},
            "control_point": {"type": "string", "enum": ["eef_link", "grasp_control_point"]},
            "waypoints": {"type": "array", "minItems": 1, "maxItems": 16, "items": _TARGET},
            "check_only": {"type": "boolean"},
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 400},
            "tolerance_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.1},
            "tolerance_rad": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
            "hold_gripper_closed": {"type": "boolean"},
            "other_grippers_closed": {"type": "object", "additionalProperties": True},
        },
        required=("frame", "control_point", "waypoints", "max_steps"),
    ),
)
_CATALOG = ToolCatalog((ACT_SPEC,))
_GRIPPER_COMMAND = object_schema(
    {
        "mode": {
            "type": "string",
            "enum": ["hold_command", "opening_fraction", "width_m", "binary_closed"],
        },
        "opening_fraction": {"type": "number", "minimum": 0, "maximum": 1},
        "width_m": {
            "type": "number",
            "minimum": 0,
            "description": "Requires explicit adapter aperture calibration; otherwise unsupported.",
        },
        "binary_closed": {"type": "boolean"},
    },
    required=("mode",),
)


def _typed_act_spec(spec, names):
    parameters = thaw_json(spec.parameters)
    parameters["properties"]["gripper_commands"] = object_schema(
        {name: deepcopy(_GRIPPER_COMMAND) for name in names},
    )
    parameters["properties"]["gripper_commands"]["description"] = (
        "Named commands, mutually exclusive with legacy gripper fields. "
        "hold_command has only mode. Other modes require exactly their same-named "
        "typed value field. Omitted effectors hold the last acknowledged raw command; "
        "unknown intent is refused. This does not establish a held object."
    )
    return replace(spec, parameters=parameters)


def _typed_gripper_requests(commands):
    result = {}
    for name, command in commands.items():
        mode = command["mode"]
        if set(command) != ({"mode"} if mode == "hold_command" else {"mode", mode}):
            raise ActRefusal("invalid_gripper_command")
        result[name] = {"mode": mode}
        if mode != "hold_command":
            result[name]["value"] = command[mode]
    return result


def act_spec(spec, episode):
    """Expose numeric input only after reset confirms explicit adapter mapping."""
    if spec.tool_id != "act":
        return spec
    capabilities = read_robot_action_capabilities(episode)
    if capabilities is None or not (
        {NUMERIC_GRIPPER_COMMAND_ACTION, NUMERIC_GRIPPER_EEF_ACTION} & capabilities.semantic_actions
    ):
        return spec
    read = getattr(episode, "gripper_command_specs", None)
    try:
        gripper_channels(capabilities.native_layout, tuple(read()) if callable(read) else ())
    except (ValueError, TypeError):
        return spec
    return _typed_act_spec(spec, capabilities.native_layout.end_effector_ids)


def _numeric_native_components(layout, specs):
    """Qualify the existing OSC pose controller while using declared grip units/order."""
    channels = gripper_channels(layout, specs)
    if (
        len(channels) != 1
        or layout.action_kind != PRIMITIVE_ACTION_LAYOUT.action_kind
        or layout.controller_type != PRIMITIVE_ACTION_LAYOUT.controller_type
        or layout.control_mode != PRIMITIVE_ACTION_LAYOUT.control_mode
    ):
        raise ActRefusal("unsupported_action_capabilities")
    grip_name = next(iter(channels.values()))[0].component_name
    expected = {c.name: c for c in PRIMITIVE_ACTION_LAYOUT.components if c.name != "gripper"}
    actual = {c.name: c for c in layout.components if c.name != grip_name}
    if actual != expected:
        raise ActRefusal("unsupported_action_capabilities")
    return channels


class ActResponse(ToolResponse):
    """In-process authority for the public receipt, never arbitrary stdout."""

    __slots__ = ("public_receipt",)

    def __init__(self, request, payload, *, failed=False):
        super().__init__(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(payload, sort_keys=True),
            exit_code=int(failed),
        )
        object.__setattr__(self, "public_receipt", deepcopy(payload))


class ActRefusal(ValueError):
    def __init__(self, code, *, required_parameters=()):
        super().__init__(code)
        self.code = code
        self.required_parameters = required_parameters


class _GuardedMotion(PrimitiveTools):
    numeric_commands = None
    numeric_layout = None
    numeric_other_targets = None

    def _grip_change_required(self, request):
        if self.numeric_commands is None:
            return super()._grip_change_required(request)
        known = self.episode.native_gripper_commands()
        return any(
            known.get(name) != value for name, value in self.numeric_commands.raw_commands.items()
        )

    def _step(self, tool_id, values, *, position=None, orientation=None):
        self.guard()
        if self.numeric_commands is None:
            return super()._step(tool_id, values, position=position, orientation=orientation)
        provenance = {
            "provider": "primitive",
            "primitive": tool_id,
            "gripper_protocol": "named_gripper_command.v1",
        }
        if self._named_arm is not None:
            target = {
                "position": list(position),
                "quaternion_xyzw": list(orientation),
                "gripper_command": self.numeric_commands.raw_commands[self._named_arm],
            }
            action = RobotAction(
                kind=NUMERIC_GRIPPER_EEF_KIND,
                arguments={"targets": {**self.numeric_other_targets, self._named_arm: target}},
                provenance={**provenance, "arm": self._named_arm},
            )
        else:
            # Build by declared channel names, never by a guessed last index/sign.
            pose_values = {}
            offset = 0
            for component in PRIMITIVE_ACTION_LAYOUT.components:
                pose_values[component.name] = list(values[offset : offset + component.width])
                offset += component.width
            raw = []
            specs = {x.component_name: x for x in self.episode.gripper_command_specs()}
            for component in self.numeric_layout.components:
                if component.name in specs:
                    raw.append(
                        self.numeric_commands.raw_commands[specs[component.name].end_effector]
                    )
                else:
                    raw.extend(pose_values[component.name])
            action = RobotAction(
                kind=self.numeric_layout.action_kind,
                arguments={"values": raw},
                provenance=provenance,
            )
        self._action_in_flight = True
        transition = self.episode.execute(action)
        self._action_in_flight = False
        return transition


class ActTools:
    """One serial episode owner; cancellation is checked before each action.

    ref_resolver(ref_id, current_public_observation) must validate its own
    provenance, observation digest and expiry. Only its returned point_m/frame
    crosses this boundary. Resolve all targets once, before the first action.
    """

    def __init__(
        self,
        episode,
        *,
        ref_resolver=None,
        cancelled: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        episode_deadline_monotonic: float | None = None,
    ):
        self.episode = episode
        self.ref_resolver = ref_resolver
        self.cancelled = cancelled or (lambda: False)
        self.clock = clock
        if episode_deadline_monotonic is not None and (
            isinstance(episode_deadline_monotonic, bool)
            or not isinstance(episode_deadline_monotonic, (int, float))
            or not math.isfinite(episode_deadline_monotonic)
        ):
            raise ValueError("episode deadline must be finite when declared")
        self.episode_deadline_monotonic = episode_deadline_monotonic
        self.motion = _GuardedMotion(episode)
        self._deadline = None

    @staticmethod
    def action_requirements(capabilities):
        # The handler performs request-specific pose qualification. This outer
        # gate also permits a declared numeric controller whose grip units differ
        # from the legacy binary-only OSC layout.
        semantics = capabilities.semantic_actions if capabilities is not None else frozenset()
        for capability in (NUMERIC_GRIPPER_EEF_ACTION, NUMERIC_GRIPPER_COMMAND_ACTION):
            if capability in semantics:
                return RobotActionRequirements(
                    source="numeric act", semantic_actions=frozenset({capability})
                )
        return PrimitiveTools.action_requirements(capabilities)

    def _guard(self):
        if self.cancelled():
            raise ActRefusal("cancelled")
        if self._deadline is not None and self.clock() >= self._deadline:
            raise ActRefusal("timeout")

    def _admit(self, request, *, observation=None):
        numeric = "gripper_commands" in request.arguments
        self.motion.numeric_commands = None
        self.motion.numeric_layout = None
        self.motion.numeric_other_targets = None
        if numeric and any(
            key in request.arguments for key in ("hold_gripper_closed", "other_grippers_closed")
        ):
            raise ActRefusal("conflicting_gripper_commands")
        if numeric:
            declared = read_robot_action_capabilities(self.episode)
            if (
                declared is None
                or declared.native_layout is None
                or not (
                    {NUMERIC_GRIPPER_COMMAND_ACTION, NUMERIC_GRIPPER_EEF_ACTION}
                    & declared.semantic_actions
                )
            ):
                raise ActRefusal("gripper_command_unsupported")
            catalog = ToolCatalog(
                (_typed_act_spec(ACT_SPEC, declared.native_layout.end_effector_ids),)
            )
        else:
            catalog = _CATALOG
        invalid = catalog.resolve(request)
        if isinstance(invalid, ToolError):
            raise ActRefusal("invalid_arguments")
        args = request.arguments
        if self.episode.status().done:
            raise ActRefusal("episode_terminal")
        capabilities = read_robot_action_capabilities(self.episode)
        try:
            if numeric:
                require_action_capabilities(self.action_requirements(capabilities), capabilities)
            else:
                require_action_capabilities(
                    self.motion.action_requirements(capabilities), capabilities
                )
        except Exception as exc:
            raise ActRefusal("unsupported_action_capabilities") from exc
        observation = self.episode.observe() if observation is None else observation
        named = bool(observation.arms)
        semantic_actions = (
            capabilities.semantic_actions if capabilities is not None else frozenset()
        )
        try:
            if numeric:
                if named:
                    require_action_capabilities(
                        RobotActionRequirements(
                            source="numeric named act",
                            semantic_actions=frozenset({NUMERIC_GRIPPER_EEF_ACTION}),
                        ),
                        capabilities,
                    )
                else:
                    read = getattr(self.episode, "gripper_command_specs", None)
                    _numeric_native_components(
                        capabilities.native_layout, tuple(read()) if callable(read) else ()
                    )
            elif named:
                require_action_capabilities(NAMED_ARM_REQUIREMENTS, capabilities)
            elif EEF_POSE_WORLD_ACTION not in semantic_actions:
                require_action_capabilities(PRIMITIVE_ACTION_REQUIREMENTS, capabilities)
        except Exception as exc:
            raise ActRefusal("unsupported_action_capabilities") from exc
        arm = args.get("arm")
        self.motion._named_arm = None
        self.motion._other_targets = {}
        self.motion._semantic_pose = named or EEF_POSE_WORLD_ACTION in semantic_actions
        if named:
            if arm not in observation.arms:
                raise ActRefusal("unsupported_arm")
            state = observation.arms[arm]
        else:
            if arm is not None:
                raise ActRefusal("unsupported_arm")
            state = observation.proprioception
        if (
            state is None
            or state.end_effector_position_m is None
            or state.end_effector_quaternion_xyzw is None
        ):
            raise ActRefusal("measured_pose_unavailable")
        frame = state.end_effector_frame
        if args["frame"] != frame:
            raise ActRefusal("unsupported_frame")
        # Reuse only the coordinate frames already supported by the primitive.
        if frame != ("environment_origin" if named else "world"):
            raise ActRefusal("unsupported_frame")
        tool_point = np.zeros(3)
        if args["control_point"] == "grasp_control_point":
            try:
                geometry = read_grasp_geometry(self.episode, observation=observation)
            except Exception as exc:
                raise ActRefusal("unsupported_control_point") from exc
            tool_point = np.asarray(geometry.tool_point_local_m)
        if numeric:
            try:
                commands = GripperCommandResolver(self.episode).resolve(
                    _typed_gripper_requests(args["gripper_commands"])
                )
            except GripperCommandUnavailable as exc:
                raise ActRefusal(exc.code) from exc
            except (ValueError, TypeError) as exc:
                raise ActRefusal("invalid_gripper_command") from exc
            self.motion.numeric_commands = commands
            self.motion.numeric_layout = capabilities.native_layout
            if named:
                if set(observation.arms) != set(commands.raw_commands):
                    raise ActRefusal("unsupported_action_capabilities")
                self.motion._named_arm = arm
                others = {}
                for name, measured in observation.arms.items():
                    if measured.end_effector_frame != frame:
                        raise ActRefusal("unsupported_frame")
                    if name != arm:
                        others[name] = {
                            "position": list(measured.end_effector_position_m),
                            "quaternion_xyzw": list(measured.end_effector_quaternion_xyzw),
                            "gripper_command": commands.raw_commands[name],
                        }
                self.motion.numeric_other_targets = others
                grip = commands.raw_commands[arm]
            else:
                grip = next(iter(commands.raw_commands.values()))
        else:
            missing = []
            if "hold_gripper_closed" not in args:
                read = getattr(
                    self.episode, "gripper_commands" if named else "gripper_command", None
                )
                known = read() if callable(read) else None
                selected = known.get(arm) if named and isinstance(known, Mapping) else known
                if type(selected) is not bool:
                    missing.append("hold_gripper_closed")
            if named:
                read = getattr(self.episode, "gripper_commands", None)
                known = read() if callable(read) else {}
                known = known if isinstance(known, Mapping) else {}
                holds = args.get("other_grippers_closed", {})
                others = set(observation.arms) - {arm}
                if set(holds) - others or any(type(v) is not bool for v in holds.values()):
                    raise ActRefusal("invalid_arguments")
                if any(type(holds.get(name, known.get(name))) is not bool for name in others):
                    missing.append("other_grippers_closed")
            if missing:
                raise ActRefusal("gripper_command_required", required_parameters=tuple(missing))
            if named:
                self.motion._prepare_named_arms(request, observation)
            grip = self.motion._grip(request)
        orientation = quaternion(state.end_effector_quaternion_xyzw).tolist()
        point = np.asarray(state.end_effector_position_m) + local_to_world(tool_point, orientation)
        resolved = []
        for target in args["waypoints"]:
            mode = target["mode"]
            required = {
                "absolute": {"position_m"},
                "relative": {"offset_m"},
                "reference": {"ref_id", "offset_m"},
            }[mode]
            fields = set(target) - {"mode", "quaternion_xyzw"}
            if fields != required:
                raise ActRefusal("invalid_target")
            if mode == "absolute":
                point = vector(target["position_m"], 3, "position_m")
            elif mode == "relative":
                point = point + vector(target["offset_m"], 3, "offset_m")
            else:
                if self.ref_resolver is None:
                    raise ActRefusal("reference_resolver_unavailable")
                try:
                    ref = self.ref_resolver(target["ref_id"], observation)
                except Exception as exc:
                    raise ActRefusal("reference_rejected") from exc
                if not isinstance(ref, Mapping) or ref.get("frame") != frame:
                    raise ActRefusal("reference_frame_mismatch")
                point = vector(ref["point_m"], 3, "point_m") + vector(
                    target["offset_m"], 3, "offset_m"
                )
            if "quaternion_xyzw" in target:
                orientation = quaternion(target["quaternion_xyzw"]).tolist()
            link = point - local_to_world(tool_point, orientation)
            resolved.append(
                {
                    "position_m": point.tolist(),
                    "quaternion_xyzw": list(orientation),
                    "link_position_m": link.tolist(),
                }
            )
        return resolved, tool_point, grip

    def _measured(self, tool_point):
        state = self.motion._proprio()
        orientation = quaternion(state.end_effector_quaternion_xyzw).tolist()
        point = np.asarray(state.end_effector_position_m) + local_to_world(tool_point, orientation)
        return {"position_m": point.tolist(), "quaternion_xyzw": orientation}

    @record_handler
    def execute(self, request, context):
        return self._execute(request, context)

    def _execute(self, request, context):
        """Shared execution body; the public handler owns one audit boundary."""
        motion = self.motion
        motion._episode_steps_before = None
        motion._action_in_flight = False
        payload: dict[str, Any] = {"stop_reason": "invalid_arguments", "reached": False}
        try:
            before = self.episode.status().episode_steps_used
            motion._episode_steps_before = before
            timeout = context.effective_timeout_s()
            self._deadline = None if timeout is None else self.clock() + timeout
            if self.episode_deadline_monotonic is not None:
                self._deadline = (
                    self.episode_deadline_monotonic
                    if self._deadline is None
                    else min(self._deadline, self.episode_deadline_monotonic)
                )
            motion.guard = self._guard
            self._guard()
            resolved, tool_point, grip = self._admit(request)
            limit = context.effective_max_steps(int(request.arguments["max_steps"]))
            if limit is None or limit <= 0:
                raise ActRefusal("step_limit")
            payload.update(
                frame=request.arguments["frame"],
                control_point=request.arguments["control_point"],
                requested=deepcopy(resolved),
                measured=self._measured(tool_point),
                stages=[],
                reachability="unknown",
                collision_clearance="unknown",
            )
            if "arm" in request.arguments:
                payload["arm"] = request.arguments["arm"]
            if motion.numeric_commands is not None:
                payload.update(gripper_command_receipt(self.episode, motion.numeric_commands))
            if request.arguments.get("check_only", False):
                self._guard()
                payload.update(
                    stop_reason="check_only",
                    check_only=True,
                    preconditions_valid=True,
                    simulator_steps_executed=0,
                    episode_steps_used=before,
                )
                return ActResponse(request, payload)
            used = 0
            stop = "step_limit"
            for index, target in enumerate(resolved):
                self._guard()
                response = motion._servo_position(
                    request,
                    tuple(target["link_position_m"]),
                    max_steps=limit - used,
                    tolerance_m=request.arguments.get("tolerance_m", 0.01),
                    tolerance_rad=request.arguments.get("tolerance_rad", 0.02),
                    grip=grip,
                    orientation=target["quaternion_xyzw"],
                    # The common guard enforces the original absolute deadline per action.
                )
                receipt = json.loads(response.stdout)
                used += receipt["simulator_steps_executed"]
                if motion.numeric_commands is not None:
                    payload.update(gripper_command_receipt(self.episode, motion.numeric_commands))
                stop = receipt["stop_reason"]
                measured = self._measured(tool_point)
                point_error = math.dist(target["position_m"], measured["position_m"])
                orientation_error = float(
                    np.linalg.norm(
                        rotation_error(target["quaternion_xyzw"], measured["quaternion_xyzw"])
                    )
                )
                reached = receipt["reached"] and (
                    point_error <= request.arguments.get("tolerance_m", 0.01)
                    and orientation_error <= request.arguments.get("tolerance_rad", 0.02)
                )
                if receipt["reached"] and not reached:
                    # Link convergence alone cannot certify an offset tool point.
                    stop = "control_point_tolerance"
                payload["stages"].append(
                    {
                        "waypoint": index,
                        "reached": reached,
                        "position_error_m": point_error,
                        "orientation_error_rad": orientation_error,
                        "stop_reason": stop,
                        "simulator_steps_executed": receipt["simulator_steps_executed"],
                    }
                )
                if not reached or self.episode.status().done:
                    break
            payload.update(
                measured=self._measured(tool_point),
                stop_reason=stop,
                reached=len(payload["stages"]) == len(resolved)
                and all(s["reached"] for s in payload["stages"]),
                simulator_steps_executed=used,
                episode_steps_used=self.episode.status().episode_steps_used,
            )
            return ActResponse(request, payload, failed=not payload["reached"])
        except Exception as exc:
            counters, uncertain = motion._failure_progress()
            if not uncertain and "tool_point" in locals() and "measured" in payload:
                try:
                    payload["measured"] = self._measured(tool_point)
                except Exception:
                    payload.pop("measured", None)
            code = exc.code if isinstance(exc, ActRefusal) else "runtime_error"
            if uncertain:
                code = "execution_uncertain"
                payload.pop("measured", None)
                payload.pop("commanded_grippers", None)
                payload.pop("measured_jaw_openings_m", None)
            elif motion.numeric_commands is not None:
                try:
                    payload.update(gripper_command_receipt(self.episode, motion.numeric_commands))
                except Exception:
                    payload.pop("commanded_grippers", None)
                    payload.pop("measured_jaw_openings_m", None)
            payload.update(stop_reason=code, code=code, reached=False)
            if isinstance(exc, ActRefusal) and exc.required_parameters:
                payload["required_parameters"] = list(exc.required_parameters)
            if uncertain:
                payload["progress_uncertain"] = True
                payload.pop("simulator_steps_executed", None)
                payload.pop("episode_steps_used", None)
            else:
                payload.update(counters)
            return ActResponse(request, payload, failed=True)
        finally:
            motion._episode_steps_before = None
            motion.numeric_commands = None
            motion.numeric_layout = None
            motion.numeric_other_targets = None
            self._deadline = None

    def close(self):
        self.motion.close()
