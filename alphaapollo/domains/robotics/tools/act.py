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
from typing import Any

import numpy as np
from alphacore.environments.robotics.protocol import (
    require_action_capabilities,
)

from alphaapollo.domains.robotics.runtime import read_robot_action_capabilities
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.grasp_geometry import read_grasp_geometry
from alphaapollo.domains.robotics.runtime.pose import (
    local_to_world,
    quaternion,
    rotation_error,
    vector,
)
from alphaapollo.domains.robotics.tools._shared import object_schema
from alphaapollo.domains.robotics.tools.control_arm import EEF_POSE_WORLD_ACTION
from alphaapollo.domains.robotics.tools.primitives import (
    NAMED_ARM_REQUIREMENTS,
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
    def _step(self, *args, **kwargs):
        self.guard()
        return super()._step(*args, **kwargs)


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
        return PrimitiveTools.action_requirements(capabilities)

    def _guard(self):
        if self.cancelled():
            raise ActRefusal("cancelled")
        if self._deadline is not None and self.clock() >= self._deadline:
            raise ActRefusal("timeout")

    def _admit(self, request):
        invalid = _CATALOG.resolve(request)
        if isinstance(invalid, ToolError):
            raise ActRefusal("invalid_arguments")
        args = request.arguments
        if self.episode.status().done:
            raise ActRefusal("episode_terminal")
        capabilities = read_robot_action_capabilities(self.episode)
        try:
            require_action_capabilities(self.motion.action_requirements(capabilities), capabilities)
        except Exception as exc:
            raise ActRefusal("unsupported_action_capabilities") from exc
        observation = self.episode.observe()
        named = bool(observation.arms)
        semantic_actions = (
            capabilities.semantic_actions if capabilities is not None else frozenset()
        )
        try:
            if named:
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
        missing = []
        if "hold_gripper_closed" not in args:
            read = getattr(self.episode, "gripper_commands" if named else "gripper_command", None)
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
            limit = context.effective_max_steps(request.arguments["max_steps"])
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
            self._deadline = None

    def close(self):
        self.motion.close()
