"""Explicit semantic-orientation consumer of the measured-pose act controller.

This first production slice consumes backend geometry, never inferred robot axes.
Profiles, non-pose completion and recovery require separate admitted execution
policies and remain unsupported here; the pure helpers do not advertise them.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from alphaapollo.domains.robotics.runtime.grasp_geometry import read_grasp_geometry
from alphaapollo.domains.robotics.runtime.motion_declaration import read_motion_declaration
from alphaapollo.domains.robotics.runtime.motion_intent import (
    MotionIntentError,
    ToolOrientation,
    resolve_orientation,
)
from alphaapollo.domains.robotics.runtime.pose import local_to_world, quaternion
from alphaapollo.domains.robotics.tools._shared import object_schema, thaw_json
from alphaapollo.domains.robotics.tools.act import (
    ACT_SPEC,
    ActRefusal,
    ActResponse,
    ActTools,
    act_spec,
)
from alphaapollo.tool_execution.tools.base import ToolError
from alphaapollo.tool_execution.tools.registry import ToolCatalog

_DIRECTION = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
_ORIENTATION = object_schema(
    {
        "kind": {"type": "string", "enum": ["keep", "approach_yaw", "delta_yaw"]},
        "approach": _DIRECTION,
        "yaw_deg": {"type": "number"},
        "delta_yaw_deg": {"type": "number"},
    },
    required=("kind",),
)


def motion_act_spec(spec, episode):
    """Call only after reset, and only for the explicitly selected consumer."""
    spec = act_spec(spec, episode)
    if spec.tool_id != "act":
        return spec
    try:
        declaration = read_motion_declaration(episode)
    except (MotionIntentError, ValueError, TypeError):
        return spec
    if not any(point.semantic_axes is not None for point in declaration.control_points.values()):
        return spec
    parameters = thaw_json(spec.parameters)
    waypoint = parameters["properties"]["waypoints"]["items"]
    waypoint["properties"]["orientation"] = deepcopy(_ORIENTATION)
    return replace(
        spec,
        parameters=parameters,
        description=spec.description
        + " This opt-in consumer also accepts waypoint orientation: keep; actual approach "
        "direction plus yaw_deg about the backend-declared up/heading-zero axes; or "
        "delta_yaw_deg about that up axis. Semantic orientation and quaternion are mutually "
        "exclusive. The backend declaration defines tool-local axes and control point. "
        "Profiles, non-pose completion predicates, and recovery are not enabled by this slice.",
    )


class MotionIntentActTools(ActTools):
    """Opt-in semantic input, identical existing pose executor and native guards.

    An original episode deadline can only shorten the ordinary tool timeout.
    A single admission snapshot supplies semantic axes and every scene ref.
    No Episode reads occur at construction, so a factory may run before reset.
    """

    def __init__(self, episode, *, episode_deadline_monotonic=None, **options):
        super().__init__(episode, **options)
        if episode_deadline_monotonic is not None:
            import math

            if type(episode_deadline_monotonic) not in (int, float) or not math.isfinite(
                episode_deadline_monotonic
            ):
                raise ValueError("original deadline must be finite")
        self._episode_deadline = episode_deadline_monotonic
        self._semantic_requested = None

    def _guard(self):
        super()._guard()
        if self._episode_deadline is not None and self.clock() >= self._episode_deadline:
            raise ActRefusal("timeout")

    def _admit(self, request, *, observation=None):
        observation = self.episode.observe() if observation is None else observation
        # Reject unsupported policy fields even if a permissive outer transport
        # ignored the public schema. Presence never silently means implementation.
        for field in ("profile", "until", "recover"):
            if field in request.arguments:
                raise ActRefusal("unsupported_" + field)
        catalog = ToolCatalog((motion_act_spec(ACT_SPEC, self.episode),))
        if isinstance(catalog.resolve(request), ToolError):
            raise ActRefusal("invalid_arguments")
        args = thaw_json(request.arguments)
        semantic_targets = [target for target in args["waypoints"] if "orientation" in target]
        if semantic_targets:
            try:
                declaration = read_motion_declaration(self.episode)
                point = declaration.control_points.get(args["control_point"])
                if point is None or point.frame != args["frame"]:
                    raise MotionIntentError("unsupported_control_point", "point/frame absent")
                expected_point = (0, 0, 0)
                if args["control_point"] == "grasp_control_point":
                    expected_point = read_grasp_geometry(
                        self.episode, observation=observation
                    ).tool_point_local_m
                if tuple(point.tool_point_local_m) != tuple(expected_point):
                    raise MotionIntentError(
                        "unsupported_control_point", "declaration differs from executor geometry"
                    )
                arm = args.get("arm")
                if observation.arms:
                    state = observation.arms.get(arm)
                else:
                    state = observation.proprioception
                if state is None or state.end_effector_quaternion_xyzw is None:
                    raise MotionIntentError("measured_pose_unavailable", "measured pose absent")
                if state.end_effector_frame != point.frame:
                    raise MotionIntentError("unsupported_frame", "measured frame differs")
                orientation = quaternion(state.end_effector_quaternion_xyzw).tolist()
                for target in args["waypoints"]:
                    semantic = target.pop("orientation", None)
                    if semantic is not None:
                        if "quaternion_xyzw" in target:
                            raise MotionIntentError("conflicting_orientation", "choose one form")
                        axes = point.semantic_axes
                        if axes is None:
                            raise MotionIntentError("unsupported_orientation", "axes absent")
                        measured = ToolOrientation(
                            tuple(
                                float(v) for v in local_to_world(axes.approach_local, orientation)
                            ),
                            tuple(
                                float(v) for v in local_to_world(axes.lateral_local, orientation)
                            ),
                        )
                        resolved = resolve_orientation(semantic, measured=measured, contract=point)
                        orientation = quaternion(
                            declaration.orientation_converter(
                                resolved.orientation.approach_frame,
                                resolved.orientation.lateral_frame,
                            )
                        ).tolist()
                        target["quaternion_xyzw"] = orientation
                    elif "quaternion_xyzw" in target:
                        orientation = quaternion(target["quaternion_xyzw"]).tolist()
                self._semantic_requested = {
                    "declaration_id": declaration.contract.declaration_id,
                    "orientation_inputs": thaw_json(request.arguments["waypoints"]),
                }
            except MotionIntentError as exc:
                raise ActRefusal(exc.code) from exc
        self._guard()
        converted = replace(request, arguments=args)
        return super()._admit(converted, observation=observation)

    def _execute(self, request, context):
        self._semantic_requested = None
        response = super()._execute(request, context)
        if self._semantic_requested is None:
            return response
        payload = deepcopy(response.public_receipt)
        payload["motion_intent"] = self._semantic_requested
        return ActResponse(request, payload, failed=bool(response.exit_code))
