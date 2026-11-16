"""Backend-owned, opt-in motion declarations; no inferred controller policy."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from alphaapollo.domains.robotics.runtime import read_robot_action_capabilities
from alphaapollo.domains.robotics.runtime.motion_intent import (
    ControlPointContract,
    HomeRoute,
    MotionContract,
    MotionIntentError,
)


@dataclass(frozen=True)
class RecoveryCheckEvidence:
    qualification_id: str
    geometry_identity: str
    frame: str
    control_point: str
    native_step: int
    checks: Mapping[str, bool | None]

    def __post_init__(self):
        for name in ("qualification_id", "geometry_identity", "frame", "control_point"):
            value = getattr(self, name)
            if type(value) is not str or not value or len(value) > 128:
                raise MotionIntentError("invalid_recovery_evidence", "bounded identity required")
        if type(self.native_step) is not int or self.native_step < 0:
            raise MotionIntentError("invalid_recovery_evidence", "absolute native step required")
        if not isinstance(self.checks, Mapping):
            raise MotionIntentError("invalid_recovery_evidence", "named checks required")
        values = dict(self.checks)
        if any(
            type(name) is not str
            or not name
            or len(name) > 128
            or (value is not None and type(value) is not bool)
            for name, value in values.items()
        ):
            raise MotionIntentError("invalid_recovery_evidence", "checks must be typed tri-state")
        object.__setattr__(self, "checks", MappingProxyType(values))


@dataclass(frozen=True)
class MotionDeclaration:
    contract: MotionContract
    control_points: Mapping[str, ControlPointContract]
    episode_generation: str
    robot_identity: str
    geometry_identity: str
    orientation_converter: Callable
    completion_reader: Callable | None = None
    recovery_check_reader: Callable | None = None
    scoped_home_routes: tuple[HomeRoute, ...] = ()

    def __post_init__(self):
        if not isinstance(self.contract, MotionContract):
            raise MotionIntentError("invalid_motion_contract", "typed motion contract required")
        points = dict(self.control_points)
        if not points or any(
            not isinstance(point, ControlPointContract) or name != point.control_point
            for name, point in points.items()
        ):
            raise MotionIntentError("invalid_motion_contract", "named control points required")
        for name in ("episode_generation", "robot_identity", "geometry_identity"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or len(value) > 128:
                raise MotionIntentError("invalid_motion_contract", "bounded identity required")
        if not callable(self.orientation_converter):
            raise MotionIntentError("invalid_motion_contract", "qualified converter required")
        if "gripper_done" in self.contract.until_kinds and not callable(self.completion_reader):
            raise MotionIntentError(
                "invalid_motion_contract", "measured gripper completion provider required"
            )
        if self.recovery_check_reader is not None and not callable(self.recovery_check_reader):
            raise MotionIntentError("invalid_motion_contract", "recovery checks must be callable")
        routes = tuple(self.scoped_home_routes)
        keys = set()
        for route in routes:
            if not isinstance(route, HomeRoute):
                raise MotionIntentError(
                    "invalid_motion_contract", "typed scoped home route required"
                )
            effectors = {name for waypoint in route.waypoints for name in waypoint}
            key = (route.domain, route.frame, route.control_point, tuple(sorted(effectors)))
            point = points.get(route.control_point)
            if (
                key in keys
                or route.domain not in self.contract.motion_domains
                or len(effectors) != 1
                or effectors - set(self.contract.effector_ids)
                or any(set(waypoint) != effectors for waypoint in route.waypoints)
                or route.geometry_identity != self.geometry_identity
                or point is None
                or route.frame != point.frame
            ):
                raise MotionIntentError("invalid_motion_contract", "invalid scoped home binding")
            keys.add(key)
        object.__setattr__(self, "scoped_home_routes", routes)
        object.__setattr__(self, "control_points", MappingProxyType(points))

    def home_route(self, binding):
        """Select server-owned route data without projecting a multi-effector plan."""
        for route in self.scoped_home_routes:
            if (
                route.domain,
                route.frame,
                route.control_point,
                tuple(sorted(route.waypoints[0])),
            ) == (
                binding.domain,
                binding.frame,
                binding.control_point,
                binding.effector_ids,
            ):
                return route
        return self.contract.homes.get(binding.domain)


def read_motion_declaration(episode):
    capabilities = read_robot_action_capabilities(episode)
    if capabilities is None or capabilities.native_layout is None:
        raise MotionIntentError("unsupported_motion_intent", "native capability is absent")
    read = getattr(episode, "motion_declaration", None)
    declaration = read() if callable(read) else None
    if not isinstance(declaration, MotionDeclaration):
        raise MotionIntentError("unsupported_motion_intent", "backend declaration is absent")
    if set(declaration.contract.effector_ids) != set(capabilities.native_layout.end_effector_ids):
        raise MotionIntentError("invalid_motion_contract", "native effectors differ")
    return declaration
