"""Pure, backend-declared motion intent and recovery admission.

This module neither dispatches actions nor invents geometry, controller scales,
physical completion evidence, homes, or clocks. Native action capability checks
and typed gripper conversion remain with their existing owners.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

Vec3 = tuple[float, float, float]


class MotionIntentError(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def _number(value, name, *, positive=False):
    try:
        valid = type(value) in (float, int) and math.isfinite(value) and (not positive or value > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise MotionIntentError(
            "invalid_motion_contract",
            f"{name} must be finite" + (" and positive" if positive else ""),
        )
    return float(value)


def _identifier(value, name):
    if type(value) is not str or not value or len(value) > 128:
        raise MotionIntentError("invalid_motion_contract", f"{name} must be a bounded identifier")
    return value


def _vector(value, name, *, unit=False):
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise MotionIntentError("invalid_motion_contract", f"{name} must contain three numbers")
    result = tuple(_number(x, name) for x in value)
    length = math.hypot(*result)
    if unit and not math.isclose(length, 1, abs_tol=1e-6):
        raise MotionIntentError("invalid_motion_contract", f"{name} must be unit length")
    return result


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _normalized(value, name):
    result = _vector(value, name)
    length = math.hypot(*result)
    if not math.isfinite(length) or length <= 1e-12:
        raise MotionIntentError("invalid_orientation", f"{name} must be nonzero")
    return tuple(x / length for x in result)


def _orthogonal(a, b, name):
    if not math.isclose(_dot(a, b), 0, abs_tol=1e-6):
        raise MotionIntentError("invalid_motion_contract", f"{name} must be perpendicular")


def _rotate(value, axis, radians):
    c, s = math.cos(radians), math.sin(radians)
    cross = _cross(axis, value)
    dot = _dot(axis, value)
    return tuple(
        c * v + s * w + (1 - c) * dot * a for v, w, a in zip(value, cross, axis, strict=True)
    )


@dataclass(frozen=True)
class SemanticAxes:
    """Qualified tool-local axes and pose-frame heading convention."""

    approach_local: Vec3
    lateral_local: Vec3
    up_frame: Vec3
    heading_zero_frame: Vec3

    def __post_init__(self):
        for name in ("approach_local", "lateral_local", "up_frame", "heading_zero_frame"):
            object.__setattr__(self, name, _vector(getattr(self, name), name, unit=True))
        _orthogonal(self.approach_local, self.lateral_local, "local axes")
        _orthogonal(self.up_frame, self.heading_zero_frame, "heading axes")


@dataclass(frozen=True)
class ControlPointContract:
    frame: str
    control_point: str
    tool_point_local_m: Vec3
    semantic_axes: SemanticAxes | None = None

    def __post_init__(self):
        _identifier(self.frame, "frame")
        _identifier(self.control_point, "control_point")
        object.__setattr__(
            self, "tool_point_local_m", _vector(self.tool_point_local_m, "tool point")
        )
        if self.semantic_axes is not None and not isinstance(self.semantic_axes, SemanticAxes):
            raise MotionIntentError(
                "invalid_motion_contract", "semantic_axes must be a qualified descriptor"
            )


@dataclass(frozen=True)
class ToolOrientation:
    """Measured or resolved axes in the declared pose frame, not agent quaternions."""

    approach_frame: Vec3
    lateral_frame: Vec3

    def __post_init__(self):
        for name in ("approach_frame", "lateral_frame"):
            object.__setattr__(self, name, _vector(getattr(self, name), name, unit=True))
        _orthogonal(self.approach_frame, self.lateral_frame, "tool orientation")


@dataclass(frozen=True)
class ResolvedOrientation:
    kind: str
    frame: str
    control_point: str
    orientation: ToolOrientation
    local_axes: SemanticAxes
    planar_heading_frame: Vec3 | None = None


def resolve_orientation(
    arguments: Mapping, *, measured: ToolOrientation, contract: ControlPointContract | None
) -> ResolvedOrientation:
    """Resolve keep / actual approach + projected heading / relative world heading.

    The adapter maps the returned basis through its already qualified geometry
    helper. This function does not implement a second quaternion/IK converter.
    """
    if contract is None or contract.semantic_axes is None:
        raise MotionIntentError(
            "unsupported_orientation", "backend has not declared semantic tool axes"
        )
    if not isinstance(arguments, Mapping) or not isinstance(measured, ToolOrientation):
        raise MotionIntentError(
            "invalid_orientation", "orientation arguments and measured axes are required"
        )
    axes = contract.semantic_axes
    kind = arguments.get("kind")
    allowed = {
        "keep": {"kind"},
        "approach_yaw": {"kind", "approach", "yaw_deg"},
        "delta_yaw": {"kind", "delta_yaw_deg"},
    }
    if type(kind) is not str or kind not in allowed or set(arguments) != allowed[kind]:
        raise MotionIntentError("invalid_orientation", "choose exactly one orientation form")
    heading = None
    if kind == "keep":
        orientation = measured
    elif kind == "delta_yaw":
        angle = math.radians(_number(arguments["delta_yaw_deg"], "delta_yaw_deg"))
        orientation = ToolOrientation(
            _rotate(measured.approach_frame, axes.up_frame, angle),
            _rotate(measured.lateral_frame, axes.up_frame, angle),
        )
    else:
        approach = _normalized(arguments["approach"], "approach")
        angle = math.radians(_number(arguments["yaw_deg"], "yaw_deg"))
        u, v = axes.heading_zero_frame, _cross(axes.up_frame, axes.heading_zero_frame)
        heading = tuple(
            math.cos(angle) * x + math.sin(angle) * y for x, y in zip(u, v, strict=True)
        )
        projection = tuple(
            h - a * _dot(heading, approach) for h, a in zip(heading, approach, strict=True)
        )
        if math.hypot(*projection) <= 1e-9:
            raise MotionIntentError(
                "orientation_reference_degenerate", "heading is parallel to approach"
            )
        orientation = ToolOrientation(approach, _normalized(projection, "lateral projection"))
    return ResolvedOrientation(
        kind, contract.frame, contract.control_point, orientation, axes, heading
    )


@dataclass(frozen=True)
class ServoLimits:
    translation_step_m: float
    rotation_step_rad: float
    position_tolerance_m: float
    orientation_tolerance_rad: float
    stall_native_steps: int | None = None

    def __post_init__(self):
        for name in (
            "translation_step_m",
            "rotation_step_rad",
            "position_tolerance_m",
            "orientation_tolerance_rad",
        ):
            object.__setattr__(self, name, _number(getattr(self, name), name, positive=True))
        if self.stall_native_steps is not None and (
            type(self.stall_native_steps) is not int or self.stall_native_steps < 1
        ):
            raise MotionIntentError(
                "invalid_motion_contract", "stall window must use positive native steps"
            )

    def next_position(self, current: Vec3, target: Vec3) -> Vec3:
        start, goal = _vector(current, "current position"), _vector(target, "target position")
        delta = tuple(b - a for a, b in zip(start, goal, strict=True))
        distance = math.hypot(*delta)
        if not math.isfinite(distance):
            raise MotionIntentError("invalid_motion_contract", "position delta must remain finite")
        scale = min(1.0, self.translation_step_m / distance) if distance else 1.0
        return tuple(a + scale * d for a, d in zip(start, delta, strict=True))

    def bounded_rotation(self, rotation_error_rad: Vec3) -> Vec3:
        error = _vector(rotation_error_rad, "rotation error")
        angle = math.hypot(*error)
        if not math.isfinite(angle):
            raise MotionIntentError("invalid_motion_contract", "rotation norm must remain finite")
        scale = min(1.0, self.rotation_step_rad / angle) if angle else 1.0
        return tuple(scale * x for x in error)


@dataclass(frozen=True)
class PoseSnapshot:
    position_m: Vec3
    orientation: ToolOrientation

    def __post_init__(self):
        object.__setattr__(self, "position_m", _vector(self.position_m, "position_m"))
        if not isinstance(self.orientation, ToolOrientation):
            raise MotionIntentError(
                "invalid_motion_contract", "pose requires measured orientation axes"
            )


def _poses(value):
    if not isinstance(value, Mapping) or not value:
        raise MotionIntentError("invalid_motion_contract", "named pose map is required")
    copied = dict(value)
    for name, pose in copied.items():
        _identifier(name, "effector")
        if not isinstance(pose, PoseSnapshot):
            raise MotionIntentError("invalid_motion_contract", "poses must use PoseSnapshot")
    return MappingProxyType(copied)


@dataclass(frozen=True)
class HomeRoute:
    domain: str
    qualification_id: str
    frame: str
    control_point: str
    geometry_identity: str
    waypoints: tuple[Mapping[str, PoseSnapshot], ...]
    required_checks: frozenset[str] = frozenset()
    semantics: str = ""

    def __post_init__(self):
        _identifier(self.domain, "domain")
        _identifier(self.qualification_id, "qualification_id")
        _identifier(self.frame, "home frame")
        _identifier(self.control_point, "home control point")
        _identifier(self.geometry_identity, "home geometry identity")
        if not self.waypoints:
            raise MotionIntentError("invalid_motion_contract", "home requires a declared route")
        object.__setattr__(self, "waypoints", tuple(_poses(p) for p in self.waypoints))
        object.__setattr__(self, "required_checks", frozenset(self.required_checks))
        if type(self.semantics) is not str or len(self.semantics) > 512:
            raise MotionIntentError("invalid_motion_contract", "bounded home semantics required")


@dataclass(frozen=True)
class MotionContract:
    """Immutable additional backend declaration; native capabilities still apply."""

    declaration_id: str
    effector_ids: tuple[str, ...]
    profiles: Mapping[str, ServoLimits]
    until_kinds: frozenset[str]
    gripper_completion_id: str | None = None
    homes: Mapping[str, HomeRoute] | None = None
    motion_domains: frozenset[str] = frozenset({"eef_pose"})

    def __post_init__(self):
        _identifier(self.declaration_id, "declaration id")
        if isinstance(self.effector_ids, (str, bytes)):
            raise MotionIntentError(
                "invalid_motion_contract", "effectors must be a sequence of names"
            )
        names = tuple(self.effector_ids)
        if not names or len(set(names)) != len(names):
            raise MotionIntentError(
                "invalid_motion_contract", "effectors must be unique and nonempty"
            )
        for name in names:
            _identifier(name, "effector")
        if not isinstance(self.profiles, Mapping) or (
            self.homes is not None and not isinstance(self.homes, Mapping)
        ):
            raise MotionIntentError(
                "invalid_motion_contract", "profiles and homes must be named maps"
            )
        profiles = dict(self.profiles)
        if any(
            name not in {"free", "approach", "precise"} or not isinstance(p, ServoLimits)
            for name, p in profiles.items()
        ):
            raise MotionIntentError(
                "invalid_motion_contract", "profiles must contain declared ServoLimits"
            )
        until = frozenset(self.until_kinds)
        if until - {"reached", "max_steps", "gripper_done"}:
            raise MotionIntentError("invalid_motion_contract", "unknown completion predicate")
        if "gripper_done" in until and self.gripper_completion_id is None:
            raise MotionIntentError(
                "invalid_motion_contract", "gripper_done requires a measured predicate declaration"
            )
        if self.gripper_completion_id is not None:
            _identifier(self.gripper_completion_id, "completion id")
        domains = frozenset(self.motion_domains)
        homes = dict(self.homes or {})
        for name, route in homes.items():
            _identifier(name, "home")
            if (
                not isinstance(route, HomeRoute)
                or name != route.domain
                or route.domain not in domains
                or any(set(p) - set(names) for p in route.waypoints)
            ):
                raise MotionIntentError(
                    "invalid_motion_contract", "home must use declared domain and effectors"
                )
        object.__setattr__(self, "effector_ids", names)
        object.__setattr__(self, "profiles", MappingProxyType(profiles))
        object.__setattr__(self, "until_kinds", until)
        object.__setattr__(self, "homes", MappingProxyType(homes))
        object.__setattr__(self, "motion_domains", domains)


def resolve_profile(name: str, *, contract: MotionContract | None) -> ServoLimits:
    if type(name) is not str or contract is None or name not in contract.profiles:
        raise MotionIntentError("unsupported_profile", "backend has not qualified this profile")
    return contract.profiles[name]


@dataclass(frozen=True)
class UntilCondition:
    kind: Literal["reached", "gripper_done", "max_steps"]
    completion_id: str | None = None

    def __post_init__(self):
        if type(self.kind) is not str or self.kind not in {"reached", "gripper_done", "max_steps"}:
            raise MotionIntentError("unsupported_until", "unknown completion predicate")
        if self.kind == "gripper_done":
            _identifier(self.completion_id, "completion id")
        elif self.completion_id is not None:
            raise MotionIntentError(
                "invalid_motion_contract", "pose/step predicates do not consume gripper evidence"
            )


def admit_until(kind: str, *, contract: MotionContract | None) -> UntilCondition:
    if type(kind) is not str or contract is None or kind not in contract.until_kinds:
        raise MotionIntentError(
            "unsupported_until", "backend has not declared this completion predicate"
        )
    return UntilCondition(kind, contract.gripper_completion_id if kind == "gripper_done" else None)


@dataclass(frozen=True)
class MotionBudget:
    native_limit: int
    absolute_deadline: float | None

    def __post_init__(self):
        if type(self.native_limit) is not int or self.native_limit < 1:
            raise MotionIntentError(
                "invalid_motion_contract", "native limit must be a positive integer"
            )
        if self.absolute_deadline is not None:
            _number(self.absolute_deadline, "absolute deadline")

    def remaining(self, native_steps: int, *, now: float) -> tuple[int, bool]:
        if type(native_steps) is not int or native_steps < 0:
            raise MotionIntentError(
                "invalid_progress", "native steps must be a nonnegative integer"
            )
        current = _number(now, "monotonic time")
        return max(
            0, self.native_limit - native_steps
        ), self.absolute_deadline is not None and current >= self.absolute_deadline


@dataclass(frozen=True)
class GripperCompletionEvidence:
    completion_id: str
    measured_complete: bool | None
    native_step: int

    def __post_init__(self):
        _identifier(self.completion_id, "completion id")
        if self.measured_complete is not None and type(self.measured_complete) is not bool:
            raise MotionIntentError(
                "invalid_gripper_evidence", "completion must be a measured boolean or unknown"
            )
        if type(self.native_step) is not int or self.native_step < 0:
            raise MotionIntentError("invalid_gripper_evidence", "evidence step must be nonnegative")


@dataclass(frozen=True)
class StopDecision:
    reason: str
    pose_reached: bool | None
    criterion_satisfied: bool | None
    exact_native_steps: int | None
    progress_uncertain: bool = False


def evaluate_until(
    condition: UntilCondition,
    *,
    budget: MotionBudget,
    native_steps: int,
    now: float,
    limits: ServoLimits,
    position_error_m: float | None,
    orientation_error_rad: float | None,
    command_acknowledged: bool,
    backend_terminal=False,
    cancelled=False,
    progress_uncertain=False,
    gripper_evidence: GripperCompletionEvidence | None = None,
    episode_step: int | None = None,
) -> StopDecision | None:
    """Evaluate an ACK boundary without actions or physics reads.

    native_steps counts consumption within this admitted plan. episode_step is
    the absolute native Episode counter used to bind physical evidence; the two
    coordinate systems must never be silently compared or reset.
    """
    for name, value in [
        ("command_acknowledged", command_acknowledged),
        ("backend_terminal", backend_terminal),
        ("cancelled", cancelled),
        ("progress_uncertain", progress_uncertain),
    ]:
        if type(value) is not bool:
            raise MotionIntentError("invalid_progress", name + " must be boolean")
    if (
        not isinstance(condition, UntilCondition)
        or not isinstance(budget, MotionBudget)
        or not isinstance(limits, ServoLimits)
    ):
        raise MotionIntentError(
            "invalid_motion_contract", "declared condition, budget and servo limits are required"
        )
    if episode_step is not None and (type(episode_step) is not int or episode_step < 0):
        raise MotionIntentError("invalid_progress", "absolute episode step must be nonnegative")
    remaining, expired = budget.remaining(native_steps, now=now)
    if progress_uncertain:
        return StopDecision("execution_uncertain", None, None, None, True)
    reached = None
    if position_error_m is not None and orientation_error_rad is not None:
        pe = _number(position_error_m, "position error")
        oe = _number(orientation_error_rad, "orientation error")
        if min(pe, oe) < 0:
            raise MotionIntentError("invalid_progress", "errors must be nonnegative")
        reached = pe <= limits.position_tolerance_m and oe <= limits.orientation_tolerance_rad

    def stop(reason, satisfied=False, uncertain=False):
        return StopDecision(
            reason, reached, satisfied, None if uncertain else native_steps, uncertain
        )

    if native_steps > budget.native_limit:
        return stop("native_step_grant_violation")
    if backend_terminal:
        return stop("episode_terminal")
    if cancelled:
        return stop("cancelled")
    if expired:
        return stop("timeout")
    if condition.kind == "reached" and reached and command_acknowledged:
        return stop("target_reached", satisfied=True)
    if condition.kind == "gripper_done":
        if (
            episode_step is None
            or gripper_evidence is None
            or gripper_evidence.measured_complete is None
        ):
            return stop("gripper_measurement_unavailable", satisfied=None)
        if (
            gripper_evidence.completion_id != condition.completion_id
            or gripper_evidence.native_step != episode_step
        ):
            return stop("stale_gripper_evidence", satisfied=None)
        if gripper_evidence.measured_complete and command_acknowledged:
            return stop("gripper_done", satisfied=True)
    if not remaining:
        return stop("step_limit", satisfied=condition.kind == "max_steps")
    if reached is None:
        return stop("measured_pose_unavailable", satisfied=None)
    return None


@dataclass(frozen=True)
class RecoveryBinding:
    episode_generation: str
    robot_identity: str
    geometry_identity: str
    frame: str
    control_point: str
    effector_ids: tuple[str, ...]
    domain: str = "eef_pose"

    def __post_init__(self):
        for name in (
            "episode_generation",
            "robot_identity",
            "geometry_identity",
            "frame",
            "control_point",
            "domain",
        ):
            _identifier(getattr(self, name), name)
        if isinstance(self.effector_ids, (str, bytes)):
            raise MotionIntentError(
                "invalid_motion_contract", "recovery effectors must be a sequence"
            )
        names = tuple(sorted(self.effector_ids))
        if not names or len(set(names)) != len(names):
            raise MotionIntentError("invalid_motion_contract", "recovery effectors must be unique")
        for name in names:
            _identifier(name, "effector")
        object.__setattr__(self, "effector_ids", names)


@dataclass(frozen=True)
class RecoveryAdmission:
    binding: RecoveryBinding
    poses: Mapping[str, PoseSnapshot]


@dataclass(frozen=True)
class RecoveryPlan:
    target: str
    binding: RecoveryBinding
    waypoints: tuple[Mapping[str, PoseSnapshot], ...]
    current_gripper_commands: Mapping[str, float]
    budget: MotionBudget
    checked_requirements: frozenset[str]
    qualification_id: str | None


class RecoveryState:
    """Episode-owned bookkeeping; only a validated first native ACK publishes previous.

    Call finish after every admitted operation, including no-dispatch failures.
    Reset/close and uncertain ACKs clear both pending and published state. This
    object neither owns a robot nor calls reset/execute on one.
    """

    def __init__(self, binding: RecoveryBinding):
        if not isinstance(binding, RecoveryBinding):
            raise MotionIntentError(
                "invalid_motion_contract", "recovery requires an episode binding"
            )
        self._binding = binding
        self._pending = None
        self._previous = None
        self._closed = False
        self._uncertain = False

    @property
    def binding(self) -> RecoveryBinding:
        return self._binding

    def reset(self, binding: RecoveryBinding):
        if not isinstance(binding, RecoveryBinding):
            raise MotionIntentError("invalid_motion_contract", "reset requires an episode binding")
        self._binding = binding
        self._pending = None
        self._previous = None
        self._closed = False
        self._uncertain = False

    def clear_unknown(self):
        self._pending = None
        self._previous = None
        self._uncertain = True

    def resynchronize(self, binding: RecoveryBinding):
        """Caller must first obtain a fresh, validated backend state; no robot read here."""
        if self._closed:
            raise MotionIntentError("episode_closed", "recovery state is closed")
        if binding != self.binding:
            raise MotionIntentError(
                "stale_recovery_binding", "resynchronization cannot change episode identity"
            )
        self._pending = None
        self._previous = None
        self._uncertain = False

    def close(self):
        self.clear_unknown()
        self._closed = True

    def begin(
        self,
        binding: RecoveryBinding,
        measured_poses: Mapping[str, PoseSnapshot],
        *,
        recovery=False,
    ) -> RecoveryAdmission:
        if self._closed:
            raise MotionIntentError("episode_closed", "recovery state is closed")
        if self._uncertain:
            raise MotionIntentError(
                "execution_uncertain", "fresh backend resynchronization is required"
            )
        if binding != self.binding:
            raise MotionIntentError(
                "stale_recovery_binding", "episode/robot/frame/geometry changed"
            )
        if self._pending is not None:
            raise MotionIntentError(
                "motion_admission_in_progress", "one episode has one motion owner"
            )
        if type(recovery) is not bool:
            raise MotionIntentError("invalid_progress", "recovery must be boolean")
        poses = _poses(measured_poses)
        if set(poses) != set(binding.effector_ids):
            raise MotionIntentError("invalid_motion_contract", "bookmark effectors mismatch")
        admission = RecoveryAdmission(binding, poses)
        self._pending = (admission, recovery, False)
        return admission

    def acknowledge(self, admission: RecoveryAdmission, *, native_steps_executed: int):
        if self._pending is None or self._pending[0] is not admission:
            raise MotionIntentError("stale_motion_admission", "ACK has no current admission")
        if type(native_steps_executed) is not int or native_steps_executed < 1:
            raise MotionIntentError(
                "invalid_progress", "publishing previous requires a positive native ACK"
            )
        _, recovery, already = self._pending
        if not recovery and not already:
            self._previous = admission
        self._pending = (admission, recovery, True)

    def finish(self, admission: RecoveryAdmission):
        # Cleanup after unknown/reset/close must not mask the original failure.
        if self._pending is None:
            return False
        if self._pending[0] is not admission:
            raise MotionIntentError("stale_motion_admission", "operation has no current admission")
        self._pending = None
        return True

    def resolve(
        self,
        target: str,
        *,
        binding: RecoveryBinding,
        contract: MotionContract | None,
        current_gripper_commands: Mapping[str, float | None],
        budget: MotionBudget,
        verified_checks: frozenset[str] = frozenset(),
        backend_terminal=False,
    ) -> RecoveryPlan:
        if type(backend_terminal) is not bool or not isinstance(budget, MotionBudget):
            raise MotionIntentError(
                "invalid_motion_contract", "recovery requires a declared budget and terminal flag"
            )
        if backend_terminal:
            raise MotionIntentError(
                "episode_terminal", "recovery cannot restart a terminal episode"
            )
        if self._pending is not None:
            raise MotionIntentError(
                "motion_admission_in_progress", "finish current operation first"
            )
        if self._closed:
            raise MotionIntentError("episode_closed", "recovery state is closed")
        if self._uncertain:
            raise MotionIntentError(
                "execution_uncertain", "fresh backend resynchronization is required"
            )
        if binding != self.binding:
            raise MotionIntentError(
                "stale_recovery_binding", "episode/robot/frame/geometry changed"
            )
        if contract is None or binding.domain not in contract.motion_domains:
            raise MotionIntentError(
                "unsupported_recovery", "backend has not declared this motion domain"
            )
        if set(binding.effector_ids) - set(contract.effector_ids):
            raise MotionIntentError("unsupported_recovery", "effectors are not declared")
        if not isinstance(current_gripper_commands, Mapping):
            raise MotionIntentError(
                "gripper_command_unknown", "validated gripper command map is required"
            )
        raw = dict(current_gripper_commands)
        if set(raw) != set(contract.effector_ids) or any(v is None for v in raw.values()):
            raise MotionIntentError(
                "gripper_command_unknown",
                "hold requires current validated commands for every effector",
            )
        raw = {k: _number(v, "validated raw gripper command") for k, v in raw.items()}
        checked = frozenset(verified_checks)
        qualification_id = None
        if target == "previous":
            if self._previous is None or self._previous.binding != binding:
                raise MotionIntentError(
                    "previous_pose_unavailable", "no acknowledged non-recovery admission pose"
                )
            waypoints = (self._previous.poses,)
        elif target == "home":
            home = contract.homes.get(binding.domain)
            if home is None:
                raise MotionIntentError("unsupported_home", "backend has no qualified home route")
            if (home.frame, home.control_point, home.geometry_identity) != (
                binding.frame,
                binding.control_point,
                binding.geometry_identity,
            ):
                raise MotionIntentError(
                    "stale_home_geometry", "home belongs to another frame or geometry"
                )
            qualification_id = home.qualification_id
            if home.required_checks - checked:
                raise MotionIntentError(
                    "recovery_checks_unavailable", "required home feasibility checks are missing"
                )
            if any(set(p) != set(binding.effector_ids) for p in home.waypoints):
                raise MotionIntentError(
                    "unsupported_home", "home route does not match the requested effectors"
                )
            waypoints = home.waypoints
        else:
            raise MotionIntentError("unsupported_recovery", "choose home or previous")
        return RecoveryPlan(
            target, binding, waypoints, MappingProxyType(raw), budget, checked, qualification_id
        )
