"""Candidate target-step profiles and reset-scoped EEF return declarations.

No physical frequency, safe-home or collision assertion belongs to these facts.
The reset reference is captured from the public arm measurement at step zero,
never inferred from configuration, object state or a later tool admission.
"""

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from alphaapollo.domains.robotics.runtime.motion_declaration import RecoveryCheckEvidence
from alphaapollo.domains.robotics.runtime.motion_intent import (
    HomeRoute,
    PoseSnapshot,
    ServoLimits,
    ToolOrientation,
)
from alphaapollo.domains.robotics.runtime.pose import local_to_world, quaternion, rotation_error


def target_step_profiles():
    """Use existing standard/precision target caps, not an invented speed/Hz."""
    return MappingProxyType(
        {
            "free": ServoLimits(0.03, 0.125, 0.01, 0.02, 20),
            "approach": ServoLimits(0.01, 0.05, 0.005, 0.02, 20),
            "precise": ServoLimits(0.01, 0.05, 0.005, 0.02, 20),
        }
    )


@dataclass(frozen=True)
class ResetMotionReference:
    generation: str
    geometry_identity: str
    frame: str
    poses: Mapping[str, PoseSnapshot]
    quaternions: Mapping[str, tuple[float, float, float, float]]


def capture_reset_reference(observation, *, generation, geometry, native_step):
    """Return no qualification on missing/invalid frame or nonzero native step."""
    if native_step != 0 or not generation or geometry is None:
        return None
    poses, quaternions = {}, {}
    try:
        arms = observation.state["arms"]
        frames = set()
        for name in geometry.arm_names:
            state = arms[name]
            frames.add(state["end_effector_frame"])
            q = tuple(float(v) for v in quaternion(state["end_effector_quaternion_xyzw"]))
            poses[name] = PoseSnapshot(
                tuple(state["end_effector_position_m"]),
                ToolOrientation(
                    tuple(float(v) for v in local_to_world(geometry.approach_axis_local, q)),
                    tuple(float(v) for v in local_to_world(geometry.jaw_axis_local, q)),
                ),
            )
            quaternions[name] = tuple(float(v) for v in q)
        if frames != {"environment_origin"}:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return ResetMotionReference(
        generation,
        geometry.profile_id,
        "environment_origin",
        MappingProxyType(poses),
        MappingProxyType(quaternions),
    )


def reset_return_routes(reference):
    if reference is None:
        return ()
    suffix = hashlib.sha256(reference.generation.encode()).hexdigest()[:16]
    return tuple(
        HomeRoute(
            "eef_pose",
            "arx_x5.reset_eef_return.candidate.v1." + suffix + "." + name,
            reference.frame,
            "eef_link",
            reference.geometry_identity,
            ({name: pose},),
            required_checks=frozenset(
                {"same_reset_generation", "bounded_reset_return", "other_effectors_at_reset"}
            ),
            semantics=(
                "Return only the selected eef_link to its public measured native-step-zero "
                "pose in this reset generation/environment_origin. Admission requires distance "
                "<=0.03m and orientation error<=0.125rad from that reference; other effectors "
                "must remain within 0.005m/0.02rad of their reset poses. Hold current raw "
                "gripper commands. This is not a configured or globally safe home, path or "
                "collision certificate."
            ),
        )
        for name, pose in reference.poses.items()
    )


def reset_return_checks(reference, *, generation, route, observation, native_step):
    """Typed public-measurement preconditions, never a collision/path certificate."""
    checks = dict.fromkeys(route.required_checks)
    checks["same_reset_generation"] = bool(
        reference is not None
        and reference.generation == generation
        and reference.geometry_identity == route.geometry_identity
        and route in reset_return_routes(reference)
    )
    if checks["same_reset_generation"]:
        selected = set(route.waypoints[0])
        other, bounded = [], []
        for name, reset_pose in reference.poses.items():
            state = observation.arms.get(name)
            if (
                state is None
                or state.end_effector_frame != reference.frame
                or state.end_effector_position_m is None
                or state.end_effector_quaternion_xyzw is None
            ):
                (bounded if name in selected else other).append(None)
                continue
            try:
                distance = math.dist(state.end_effector_position_m, reset_pose.position_m)
                angle = float(
                    np.linalg.norm(
                        rotation_error(
                            reference.quaternions[name], state.end_effector_quaternion_xyzw
                        )
                    )
                )
                if not math.isfinite(distance) or not math.isfinite(angle):
                    (bounded if name in selected else other).append(None)
                    continue
                if name in selected:
                    bounded.append(distance <= 0.03 and angle <= 0.125)
                else:
                    other.append(distance <= 0.005 and angle <= 0.02)
            except (TypeError, ValueError):
                (bounded if name in selected else other).append(None)

        def conjunction(values):
            return False if any(v is False for v in values) else None if None in values else True

        checks["bounded_reset_return"] = conjunction(bounded)
        checks["other_effectors_at_reset"] = conjunction(other)
    return RecoveryCheckEvidence(
        route.qualification_id,
        route.geometry_identity,
        route.frame,
        route.control_point,
        native_step,
        checks,
    )
