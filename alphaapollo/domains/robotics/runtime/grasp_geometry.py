"""Optional backend-qualified parallel-jaw geometry; no robot-specific fallback."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from alphacore.environments.robotics.protocol import (
    EEF_POSE_NAMED_ARMS_ACTION,
    require_action_capabilities,
)
from alphacore.environments.robotics.schemas import RobotActionRequirements

from alphaapollo.domains.robotics.runtime.pose import vector

PARALLEL_JAW_GRASP = "grasp:calibrated_parallel_jaw.v1"
GRASP_REQUIREMENTS = RobotActionRequirements(
    source="calibrated parallel-jaw grasp",
    semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION, PARALLEL_JAW_GRASP}),
)


@dataclass(frozen=True)
class ParallelJawGraspGeometry:
    """Uniform grippers on explicitly named arms, in environment_origin poses.

    Values describe a backend-qualified approach policy, not collision clearance,
    reachability or a promise of retention. A backend must qualify its own values
    before advertising PARALLEL_JAW_GRASP. No task labels or hidden state belong here.
    """

    profile_id: str
    arm_names: tuple[str, ...]
    camera: str
    tool_point_local_m: tuple[float, float, float]
    approach_axis_local: tuple[float, float, float]
    jaw_axis_local: tuple[float, float, float]
    up_world: tuple[float, float, float]
    preferred_forward_world: tuple[float, float, float]
    approach_angles_deg: tuple[float, ...]
    span_limits_m: tuple[float, float]
    planning_opening_m: float
    gripper_steps: int
    opening_clearance_m: float
    pregrasp_clearance_m: float
    test_lift_m: float
    position_tolerance_m: float
    max_edge_tilt_deg: float
    empty_jaw_gap_m: float
    empty_min_width_m: float
    stationary_tolerance_m: float

    def __post_init__(self):
        for name in ("profile_id", "camera"):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
                raise ValueError(f"{name} must be a public identifier")
        if not isinstance(self.arm_names, (tuple, list)):
            raise ValueError("arm_names must be a sequence of public identifiers")
        arms = tuple(self.arm_names)
        if (
            not arms
            or len(set(arms)) != len(arms)
            or any(
                not isinstance(a, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", a)
                for a in arms
            )
        ):
            raise ValueError("arm_names must contain unique public identifiers")
        object.__setattr__(self, "arm_names", arms)
        for name in (
            "tool_point_local_m",
            "approach_axis_local",
            "jaw_axis_local",
            "up_world",
            "preferred_forward_world",
        ):
            v = vector(getattr(self, name), 3, name)
            if name != "tool_point_local_m" and not np.isclose(np.linalg.norm(v), 1, atol=1e-6):
                raise ValueError(f"{name} must be a unit vector")
            object.__setattr__(self, name, tuple(float(x) for x in v))
        for a, b in (
            ("approach_axis_local", "jaw_axis_local"),
            ("up_world", "preferred_forward_world"),
        ):
            if abs(np.dot(getattr(self, a), getattr(self, b))) > 1e-6:
                raise ValueError(f"{a} and {b} must be perpendicular")
        angles = tuple(self.approach_angles_deg)
        if not 1 <= len(angles) <= 2 or len(set(angles)) != len(angles):
            raise ValueError("approach_angles_deg requires one or two distinct approaches")
        for angle in angles:
            if type(angle) not in (int, float) or not math.isfinite(angle) or not 0 < angle < 90:
                raise ValueError("approach angles must be finite degrees between zero and 90")
        object.__setattr__(self, "approach_angles_deg", angles)
        limits = tuple(vector(self.span_limits_m, 2, "span_limits_m"))
        object.__setattr__(self, "span_limits_m", limits)
        for name in (
            "planning_opening_m",
            "opening_clearance_m",
            "pregrasp_clearance_m",
            "test_lift_m",
            "position_tolerance_m",
            "max_edge_tilt_deg",
            "empty_jaw_gap_m",
            "empty_min_width_m",
            "stationary_tolerance_m",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < limits[0] < limits[1] <= self.planning_opening_m:
            raise ValueError("span_limits_m must fit the qualified opening")
        if not 0 < self.max_edge_tilt_deg < 90:
            raise ValueError("max_edge_tilt_deg must be below 90")
        if type(self.gripper_steps) is not int or self.gripper_steps <= 0:
            raise ValueError("gripper_steps must be a positive integer")

    def orientation(self, approach, jaw):
        """Map declared local axes to measured world directions, xyzw."""
        from scipy.spatial.transform import Rotation

        x = vector(approach, 3, "approach")
        y = vector(jaw, 3, "jaw")
        if min(np.linalg.norm(x), np.linalg.norm(y)) < 1e-6:
            raise ValueError("approach and jaw directions must be non-zero")
        x /= np.linalg.norm(x)
        y /= np.linalg.norm(y)
        if abs(np.dot(x, y)) > 0.05:
            raise ValueError("approach and jaw directions must be perpendicular")
        y -= x * np.dot(x, y)
        y /= np.linalg.norm(y)
        local = np.column_stack(
            (
                self.approach_axis_local,
                self.jaw_axis_local,
                np.cross(self.approach_axis_local, self.jaw_axis_local),
            )
        )
        world = np.column_stack((x, y, np.cross(x, y)))
        return Rotation.from_matrix(world @ local.T).as_quat().tolist()


def read_grasp_geometry(episode, *, observation=None):
    """Refuse unsupported episodes before sampling depth or dispatching motion."""
    from alphaapollo.domains.robotics.runtime import read_robot_action_capabilities

    require_action_capabilities(GRASP_REQUIREMENTS, read_robot_action_capabilities(episode))
    read = getattr(episode, "grasp_geometry", None)
    geometry = read() if callable(read) else None
    if not isinstance(geometry, ParallelJawGraspGeometry):
        raise ValueError("episode must provide qualified parallel-jaw grasp geometry")
    observation = episode.observe() if observation is None else observation
    if set(geometry.arm_names) != set(observation.arms):
        raise ValueError("grasp geometry arms are absent from the current observation")
    if any(state.end_effector_frame != "environment_origin" for state in observation.arms.values()):
        raise ValueError("grasp requires measured environment_origin arm poses")
    if geometry.camera not in {view.name for view in observation.rgb_views}:
        raise ValueError("grasp camera is absent from the current public observation")
    return geometry
