"""Robot geometry must be explicit; absent depth is not a grasp capability."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from alphacore.environments.robotics.protocol import (
    EEF_POSE_NAMED_ARMS_ACTION,
    ActionCapabilityError,
)
from alphacore.environments.robotics.schemas import RobotActionCapabilities
from scipy.spatial.transform import Rotation

from alphaapollo.domains.robotics.runtime.backends.robodojo.control import Control
from alphaapollo.domains.robotics.runtime.backends.robodojo.grasp_geometry import X5_GRASP_GEOMETRY
from alphaapollo.domains.robotics.runtime.grasp_geometry import (
    PARALLEL_JAW_GRASP,
    read_grasp_geometry,
)
from alphaapollo.domains.robotics.runtime.pose import x5_orientation


@pytest.mark.parametrize("angle", [55, 80])
def test_qualified_x5_axes_preserve_component_orientation(angle):
    t = np.radians(angle)
    approach = [0, float(np.cos(t)), -float(np.sin(t))]
    assert X5_GRASP_GEOMETRY.orientation(approach, [-1, 0, 0]) == pytest.approx(
        x5_orientation(approach, [-1, 0, 0]), abs=1e-14
    )


def test_alternate_robot_axes_and_single_named_arm():
    geometry = replace(
        X5_GRASP_GEOMETRY,
        profile_id="single_tool.v1",
        arm_names=("manipulator",),
        camera="overhead",
        approach_axis_local=(0, 0, 1),
        jaw_axis_local=(1, 0, 0),
        tool_point_local_m=(0, 0, 0.12),
    )
    rotation = Rotation.from_quat(geometry.orientation([0, 1, 0], [-1, 0, 0]))
    assert rotation.apply(geometry.approach_axis_local) == pytest.approx([0, 1, 0])
    assert rotation.apply(geometry.jaw_axis_local) == pytest.approx([-1, 0, 0])
    episode = SimpleNamespace(
        action_capabilities=lambda: RobotActionCapabilities(
            semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION, PARALLEL_JAW_GRASP})
        ),
        grasp_geometry=lambda: geometry,
        observe=lambda: SimpleNamespace(
            arms={"manipulator": SimpleNamespace(end_effector_frame="environment_origin")},
            rgb_views=(SimpleNamespace(name="overhead"),),
        ),
    )
    assert read_grasp_geometry(episode) == geometry
    episode.observe = lambda: SimpleNamespace(arms={}, rgb_views=())
    with pytest.raises(ValueError, match="arms are absent"):
        read_grasp_geometry(episode)


@pytest.mark.parametrize(
    "fields",
    [
        {"gripper_steps": True},
        {"planning_opening_m": float("nan")},
        {"span_limits_m": (0.1, 0.2)},
        {"jaw_axis_local": (1, 0, 0)},
        {"approach_axis_local": (0, 0, 0)},
        {"arm_names": "left"},
        {"approach_angles_deg": (55, 55)},
        {"up_world": (False, 0, 1)},
    ],
)
def test_malformed_geometry_refuses_before_use(fields):
    with pytest.raises(ValueError):
        replace(X5_GRASP_GEOMETRY, **fields)


def test_missing_capability_never_calls_geometry_or_observation():
    def forbidden():
        pytest.fail("unsupported geometry must be refused before reading the episode")

    episode = SimpleNamespace(
        action_capabilities=lambda: RobotActionCapabilities(
            semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION})
        ),
        grasp_geometry=forbidden,
        observe=forbidden,
    )
    with pytest.raises(ActionCapabilityError, match="grasp:calibrated_parallel_jaw"):
        read_grasp_geometry(episode)


@pytest.mark.parametrize(
    "depth,calibration,qualified",
    [
        (False, True, False),
        (True, False, False),
        (True, True, True),
        (False, False, False),
    ],
)
def test_backend_requires_current_depth_and_calibration(depth, calibration, qualified):
    backend = Control()
    backend.observe = lambda: SimpleNamespace(
        backend_metadata={
            "metric_depth_cameras": ("fixed_camera",) if depth else (),
            "environment": {"cameras": {"fixed_camera": {}} if calibration else {}},
        }
    )
    assert (backend.grasp_geometry() is not None) is qualified
    assert (PARALLEL_JAW_GRASP in backend.action_capabilities().semantic_actions) is qualified
