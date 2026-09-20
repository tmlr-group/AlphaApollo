"""Independent rotation checks for world-target to OSC-controller conversion."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from alphaapollo.common.execution.robotics.pose import osc_action


def _controller(**overrides):
    return SimpleNamespace(
        **{
            "name": "OSC_POSE",
            "input_type": "delta",
            "input_ref_frame": "base",
            "origin_ori": Rotation.from_euler("z", 90, degrees=True).as_matrix(),
            "impedance_mode": "fixed",
            "_goal_update_mode": "achieved",
            "output_max": np.array([0.05] * 3 + [0.5] * 3),
            "output_min": np.array([-0.05] * 3 + [-0.5] * 3),
            "input_max": 1,
            "input_min": -1,
            **overrides,
        }
    )


def _action(controller):
    current = Rotation.from_euler("xyz", [0.2, -0.3, 0.4])
    target = Rotation.from_rotvec([0.1, 0, 0]) * current
    return osc_action(
        controller,
        position=[1.02, 2, 3],
        quaternion_xyzw=target.as_quat().tolist(),
        gripper_closed=False,
        current_position=[1, 2, 3],
        current_quaternion=current.as_quat().tolist(),
    )


def test_world_targets_convert_translation_and_rotation_to_robot_base_frame():
    # A 90-degree base yaw maps world +x to controller -y for both errors.
    assert _action(_controller()) == pytest.approx([0, -0.4, 0, 0, -0.2, 0, -1])
    assert _action(_controller(input_ref_frame="world")) == pytest.approx(
        [0.4, 0, 0, 0.2, 0, 0, -1]
    )


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"input_type": "absolute"}, "delta OSC_POSE"),
        ({"impedance_mode": "variable"}, "fixed OSC impedance"),
        ({"_goal_update_mode": "desired"}, "achieved pose"),
        ({"input_ref_frame": "eef"}, "reference frame"),
        ({"origin_ori": None}, "base orientation"),
        ({"origin_ori": np.diag([-1, 1, 1])}, "base orientation"),
        ({"origin_ori": np.zeros((3, 3))}, "base orientation"),
    ],
)
def test_unsupported_controller_semantics_are_rejected(overrides, error):
    with pytest.raises(ValueError, match=error):
        _action(_controller(**overrides))
