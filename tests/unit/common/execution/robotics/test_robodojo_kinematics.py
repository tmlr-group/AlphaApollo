"""Robot-only IK bounds and FK agreement protect the retained control_arm path."""

from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime.backends.robodojo.kinematics import ArmFK, DualKinematics


@pytest.fixture
def robot(tmp_path):
    path = tmp_path / "robot.urdf"
    names = [f"joint{i}" for i in range(6)]
    path.write_text(
        '<robot name="test">'
        + "".join(
            f'<joint name="{name}" type="revolute"><parent link="link{i}"/>'
            f'<child link="link{i + 1}"/><axis xyz="0 0 1"/></joint>'
            for i, name in enumerate(names)
        )
        + "</robot>"
    )
    return path, names


def test_ik_bounds_each_joint_and_respects_limits(robot):
    path, names = robot
    fk = ArmFK(path, names, "link0", "link6")
    goal = np.eye(4)
    goal[:3, :3] = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]
    limits = np.tile([-0.005, 0.005], (6, 1))
    q = fk.target(np.zeros(6), limits, np.eye(4), goal)
    assert np.isfinite(q).all() and np.all(np.abs(q) <= 0.005)
    assert np.any(q != 0)


def test_dual_pose_projection_has_no_simulator_step_and_checks_measured_pose(robot):
    path, names = robot
    robots = [
        SimpleNamespace(
            type="target",
            arm_name=arm + "_arm",
            urdf_path=path,
            arm_joints_name=names,
            base_link="link0",
            ee_link_name="link6",
            arm_joint_indices=list(range(6)),
        )
        for arm in ("left", "right")
    ]

    class Limits:
        def __getitem__(self, key):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.tile([-1.0, 1.0], (6, 1))

    manager = SimpleNamespace(
        robot_list=robots,
        get_link_pose=lambda *a, **k: [[0, 0, 0, 1, 0, 0, 0]],
        get_real_endpose=lambda r: [np.array([0, 0, 0, 1, 0, 0, 0])],
        get_joint=lambda r: [np.zeros(6)],
        robot_key=[
            SimpleNamespace(data=SimpleNamespace(soft_joint_pos_limits=Limits())) for _ in robots
        ],
    )
    solver = DualKinematics(SimpleNamespace(robot_manager=manager))
    targets = {
        arm: dict(position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0], gripper_closed=arm == "left")
        for arm in ("left", "right")
    }
    result = solver.target(targets)
    assert result["physical_steps"] == 0
    assert result["action"][6] == 0 and result["action"][13] == 1
    manager.get_real_endpose = lambda r: [np.array([1, 0, 0, 1, 0, 0, 0])]
    with pytest.raises(ValueError, match="disagree"):
        solver.target(targets)


def test_reach_plan_predicts_stalls_without_moving(robot):
    path, names = robot
    fk = ArmFK(path, names, "link0", "link6")
    turn = np.eye(4)
    turn[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # 90 degrees about z
    shifted = np.eye(4)
    shifted[0, 3] = 0.1  # this chain only rotates in place

    wide = fk.plan(np.zeros(6), np.tile([-1.0, 1.0], (6, 1)), np.eye(4), [turn, shifted])
    tight = fk.plan(np.zeros(6), np.tile([-0.005, 0.005], (6, 1)), np.eye(4), [turn])

    assert wide[0]["reached"] and wide[0]["orientation_error_rad"] < 0.06
    # The second goal starts from the first one's joints and cannot be reached.
    assert not wide[1]["reached"] and wide[1]["position_error_m"] == pytest.approx(0.1, abs=1e-3)
    assert not tight[0]["reached"] and tight[0]["orientation_error_rad"] > 1.5
