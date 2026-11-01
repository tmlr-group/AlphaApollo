"""Constructed controllers verify nominal previews without simulator or model calls."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from alphaapollo.common.execution.robotics import BackendRobotEpisode, RobotAction
from alphaapollo.common.execution.robotics.pose import osc_action, osc_target_preview
from alphaapollo.reasoning.robotics import EpisodeInteraction
from tests.common.execution.robotics.test_control_arm import PoseEnv, _controller
from tests.common.execution.robotics.test_libero_backend import _backend, _context, _task
from tests.common.execution.robotics.test_robocasa_direct_pose import (
    _make_backend,
    _MobileEnvironment,
)
from tests.common.execution.robotics.test_robocasa_harness import context as _casa_context
from tests.common.execution.robotics.test_robocasa_harness import task as _casa_task


def _action(values):
    return RobotAction(kind="continuous", arguments={"values": values})


def _forbidden(*args, **kwargs):
    raise AssertionError("read-only preview reached simulator mutation or success oracle")


def test_preview_integrates_full_chunk_with_independent_rotation_reference():
    controller = _controller()
    initial = Rotation.from_euler("xyz", [0.2, -0.1, 0.3])
    actions = [[2.0, -0.5, 0, 0.2, 0.1, -0.3, 1.0]] * 50
    preview = osc_target_preview(
        controller,
        actions,
        current_position=[0.1, 0.2, 0.3],
        current_quaternion=initial.as_quat().tolist(),
    )
    assert preview["kind"] == "controller_targets"
    assert preview["frame"] == "world"
    assert len(preview["steps"]) == 50
    assert "Not forward kinematics" in preview["limitations"]
    expected = initial
    position = np.array([0.1, 0.2, 0.3])
    for step in preview["steps"]:
        position += [0.02, -0.01, 0]
        expected = Rotation.from_rotvec([0.08, 0.04, -0.12]) * expected
        assert step["position"] == pytest.approx(position)
        actual = Rotation.from_quat(step["quaternion_xyzw"])
        assert (actual * expected.inv()).magnitude() == pytest.approx(0, abs=1e-12)
        assert step["gripper_closed"] is True


def test_world_target_preview_inverts_same_live_osc_scaling_and_base_frame():
    controller = _controller()
    controller.input_ref_frame = "base"
    controller.origin_ori = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    initial = [0.0, 0.0, 0.0, 1.0]
    command = [0.5, -0.2, 0.1, 0.1, 0.2, -0.1, -1]
    step = osc_target_preview(
        controller, [command], current_position=[0.1, 0.2, 0.3], current_quaternion=initial
    )["steps"][0]
    rebuilt = osc_action(
        controller,
        **step,
        current_position=[0.1, 0.2, 0.3],
        current_quaternion=initial,
    )
    assert rebuilt == pytest.approx(command)
    assert step["gripper_closed"] is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_delta": False},
        {"impedance_mode": "variable"},
        {"_goal_update_mode": "desired"},
        {"output_min": np.zeros(6)},
        {"input_ref_frame": "camera"},
        {"position_limits": [[-1, -1, -1], [1, 1, 1]]},
    ],
)
def test_unsupported_controller_contract_is_rejected(overrides):
    controller = _controller()
    for name, value in overrides.items():
        setattr(controller, name, value)
    with pytest.raises(ValueError):
        osc_target_preview(
            controller,
            [[0, 0, 0, 0, 0, 0, 1]],
            current_position=[0, 0, 0],
            current_quaternion=[0, 0, 0, 1],
        )


@pytest.mark.parametrize("values", [[0] * 6, [0] * 8, [0] * 7, [float("nan")] * 7])
def test_bad_action_dimensions_and_ambiguous_gripper_fail(values):
    with pytest.raises(ValueError):
        osc_target_preview(
            _controller(),
            [values],
            current_position=[0, 0, 0],
            current_quaternion=[0, 0, 0, 1],
        )


def test_libero_attached_episode_preview_does_not_execute_reset_or_check_success(tmp_path):
    native = PoseEnv(succeeds_after=None)
    backend = _backend(native, tmp_path / "artifacts")
    task, context = _task(), _context()
    reset = backend.reset(task, context)
    interaction = EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=20,
    )
    episode = BackendRobotEpisode(
        backend=interaction.attach_backend(), task=task, reset_context=context
    )
    episode.reset()
    native.step = native.reset = native.check_success = _forbidden
    try:
        result = episode.preview_actions([_action([0.5, 0, 0, 0, 0, 0, 1])] * 50)
        assert result["steps"][-1]["position"] == pytest.approx([0.5, 0.1, 0.2])
        assert native.steps == 0
        assert native.actions == []
        assert episode.observe().proprioception.end_effector_position_m == (0.0, 0.1, 0.2)
    finally:
        episode.close()
        backend.close()


class _MeasuredBaseEnvironment(_MobileEnvironment):
    def reset(self):
        return {
            **super().reset(),
            "robot0_base_quat": Rotation.from_euler("z", 90, degrees=True).as_quat().tolist(),
        }


@pytest.fixture
def casa_preview(tmp_path, monkeypatch):
    native = _MeasuredBaseEnvironment()
    backend = _make_backend(native, tmp_path, monkeypatch)
    episode = BackendRobotEpisode(backend=backend, task=_casa_task(), reset_context=_casa_context())
    episode.reset()
    try:
        yield native, backend, episode
    finally:
        episode.close()


def _casa_action():
    return [0.2, 0, 0, 0, 0, 0.2, 1, 0, 0, 0, 0, 0]


def test_composite_preview_uses_measured_base_without_mutating_live_controller(casa_preview):
    native, _, episode = casa_preview
    controller = native.composite.part_controllers["right"]
    native.step = native.reset = native.check_success = _forbidden
    native.composite.update_state = native.composite.create_action_vector = _forbidden
    controller.set_goal_update_mode = _forbidden
    result = episode.preview_actions([_action(_casa_action())] * 3)
    assert result["steps"][-1]["position"] == pytest.approx([0.0, 0.13, 0.2])
    assert controller._goal_update_mode == "desired"
    assert np.array_equal(controller.origin_ori, np.eye(3))
    assert native.steps == 0 and native.actions == []
    assert "neutral base/torso" in result["limitations"]


@pytest.mark.parametrize("index,value", [(7, 0.1), (10, 0.1), (11, 0.5)])
def test_mobile_body_motion_and_desired_tracking_are_not_predicted(casa_preview, index, value):
    native, _, episode = casa_preview
    values = _casa_action()
    values[index] = value
    result = episode.preview_actions([_action(values)])
    assert result["kind"] == "mobile_commands"
    assert result["frame"] == "robot_base"
    assert result["steps"] == [
        {
            "arm_command": values[:6],
            "gripper_closed": values[6] >= 0.5,
            "base_command": dict(zip(("x", "y", "yaw"), values[7:10], strict=True)),
            "torso_command": values[10],
            "base_mode": values[11] >= 0.5,
        }
    ]
    assert "not a world-frame EEF trajectory" in result["limitations"]
    assert native.steps == 0 and native.actions == []


def test_preview_rejects_layouts_the_official_gym_cannot_represent(casa_preview):
    native, _, episode = casa_preview
    native.composite.name = "BASIC"
    native.action_dim = 11
    with pytest.raises(ValueError, match="HYBRID_MOBILE_BASE"):
        episode.preview_actions([_action(_casa_action())])


def test_mobile_preview_never_labels_world_arm_commands_as_base_frame(casa_preview):
    native, _, episode = casa_preview
    native.composite.part_controllers["right"].input_ref_frame = "world"
    values = _casa_action()
    values[7] = 0.1
    with pytest.raises(ValueError, match="robot-base OSC input frame"):
        episode.preview_actions([_action(values)])
    assert native.actions == []


@pytest.mark.parametrize("gripper,closed", [(0, False), (0.49, False), (0.5, True), (1, True)])
def test_preview_uses_gym_gripper_threshold(casa_preview, gripper, closed):
    _, _, episode = casa_preview
    values = _casa_action()
    values[6] = gripper
    result = episode.preview_actions([_action(values)])
    assert result["steps"][0]["gripper_closed"] is closed


def _frame_controller(**overrides):
    controller = _controller()
    attributes = {
        "input_type": "delta",
        "input_ref_frame": "base",
        "origin_ori": Rotation.from_euler("z", 90, degrees=True).as_matrix(),
        "impedance_mode": "fixed",
        "_goal_update_mode": "achieved",
        "output_max": np.array([0.05] * 3 + [0.5] * 3),
        "output_min": np.array([-0.05] * 3 + [-0.5] * 3),
        **overrides,
    }
    for name, value in attributes.items():
        setattr(controller, name, value)
    return controller


def _frame_action(controller):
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
    assert _frame_action(_frame_controller()) == pytest.approx([0, -0.4, 0, 0, -0.2, 0, -1])
    assert _frame_action(_frame_controller(input_ref_frame="world")) == pytest.approx(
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
        _frame_action(_frame_controller(**overrides))
