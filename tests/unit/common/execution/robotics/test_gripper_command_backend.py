"""RoboDojo numeric EEF producer/consumer compatibility; no native SDK."""

from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime import RobotAction, RobotEpisodeStatus, RobotObservation
from alphaapollo.domains.robotics.runtime.backends.robodojo.control import Control
from alphaapollo.domains.robotics.runtime.backends.robodojo.kinematics import DualKinematics
from alphaapollo.domains.robotics.runtime.gripper_commands import (
    NUMERIC_GRIPPER_EEF_ACTION,
    NUMERIC_GRIPPER_EEF_KIND,
    NUMERIC_GRIPPER_PROTOCOL,
)


class ControlFixture(Control):
    def __init__(self, declared=True):
        self._status = RobotEpisodeStatus(False, False, None, None, 0)
        self._episode_id = "fixture"
        self._poisoned = False
        self.calls = []
        self._gripper_command_protocol = NUMERIC_GRIPPER_PROTOCOL if declared else None
        self._observation = RobotObservation(state={})
        self._client = SimpleNamespace(close=lambda: None)

    @property
    def steps_used(self):
        return self._status.episode_steps_used

    @property
    def success(self):
        return self._status.success

    def observe(self):
        return self._observation

    def grasp_geometry(self):
        return None

    def _convert_observation(self, value):
        return value

    def _active_request(self, op, **args):
        self.calls.append((op, args))
        if op.startswith("eef_joint_target"):
            values = []
            for name in ("left", "right"):
                target = args["targets"][name]
                grip = (
                    target["gripper_command"]
                    if op.endswith("_numeric")
                    else float(not target["gripper_closed"])
                )
                values.extend([0.0] * 6 + [grip])
            return {"action": values, "physical_steps": 0}
        if op == "chunk_step":
            values = np.asarray(args["actions"][0], dtype=np.float32).tolist()
            step = self.steps_used + 1
            return {
                "episode_id": "fixture",
                "step_id": step,
                "steps": [
                    {
                        "step_id": step,
                        "valid": True,
                        "executed_action": values,
                        "terminated": False,
                        "truncated": False,
                        "success": False,
                        "score": 0.0,
                    }
                ],
            }
        if op == "teacher_observation":
            return self._observation
        raise AssertionError(op)


def targets(field, left, right):
    return {
        name: {"position": [0.0, 0.0, 1.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], field: value}
        for name, value in (("left", left), ("right", right))
    }


def test_numeric_capability_only_advertised_for_feature_declared_worker():
    old = ControlFixture(False)
    new = ControlFixture(True)
    assert NUMERIC_GRIPPER_EEF_ACTION not in old.action_capabilities().semantic_actions
    assert old.gripper_command_specs() == ()
    assert NUMERIC_GRIPPER_EEF_ACTION in new.action_capabilities().semantic_actions
    assert [s.component_name for s in new.gripper_command_specs()] == [
        "left_gripper",
        "right_gripper",
    ]
    assert all(s.width_m_bounds is None for s in new.gripper_command_specs())


def test_numeric_rpc_preserves_fractional_commands_exactly_and_steps_once():
    backend = ControlFixture()
    t = backend.execute(
        RobotAction(NUMERIC_GRIPPER_EEF_KIND, {"targets": targets("gripper_command", 0.99867, 1.0)})
    )
    assert [op for op, _ in backend.calls] == [
        "eef_joint_target_numeric",
        "chunk_step",
        "teacher_observation",
    ]
    req = backend.calls[0][1]["targets"]
    assert req["left"]["gripper_command"] == 0.99867 and req["right"]["gripper_command"] == 1.0
    assert backend.calls[1][1]["actions"][0][6] == 0.99867
    assert t.steps_used == 1 and backend.steps_used == 1


@pytest.mark.parametrize("bad", [True, -0.001, 1.001, float("nan")])
def test_bad_numeric_input_rejected_before_any_rpc(bad):
    backend = ControlFixture()
    with pytest.raises(ValueError):
        backend.execute(
            RobotAction(NUMERIC_GRIPPER_EEF_KIND, {"targets": targets("gripper_command", bad, 1.0)})
        )
    assert backend.calls == [] and backend.steps_used == 0


def test_undeclared_old_worker_does_not_silently_use_boolean_rpc():
    backend = ControlFixture(False)
    with pytest.raises(ValueError, match="capability"):
        backend.execute(
            RobotAction(NUMERIC_GRIPPER_EEF_KIND, {"targets": targets("gripper_command", 1.0, 1.0)})
        )
    assert backend.calls == []


def test_original_boolean_eef_path_keeps_original_rpc_and_values():
    backend = ControlFixture(False)
    backend.execute(RobotAction("eef_pose", {"targets": targets("gripper_closed", False, True)}))
    assert backend.calls[0][0] == "eef_joint_target"
    assert backend.calls[0][1]["targets"]["left"]["gripper_closed"] is False
    assert (
        backend.calls[1][1]["actions"][0][6] == 1.0 and backend.calls[1][1]["actions"][0][13] == 0.0
    )


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def __getitem__(self, index):
        return Tensor(self.value[index])

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def kinematic_fixture():
    k = object.__new__(DualKinematics)
    k.robots = {
        name: SimpleNamespace(base_link="base", arm_joint_indices=list(range(6)))
        for name in ("left", "right")
    }
    robots = list(k.robots.values())
    pose = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    key = SimpleNamespace(data=SimpleNamespace(soft_joint_pos_limits=Tensor([[[-1.0, 1.0]] * 6])))
    k.manager = SimpleNamespace(
        robot_list=robots,
        robot_key=[key, key],
        get_link_pose=lambda *a, **kw: pose,
        get_joint=lambda *a: np.zeros((1, 6)),
        get_real_endpose=lambda *a: pose,
    )
    k.fk = {
        name: SimpleNamespace(
            matrix=lambda _: np.eye(4), target=lambda *a: np.arange(6, dtype=np.float32) * 0.01
        )
        for name in k.robots
    }
    return k


def test_kinematics_numeric_and_boolean_share_pose_math_not_gripper_coercion():
    k = kinematic_fixture()

    def req(field, a, b):
        return {
            name: {
                "position": [0.0, 0.0, 0.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                field: value,
            }
            for name, value in (("left", a), ("right", b))
        }

    numeric = k.target_numeric(req("gripper_command", 0.99867, 1.0))
    old = k.target(req("gripper_closed", True, False))
    assert numeric["physical_steps"] == old["physical_steps"] == 0
    assert numeric["action"][6] == 0.99867 and numeric["action"][13] == 1.0
    assert old["action"][6] == 0.0 and old["action"][13] == 1.0
    assert (
        numeric["action"][:6] == old["action"][:6]
        and numeric["action"][7:13] == old["action"][7:13]
    )
    with pytest.raises(ValueError):
        k.target_numeric(req("gripper_command", True, 1.0))
