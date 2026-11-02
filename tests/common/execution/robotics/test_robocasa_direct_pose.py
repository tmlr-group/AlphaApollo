"""Constructed RoboCasa composite controller contract; no MuJoCo installation.

The named layout and base-mode semantics follow robosuite's CompositeController
and HybridMobileBase at 5ce6643f3092639d08f7b0f90ed1c6a84f50552c. Native slices
are deliberately reordered so arm mapping cannot pass by assuming 7D actions.
"""

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics import BackendRobotEpisode, RobotAction
from alphaapollo.common.execution.robotics.backends.robocasa import RoboCasaBackend
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics import DirectPoseTool
from alphaapollo.common.execution.workspace import ArtifactStore
from tests.common.execution.robotics.test_robocasa_harness import Wrapper
from tests.common.execution.robotics.test_robocasa_harness import context as _context
from tests.common.execution.robotics.test_robocasa_harness import task as _task


class _Arm(SimpleNamespace):
    def set_goal_update_mode(self, mode):
        self._goal_update_mode = mode


class _Composite:
    name = "HYBRID_MOBILE_BASE"
    arms = ("right",)

    def __init__(self):
        arm = _Arm(
            name="OSC_POSE",
            control_dim=6,
            input_type="delta",
            input_ref_frame="base",
            impedance_mode="fixed",
            _goal_update_mode="desired",
            origin_ori=np.eye(3),
            input_min=-1,
            input_max=1,
            output_min=np.array([-0.05] * 3 + [-0.5] * 3),
            output_max=np.array([0.05] * 3 + [0.5] * 3),
        )
        self.part_controllers = {
            "base": SimpleNamespace(
                name="JOINT_VELOCITY",
                control_dim=3,
                impedance_mode="fixed",
                input_min=-1,
                input_max=1,
                output_min=-1,
                output_max=1,
            ),
            "torso": SimpleNamespace(
                name="JOINT_POSITION",
                control_dim=1,
                input_type="delta",
                impedance_mode="fixed",
                input_min=-1,
                input_max=1,
                output_min=-0.05,
                output_max=0.05,
            ),
            "right": arm,
            "right_gripper": SimpleNamespace(control_dim=2),
        }
        self.grippers = {"right_gripper": SimpleNamespace(dof=1)}
        self._action_split_indexes = {
            "base": (0, 3),
            "torso": (3, 4),
            "right": (4, 10),
            "right_gripper": (10, 11),
        }
        self.refresh_threads = []
        self.mapping_threads = []
        self.commands = []

    def update_state(self):
        self.refresh_threads.append(threading.get_ident())
        self.part_controllers["right"].origin_ori = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    def create_action_vector(self, commands):
        self.commands.append(commands)
        self.mapping_threads.append(threading.get_ident())
        result = np.zeros(11 + int(self.name == "HYBRID_MOBILE_BASE"))
        for part, values in commands.items():
            if part in self._action_split_indexes:
                start, end = self._action_split_indexes[part]
                result[start:end] = values
        if self.name == "HYBRID_MOBILE_BASE":
            result[-1] = commands.get("base_mode", -1)
        return result


class _MobileEnvironment:
    action_dim = 12

    def __init__(self):
        self.steps = 0
        self.composite = _Composite()
        self.robots = [
            SimpleNamespace(
                robot_model=SimpleNamespace(naming_prefix="robot0_"),
                arms=("right",),
                composite_controller=self.composite,
                create_action_vector=self.composite.create_action_vector,
            )
        ]
        self.actions = []
        self.step_threads = []

    def reset(self):
        self.steps = 0
        return {
            "robot0_base_pos": [0.0, 0.0, 0.0],
            "robot0_base_quat": [0.0, 0.0, 0.0, 1.0],
            "robot0_eef_pos": [0.0, 0.1, 0.2],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
        }

    def step(self, action):
        self.actions.append(action.copy())
        self.step_threads.append(threading.get_ident())
        self.steps += 1
        return (
            {
                "robot0_eef_pos": [0.01 * self.steps, 0.1, 0.2],
                "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
            },
            0,
            False,
            {},
        )


class _MobileWrapper(Wrapper):
    """Constructed Gym mapping at the pinned revision; native slices are reordered."""

    def __init__(self, native):
        super().__init__()
        self.unwrapped.env = native
        self.raw = {}

    def observation(self):
        from scipy.spatial.transform import Rotation

        base = Rotation.from_quat(self.raw["robot0_base_quat"])
        position = np.asarray(self.raw["robot0_eef_pos"]) - self.raw["robot0_base_pos"]
        return {
            **super().observation(),
            "state.base_position": np.asarray(self.raw["robot0_base_pos"]),
            "state.base_rotation": base.as_quat(),
            "state.end_effector_position_relative": base.inv().apply(position),
            "state.end_effector_rotation_relative": (
                base.inv() * Rotation.from_quat(self.raw["robot0_eef_quat"])
            ).as_quat(),
        }

    def reset(self, seed=None):
        self.raw = self.unwrapped.env.reset()
        return super().reset(seed=seed)

    def step(self, named):
        native = self.unwrapped.env
        commands = {
            "right": np.concatenate(
                (named["action.end_effector_position"], named["action.end_effector_rotation"])
            ),
            "right_gripper": -1 if named["action.gripper_close"][0] < 0.5 else 1,
            "base": named["action.base_motion"][:3],
            "torso": named["action.base_motion"][3:],
        }
        values = np.zeros(native.action_dim)
        for part, (start, end) in native.composite._action_split_indexes.items():
            values[start:end] = commands[part]
        values[-1] = -1 if named["action.control_mode"][0] < 0.5 else 1
        raw, _, _, _ = native.step(values)
        self.raw.update(raw)
        result = super().step(named)
        assert self.steps == native.steps
        return result


def _make_backend(native, tmp_path, monkeypatch):
    upstream = pytest.importorskip("vla_eval.benchmarks.robocasa365.benchmark")
    from alphaapollo.common.execution.robotics.backends.robocasa.protocol import Benchmark

    monkeypatch.setattr(upstream, "_task_horizon", lambda name: 4)
    monkeypatch.setattr(
        upstream,
        "_task_registry",
        lambda: {"atomic_seen": ["CoffeeSetupMug"], "composite_seen": [], "composite_unseen": []},
    )
    monkeypatch.setattr(Benchmark, "_make_env", lambda self, name: _MobileWrapper(native))
    return RoboCasaBackend(
        factory=Benchmark,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"fixture image",
    )


@pytest.fixture
def mobile_episode(tmp_path, monkeypatch):
    env = _MobileEnvironment()
    backend = _make_backend(env, tmp_path, monkeypatch)
    episode = BackendRobotEpisode(backend=backend, task=_task(), reset_context=_context())
    episode.reset()
    try:
        yield env, backend, episode
    finally:
        episode.close()


def _pose():
    return RobotAction(
        kind="eef_pose",
        arguments={
            "position": [0.02, 0.1, 0.2],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "gripper_closed": True,
        },
    )


def test_native_capabilities_match_robocasa_adapter_but_refuse_libero_primitives(mobile_episode):
    from alphaapollo.common.execution.robotics.protocol import (
        match_action_capabilities,
        vla_action_requirements,
    )
    from alphaapollo.common.execution.tools.robotics import PRIMITIVE_ACTION_REQUIREMENTS
    from alphaapollo.common.generation.vla.adapters.robocasa_openpi import RoboCasaOpenPIAdapter

    env, backend, episode = mobile_episode
    capabilities = backend.action_capabilities()
    assert match_action_capabilities(
        vla_action_requirements(RoboCasaOpenPIAdapter), capabilities
    ).compatible
    assert not match_action_capabilities(PRIMITIVE_ACTION_REQUIREMENTS, capabilities).compatible
    assert episode.action_capabilities() == capabilities
    assert env.actions == []
    env.composite.part_controllers["right"].input_type = "absolute"
    with pytest.raises(ValueError, match="delta OSC_POSE"):
        backend.action_capabilities()


def test_closed_loop_move_uses_mobile_semantic_mapping_without_moving_base(mobile_episode):
    from alphaapollo.common.execution.tools.robotics import (
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )

    env, _, episode = mobile_episode
    executor = RoboticsToolExecutor(
        build_robotics_tool_executors(episode=episode, tool_ids=("move_to",)),
        enforce_action_capabilities=True,
    )
    response = executor.execute(
        ToolRequest(
            call_id="servo",
            tool_id="move_to",
            arguments={
                "x": 0.03,
                "y": 0.1,
                "z": 0.2,
                "max_steps": 3,
                "hold_gripper_closed": True,
            },
        ),
        ExecutionContext(session_id="servo"),
    )
    payload = json.loads(response.stdout)
    assert response.exit_code == 0, payload
    assert env.actions
    assert payload["simulator_steps_executed"] == len(env.actions)
    for action in env.actions:
        np.testing.assert_array_equal(action[:4], np.zeros(4))
        assert action[10] == 1  # gripper remains closed
        assert action[-1] == -1  # arm-only controller mode
    assert episode.gripper_command() is True


def test_mobile_composite_maps_named_arm_and_holds_base_on_simulator_thread(mobile_episode):
    env, _, episode = mobile_episode
    result = DirectPoseTool(episode).execute(
        ToolRequest(
            call_id="move",
            tool_id="control_arm",
            arguments={
                **json.loads(json.dumps(dict(_pose().arguments))),
                "steps": 10,
                "episode_steps_used": 0,
                "reason": "approach",
            },
        ),
        ExecutionContext(session_id="fixture"),
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)["simulator_steps_executed"] == 2
    assert episode.status().success is True
    assert len(env.actions) == 2
    # The refreshed controller base is rotated 90 degrees from world coordinates.
    assert [action[5] for action in env.actions] == pytest.approx([-0.4, -0.2])
    for action in env.actions:
        assert action[:4].tolist() == [0, 0, 0, 0]
        assert action[10] == 1
        assert action[11] == -1
        assert action[[4, 6, 7, 8, 9]].tolist() == [0] * 5
    assert env.composite.part_controllers["right"]._goal_update_mode == "achieved"
    assert env.composite.refresh_threads == env.composite.mapping_threads == env.step_threads
    assert env.step_threads[0] != threading.get_ident()


def test_basic_composite_is_rejected_before_gym_can_drop_its_mode(mobile_episode):
    env, backend, _ = mobile_episode
    env.composite.name = "BASIC"
    env.action_dim = 11
    with pytest.raises(RobotProtocolError, match="HYBRID_MOBILE_BASE"):
        backend.execute(_pose())
    assert env.actions == []


@pytest.mark.parametrize(
    "fault",
    [
        "bimanual",
        "multiple_robots",
        "whole_body",
        "absolute_torso",
        "variable_torso",
        "offset_base",
        "unknown_part",
        "wide_gripper",
        "overlapping_slices",
        "wrong_dimension",
        "ignored_gripper",
        "absolute_arm",
        "missing_pose",
    ],
)
def test_unsupported_mobile_control_never_steps(mobile_episode, fault):
    env, backend, _ = mobile_episode
    composite = env.composite
    if fault == "bimanual":
        env.robots[0].arms = ("right", "left")
    elif fault == "multiple_robots":
        env.robots *= 2
    elif fault == "whole_body":
        composite.name = "WHOLE_BODY_COMPOSITE"
    elif fault == "absolute_torso":
        composite.part_controllers["torso"].input_type = "absolute"
    elif fault == "variable_torso":
        composite.part_controllers["torso"].impedance_mode = "variable"
    elif fault == "offset_base":
        composite.part_controllers["base"].output_min = 0
    elif fault == "unknown_part":
        composite.part_controllers["head"] = SimpleNamespace(control_dim=1)
        composite._action_split_indexes["head"] = (11, 12)
    elif fault == "wide_gripper":
        composite.grippers["right_gripper"].dof = 2
    elif fault == "overlapping_slices":
        composite._action_split_indexes["right"] = (3, 9)
    elif fault == "wrong_dimension":
        env.action_dim = 13
    elif fault == "ignored_gripper":
        env.robots[0].create_action_vector = lambda commands: np.zeros(12)
    elif fault == "absolute_arm":
        composite.part_controllers["right"].input_type = "absolute"
    elif fault == "missing_pose":
        backend._observation = backend._convert_observation(
            {},
            task=_task(),
            cameras={},
            environment=None,
            environment_metadata={"environment": {}},
        )
    with pytest.raises(RobotProtocolError):
        backend.execute(_pose())
    assert env.actions == []
    assert backend.steps_used == 0
