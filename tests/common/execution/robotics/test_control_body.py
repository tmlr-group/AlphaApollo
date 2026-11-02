"""Constructed mobile-body contract through the real tool/Episode/Gym mapping."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.environment.robotics.projection import direct_pose_proprioception
from alphaapollo.common.execution.robotics import BackendRobotEpisode, RobotAction
from alphaapollo.common.execution.robotics.body import BODY_COMMAND_ACTION
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics.control_body import DirectBodyTool
from tests.common.execution.robotics.test_robocasa_direct_pose import (
    _make_backend,
    _MobileEnvironment,
    _pose,
)
from tests.common.execution.robotics.test_robocasa_harness import context, task


@pytest.fixture
def mobile(tmp_path, monkeypatch):
    native = _MobileEnvironment()
    torso = native.composite.part_controllers["torso"]
    torso.joint_index = [0]
    torso.qpos_index = [0]
    torso.sim = SimpleNamespace(
        model=SimpleNamespace(
            jnt_type=np.array([2]), jnt_limited=np.array([1]), jnt_range=np.array([[0.0, 0.5]])
        ),
        data=SimpleNamespace(qpos=np.array([0.2])),
    )
    backend = _make_backend(native, tmp_path, monkeypatch)
    episode = BackendRobotEpisode(backend=backend, task=task(), reset_context=context())
    episode.reset()
    try:
        yield native, backend, episode
    finally:
        episode.close()


def request(**overrides):
    return ToolRequest(
        call_id="body",
        tool_id="control_body",
        arguments={
            "base_command": {"x": 0.2, "y": -0.1, "yaw": 0.3},
            "torso_command": 0.1,
            "gripper_closed": True,
            "steps": 1,
            "episode_steps_used": 0,
            "reason": "move closer to the work surface",
            **overrides,
        },
    )


def test_reviewed_session_binds_body_to_the_same_proposal_owner(mobile, monkeypatch):
    from alphaapollo.common.execution.robotics import RobotResetResult
    from alphaapollo.common.execution.tools import robotics as tools
    from alphaapollo.common.execution.tools.robotics.review import ReviewedVLAControl
    from alphaapollo.reasoning.robotics import EpisodeInteraction, RuntimeAgentEpisodeRunner
    from alphaapollo.reasoning.robotics.methods._agentic.session import AgentEpisode

    _, backend, _ = mobile
    robot_task, reset_context = task(), context()
    # The fixture already reset episode 0; the task stream must not reset it twice.
    reset = RobotResetResult(observation=backend.observe())
    interaction = EpisodeInteraction(
        backend=backend,
        task=robot_task,
        reset_context=reset_context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=4,
    )
    session = RuntimeAgentEpisodeRunner(
        adapter=SimpleNamespace(infer=lambda **kwargs: None),
        load_artifact=lambda ref: b"",
        system_prompt="Review the proposal before correcting the mobile body.",
        prediction_horizon=50,
        replan_steps=5,
        max_vla_actions=15,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=None,
        tool_ids=("control_arm", "control_body", "vla_act"),
        vla_review=True,
    )
    assert {spec.tool_id for spec in session.tool_specs()} == {
        "control_arm",
        "control_body",
        "vla_act",
    }
    build = tools.build_robotics_tool_executors
    owners = {}

    def capture(**kwargs):
        owners.update(kwargs["overrides"])
        return build(**kwargs)

    monkeypatch.setattr(tools, "build_robotics_tool_executors", capture)
    stage = AgentEpisode(session, interaction)
    try:
        stage._build_environment()
        assert isinstance(owners["control_body"], ReviewedVLAControl)
        assert owners["control_body"] is owners["control_arm"] is owners["vla_act"]
    finally:
        stage.close()


def test_body_maps_all_axes_and_mode_on_owner_thread_and_exposes_measurements(mobile):
    native, backend, episode = mobile
    assert BODY_COMMAND_ACTION in episode.action_capabilities().semantic_actions
    feedback = direct_pose_proprioception(episode.observe())
    assert feedback["torso_joint_positions_m"] == [0.2]
    assert feedback["torso_joint_limits_m"] == [0.0, 0.5]
    assert feedback["base_position_m"] == [0, 0, 0]
    result = DirectBodyTool(episode).execute(request(), ExecutionContext(session_id="body"))
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["simulator_steps_executed"] == 1
    assert json.loads(result.stdout)["stop_reason"] == "command_completed"
    assert json.loads(result.stdout)["command_completed"] is True
    # Reordered native slices ensure this exercises Gym's named mapping.
    assert native.actions[0] == pytest.approx([0.2, -0.1, 0.3, 0.1, *([0.0] * 6), 1, 1])
    assert native.step_threads == native.composite.mapping_threads
    backend.execute(_pose())
    assert native.actions[1][:4] == pytest.approx([0, 0, 0, 0])
    assert native.actions[1][-1] == -1


@pytest.mark.parametrize(
    "override",
    [
        {"base_command": {"x": True, "y": 0, "yaw": 0}},
        {"base_command": {"x": 1.01, "y": 0, "yaw": 0}},
        {"base_command": {"x": 0, "y": 0}},
        {"torso_command": 1.1},
        {"steps": True},
        {"steps": 11},
        {"gripper_closed": 1},
        {"episode_steps_used": 1},
        {"reason": ""},
    ],
)
def test_invalid_or_stale_body_call_never_steps(mobile, override):
    native, _, episode = mobile
    result = DirectBodyTool(episode).execute(
        request(**override), ExecutionContext(session_id="body")
    )
    assert result.exit_code != 0
    assert native.actions == []


def test_body_budget_and_replay(mobile):
    native, _, episode = mobile
    tool = DirectBodyTool(episode)
    result = tool.execute(request(steps=10), ExecutionContext(session_id="body", max_steps=1))
    assert result.exit_code == 0
    assert json.loads(result.stdout)["stop_reason"] == "step_limit"
    assert json.loads(result.stdout)["command_completed"] is False
    assert len(native.actions) == 1
    assert tool.execute(request(), ExecutionContext(session_id="body")).exit_code != 0
    assert len(native.actions) == 1


def test_outward_torso_target_is_refused_but_inward_target_is_allowed(mobile):
    native, backend, _ = mobile
    native.composite.part_controllers["torso"].sim.data.qpos[0] = 0.499
    payload = {
        key: request().arguments[key] for key in ("base_command", "torso_command", "gripper_closed")
    }
    with pytest.raises(Exception, match="torso joint limits"):
        backend.execute(RobotAction(kind="body_command", arguments=payload))
    assert native.actions == []
    backend.execute(RobotAction(kind="body_command", arguments={**payload, "torso_command": -0.1}))
    assert len(native.actions) == 1


def test_torso_limit_is_rechecked_after_each_native_step(mobile, monkeypatch):
    native, _, episode = mobile
    torso = native.composite.part_controllers["torso"]
    step = native.step

    def reach_limit(action):
        result = step(action)
        torso.sim.data.qpos[0] = 0.5
        return result

    monkeypatch.setattr(native, "step", reach_limit)
    result = DirectBodyTool(episode).execute(request(steps=5), ExecutionContext(session_id="body"))
    assert result.exit_code != 0
    assert "torso joint limits" in result.stdout
    assert len(native.actions) == 1
    assert episode.status().episode_steps_used == 1


def test_navigation_dispatches_real_mobile_mapping_and_preserves_grip(mobile):
    from alphaapollo.common.execution.tools.robotics import (
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )

    native, _, episode = mobile
    executor = RoboticsToolExecutor(
        build_robotics_tool_executors(episode=episode, tool_ids=["control_body", "navigate_to"]),
        enforce_action_capabilities=True,
    )
    context = ExecutionContext(session_id="navigation", max_steps=1)
    assert executor.execute(request(steps=1), context).exit_code == 0
    response = executor.execute(
        ToolRequest(
            call_id="waypoint",
            tool_id="navigate_to",
            arguments={"x": 0.1, "y": 0.0, "episode_steps_used": 1},
        ),
        context,
    )
    result = json.loads(response.stdout)
    assert response.exit_code == 0 and result["stop_reason"] == "episode_terminal"
    assert result["simulator_steps_executed"] == 1 and result["episode_steps_used"] == 2
    assert native.actions[-1] == pytest.approx([0.5, 0, 0, 0, *([0.0] * 6), 1, 1])
