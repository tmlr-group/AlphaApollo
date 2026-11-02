"""Model-visible EEF feedback through the real environment and a constructed backend."""

import json

import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.environment.default import ExecutorToolBridge
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.execution.robotics import BackendRobotEpisode
from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.robotics import (
    CONTROL_ARM_SPEC,
    ROBOTICS_TOOL_SPECS,
    DirectPoseTool,
    RoboticsToolExecutor,
)
from tests.common.execution.robotics.test_control_arm import PoseEnv, _request
from tests.common.execution.robotics.test_libero_backend import _backend, _context, _task


class _ProprioEnv(PoseEnv):
    """Omit camera bytes; image projection is covered by the runtime integration fixture."""

    def _obs(self):
        return {
            key: value
            for key, value in super()._obs().items()
            if key not in {"agentview_image", "agentview_depth", "robot0_eye_in_hand_image"}
        }


class _MissingOrientationEnv(_ProprioEnv):
    def _obs(self):
        observation = super()._obs()
        del observation["robot0_eef_quat"]
        return observation


_DIRECT_CATALOG = ToolCatalog((CONTROL_ARM_SPEC,))


def _environment(*, native=None, catalog=_DIRECT_CATALOG, max_steps=5, max_turns=None):
    native = native or _ProprioEnv(succeeds_after=None)
    task = _task()
    episode = BackendRobotEpisode(
        backend=_backend(native, None), task=task, reset_context=_context()
    )
    bridge = ExecutorToolBridge(
        RoboticsToolExecutor({"control_arm": DirectPoseTool(episode)}),
        allowed_tool_ids=("control_arm",),
    )
    env = RobotEnvironment(
        episode=episode,
        instruction=task.instruction,
        task_id=task.task_id,
        benchmark=task.benchmark,
        tool_bridge=bridge,
        catalog=catalog,
        finish_tool_id=None,
        max_episode_steps=max_steps,
        max_turns=max_turns,
    )
    context = EnvironmentContext(
        session_id="feedback",
        actor="solver",
        task_id=task.task_id,
        user_prompt=task.instruction,
    )
    return env, native, context


def _initial_payload(result):
    content = result.observation
    assert isinstance(content, str)
    return json.loads(content.split("\n\n", 1)[1])


def _move(**overrides):
    request = _request(steps=1, **overrides)
    return {
        "tool_calls": [
            {
                "id": request.call_id,
                "type": "function",
                "function": {
                    "name": request.tool_id,
                    "arguments": json.dumps(request.arguments),
                },
            }
        ]
    }


def test_body_grant_refuses_non_mobile_episode_at_initialization():
    from alphaapollo.common.execution.robotics.protocol import ActionCapabilityError
    from alphaapollo.common.execution.tools.robotics.control_body import CONTROL_BODY_SPEC

    env, native, context = _environment(catalog=ToolCatalog((CONTROL_BODY_SPEC,)))
    try:
        with pytest.raises(ActionCapabilityError, match="control_body"):
            env.init(context)
        assert native.actions == []
    finally:
        env.close()


@pytest.mark.parametrize(
    "catalog",
    [
        _DIRECT_CATALOG,
        ToolCatalog(
            tuple(
                spec
                for spec in ROBOTICS_TOOL_SPECS
                if spec.tool_id not in {"control_body", "navigate_to"}
            )
        ),
    ],
)
def test_direct_start_and_handoff_expose_measured_pose_and_budget(catalog):
    env, _, context = _environment(max_turns=3, catalog=catalog)
    try:
        initial = _initial_payload(env.init(context))
        handoff = _initial_payload(env.current_input())
        assert initial == handoff
        assert initial["observation"]["proprio"] == {
            "end_effector_position_m": [0.0, 0.1, 0.2],
            "end_effector_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "end_effector_frame": "world",
            "gripper_joint_positions_m": [0.0, 0.0],
        }
        assert initial["remaining_steps"] == 5
        assert initial["max_episode_steps"] == 5
        assert initial["remaining_calls"] == 3
        assert initial["max_turns"] == 3
        assert initial["episode_steps_used"] == 0
    finally:
        env.close()


def test_direct_feedback_tracks_actual_pose_after_valid_and_rejected_calls():
    env, native, context = _environment(max_turns=3)
    try:
        env.init(context)
        first = json.loads(env.step(_move()).observation)
        assert first["observation"]["proprio"]["end_effector_position_m"] == [0.01, 0.1, 0.2]
        assert first["episode_steps_used"] == native.steps == 1
        assert first["remaining_steps"] == 4
        assert first["remaining_calls"] == 2

        # A stale action is rejected without moving, but is still an agent decision.
        rejected = json.loads(env.step(_move()).observation)
        assert rejected["observation"]["proprio"] == first["observation"]["proprio"]
        assert rejected["episode_steps_used"] == native.steps == 1
        assert rejected["remaining_steps"] == 4
        assert rejected["remaining_calls"] == 1
        handoff = _initial_payload(env.current_input())
        assert handoff["observation"]["proprio"] == first["observation"]["proprio"]
        assert handoff["remaining_calls"] == 1
    finally:
        env.close()


def test_direct_budget_exhaustion_keeps_final_pose_and_zero_remaining_steps():
    env, native, context = _environment(max_steps=1)
    try:
        initial = _initial_payload(env.init(context))
        assert initial["remaining_calls"] is None
        transition = env.step(_move())
        final = json.loads(transition.observation)
        assert transition.done
        assert not transition.success
        assert final["remaining_steps"] == 0
        assert final["episode_steps_used"] == native.steps == 1
        assert final["observation"]["proprio"]["end_effector_position_m"] == [0.01, 0.1, 0.2]
        assert final["next_action_required"] is False
    finally:
        env.close()


def test_direct_native_success_reports_remaining_budget_without_another_action():
    env, native, context = _environment(native=_ProprioEnv(succeeds_after=1), max_turns=3)
    try:
        env.init(context)
        transition = env.step(_move())
        final = json.loads(transition.observation)
        assert transition.done and transition.success
        assert final["environment_success"] is True
        assert final["next_action_required"] is False
        assert final["remaining_steps"] == 4
        assert final["remaining_calls"] == 2
        assert final["episode_steps_used"] == native.steps == 1
    finally:
        env.close()


@pytest.mark.parametrize(
    "catalog",
    [
        None,
        ToolCatalog(
            tuple(
                spec
                for spec in ROBOTICS_TOOL_SPECS
                if spec.tool_id not in {"control_arm", "control_body", "navigate_to"}
            )
        ),
    ],
)
def test_non_direct_catalog_preserves_normal_observation_boundary(catalog):
    env, _, context = _environment(
        catalog=catalog, native=_MissingOrientationEnv(succeeds_after=None)
    )
    try:
        initial = _initial_payload(env.init(context))
        later = json.loads(env.step("I will inspect the scene").observation)
        for payload in (initial, later, _initial_payload(env.current_input())):
            assert "proprio" not in payload["observation"]
            assert payload["max_episode_steps"] == 5
            assert payload["remaining_steps"] == 5
            assert payload["max_turns"] is None
            assert payload["remaining_calls"] is None
    finally:
        env.close()


def test_direct_grant_refuses_missing_measured_orientation_at_initialization():
    env, native, context = _environment(native=_MissingOrientationEnv(succeeds_after=None))
    try:
        with pytest.raises(ValueError, match="requires measured EEF position and orientation"):
            env.init(context)
        assert native.steps == 0
    finally:
        env.close()
