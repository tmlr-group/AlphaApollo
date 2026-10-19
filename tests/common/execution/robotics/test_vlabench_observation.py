"""Keep VLABench's binary gripper sensor distinct from metric finger positions."""

import json

import numpy as np
import pytest

from alphaapollo.common.environment.robotics.projection import (
    agent_tool_response_payload,
    direct_pose_proprioception,
)
from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
from alphaapollo.common.execution.robotics.backends.vlabench.observation import convert
from alphaapollo.common.execution.robotics.episode import BackendRobotEpisode
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    PublicRobotProprioception,
    RobotTask,
)
from alphaapollo.common.execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics._shared import public_proprioception_payload
from alphaapollo.common.execution.tools.robotics.inspection import InspectionTools
from alphaapollo.common.execution.workspace import ArtifactStore


def _raw(flag):
    return {
        "rgb": np.zeros((4, 480, 480, 3), dtype=np.uint8),
        "ee_state": np.array([0.1, -0.4, 1.0, 1.0, 0.0, 0.0, 0.0, flag]),
        "instruction": "pick the apple",
    }


@pytest.mark.parametrize("flag", [0.0, 1.0])
def test_native_binary_sensor_reaches_inspection_without_inventing_metres(tmp_path, flag):
    private = convert(_raw(flag), store=ArtifactStore(tmp_path), steps=0)
    episode = BackendRobotEpisode(
        backend=FakeBackend(initial_observation=private),
        task=RobotTask("fixture", "vlabench", "pick the apple", "test"),
        reset_context=EpisodeResetContext("fixture", 0, 7),
    )
    try:
        public = episode.reset().observation
        assert public.proprioception.gripper_joint_positions_m is None
        assert public.proprioception.gripper_closed is bool(flag)
        assert "gripper_qpos" not in private.state["proprio"]
        payload = public_proprioception_payload(public.proprioception)
        assert payload["gripper_closed"] is bool(flag)
        assert "gripper_joint_positions_m" not in payload
        assert direct_pose_proprioception(public)["gripper_closed"] is bool(flag)

        request = ToolRequest(call_id="state", tool_id="view_env_state", arguments={})
        response = InspectionTools(episode=episode).execute(
            request, ExecutionContext(session_id="fixture")
        )
        assert response.exit_code == 0
        inspected = json.loads(response.stdout)["proprio"]
        assert inspected["gripper_closed"] is bool(flag)
        assert "gripper_joint_positions_m" not in inspected
        projected = agent_tool_response_payload(response, request=request)
        assert projected["result"]["proprio"]["gripper_closed"] is bool(flag)
    finally:
        episode.close()


@pytest.mark.parametrize("flag", [-1.0, 0.04, 0.5, 2.0])
def test_nonbinary_native_gripper_signal_is_rejected(tmp_path, flag):
    with pytest.raises(RobotEvidenceError, match="gripper"):
        convert(_raw(flag), store=ArtifactStore(tmp_path), steps=0)


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0, "closed"])
def test_public_gripper_closed_signal_requires_a_boolean(value):
    with pytest.raises(ValueError, match="gripper_closed"):
        PublicRobotProprioception(gripper_closed=value)


@pytest.mark.parametrize("value", [False, True])
def test_binary_gripper_sensor_can_be_the_only_public_measurement(value):
    proprio = PublicRobotProprioception(gripper_closed=value)
    assert public_proprioception_payload(proprio) == {
        "gripper_closed": value,
        "end_effector_frame": "world",
    }


def test_existing_metric_gripper_projection_keeps_its_original_payload():
    proprio = PublicRobotProprioception(gripper_joint_positions_m=(0.02, 0.03))
    assert public_proprioception_payload(proprio) == {
        "gripper_joint_positions_m": [0.02, 0.03],
        "end_effector_frame": "world",
    }
