"""Tests for backend-neutral robot execution records."""

from __future__ import annotations

import subprocess
import sys

import pytest

from alphaapollo.common.execution.robotics import (
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotProprioception,
    RobotAction,
    RobotCameraRole,
    RobotGroundedPoint,
    RobotImageOrientation,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
    public_camera_name_map,
    to_public_robot_observation,
)
from alphaapollo.common.execution.robotics.geometry import ground_metric_depth
from alphaapollo.common.execution.robotics.schemas import simulator_json_value


def test_simulator_values_project_nested_arrays_and_reject_nonfinite_state() -> None:
    np = pytest.importorskip("numpy")
    raw = {"proprio": (np.array([0.1, 0.2]), {3: np.int64(4)})}
    projected = simulator_json_value(raw, path="$.state")
    assert projected == {"proprio": [[0.1, 0.2], {"3": 4}]}
    projected["proprio"][0][0] = 99.0
    assert raw["proprio"][0][0] == 0.1
    with pytest.raises(ValueError, match=r"\$\.state.*finite"):
        simulator_json_value({"eef": np.array([float("nan")])}, path="$.state")


def test_action_protocol_loads_without_tool_or_model_dependencies() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from alphaapollo.common.execution.robotics.protocol import "
            "match_action_capabilities\n"
            "from alphaapollo.common.execution.robotics.schemas import "
            "RobotActionCapabilities, RobotActionRequirements\n"
            "assert match_action_capabilities("
            "RobotActionRequirements(source='fixture'), RobotActionCapabilities()).compatible\n"
            "assert not any(name.startswith(('alphaapollo.common.execution.tools', "
            "'alphaapollo.common.generation', 'alphaapollo.reasoning')) for name in sys.modules)\n",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )


def _observation() -> RobotObservation:
    return RobotObservation(
        state={"joints": [0.0, 0.1]},
        artifact_refs=({"id": "frame-1", "location": "artifact://frame/1"},),
        timestamp="2026-08-16T00:00:00Z",
        backend_metadata={"backend": "fake"},
    )


def test_episode_reset_context_is_typed_and_json_auditable() -> None:
    context = EpisodeResetContext(
        episode_id="episode-7",
        initial_state_index=3,
        simulator_seed=7,
    )

    assert context.to_dict() == {
        "episode_id": "episode-7",
        "initial_state_index": 3,
        "simulator_seed": 7,
    }
    with pytest.raises(ValueError, match="initial_state_index"):
        EpisodeResetContext(
            episode_id="episode-7",
            initial_state_index=-1,
            simulator_seed=7,
        )
    with pytest.raises(TypeError, match="simulator_seed"):
        EpisodeResetContext(
            episode_id="episode-7",
            initial_state_index=0,
            simulator_seed=True,
        )


def test_task_and_reset_result_are_json_safe_and_copied() -> None:
    metadata = {"suite": {"name": "libero-spatial"}}
    task = RobotTask(
        task_id="task-1",
        benchmark="libero",
        instruction="pick up the cup",
        environment_version="libero-0.1",
        backend_metadata=metadata,
    )
    metadata["suite"]["name"] = "mutated"
    reset = RobotResetResult(observation=_observation(), info={"seed": 7})

    assert task.to_dict()["backend_metadata"]["suite"]["name"] == "libero-spatial"
    assert reset.to_dict()["observation"]["artifact_refs"][0]["id"] == "frame-1"


def test_observation_is_json_only_and_copied_at_the_boundary() -> None:
    state = {"camera": {"frame": 1}}
    observation = RobotObservation(
        state=state,
        timestamp="2026-08-16T00:00:00Z",
    )
    state["camera"]["frame"] = 2

    assert observation.to_dict()["state"]["camera"]["frame"] == 1
    with pytest.raises(TypeError):
        observation.state["camera"] = {"frame": 3}
    with pytest.raises(ValueError, match="non-JSON"):
        RobotObservation(
            state={"camera": b"raw image bytes"},
            timestamp="2026-08-16T00:00:00Z",
        )


def test_public_observation_has_typed_views_and_selected_proprioception() -> None:
    fixed_id = "1" * 64
    observation = RobotObservation(
        state={
            "proprio": {
                "robot0_joint_pos": [0.1, 0.2],
                "robot0_gripper_qpos": [0.04, -0.04],
                "robot0_eef_pos": [0.3, -0.1, 0.8],
                "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
                "oracle_success": True,
            }
        },
        artifact_refs=({"id": fixed_id, "type": "image/png", "created_by": "test"},),
        timestamp="PRIVATE-TIMESTAMP",
        backend_metadata={
            "artifact_roles": {"fixed_camera": fixed_id},
            "task_id": "PRIVATE-TASK",
        },
    )

    public = to_public_robot_observation(observation)

    assert isinstance(public, PublicRobotObservation)
    assert public.rgb_views[0].name == "fixed_camera"
    assert public.rgb_views[0].role is RobotCameraRole.FIXED
    assert public.rgb_views[0].artifact_ref.id == fixed_id
    assert public.rgb_views[0].orientation is None
    assert public.proprioception == PublicRobotProprioception(
        joint_positions_rad=(0.1, 0.2),
        gripper_joint_positions_m=(0.04, -0.04),
        end_effector_position_m=(0.3, -0.1, 0.8),
        end_effector_quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    assert not hasattr(public, "to_dict")


def test_public_observation_preserves_declared_image_orientation() -> None:
    fixed_id = "2" * 64
    observation = RobotObservation(
        state={},
        artifact_refs=({"id": fixed_id, "type": "image/png"},),
        backend_metadata={
            "artifact_roles": {"fixed_camera": fixed_id},
            "environment": {"image_orientation": "raw"},
        },
    )

    public = to_public_robot_observation(observation)

    assert public.rgb_views[0].orientation is RobotImageOrientation.RAW


def test_public_observation_rejects_unknown_image_orientation() -> None:
    fixed_id = "3" * 64
    observation = RobotObservation(
        state={},
        artifact_refs=({"id": fixed_id, "type": "image/png"},),
        backend_metadata={
            "artifact_roles": {"fixed_camera": fixed_id},
            "environment": {"image_orientation": "sideways"},
        },
    )

    with pytest.raises(ValueError, match="image_orientation is unsupported"):
        to_public_robot_observation(observation)


def test_public_proprioception_enforces_documented_shapes() -> None:
    with pytest.raises(ValueError, match="exactly 3"):
        PublicRobotProprioception(end_effector_position_m=(0.0, 0.1))


def test_grounded_point_is_validated_and_json_auditable() -> None:
    point = RobotGroundedPoint(
        camera="fixed_camera",
        pixel_x=1,
        pixel_y=2,
        image_width=4,
        image_height=5,
        depth_m=0.75,
        world_xyz=(0.1, -0.2, 0.75),
        steps_used=3,
        observation_timestamp="2026-08-18T00:00:00Z",
    )

    assert point.to_dict() == {
        "camera": "fixed_camera",
        "pixel": {"x": 1, "y": 2},
        "image_size": {"width": 4, "height": 5},
        "depth_m": 0.75,
        "world_xyz": [0.1, -0.2, 0.75],
        "frame": "world",
        "episode_steps_used": 3,
        "observation_timestamp": "2026-08-18T00:00:00Z",
    }
    with pytest.raises(ValueError, match="inside"):
        RobotGroundedPoint(
            camera="fixed_camera",
            pixel_x=4,
            pixel_y=0,
            image_width=4,
            image_height=5,
            depth_m=0.75,
            world_xyz=(0.1, -0.2, 0.75),
            steps_used=0,
        )


def test_metric_depth_back_projection_uses_intrinsics_and_camera_pose() -> None:
    point = ground_metric_depth(
        camera="fixed_camera",
        pixel_x=3,
        pixel_y=2,
        image_width=8,
        image_height=6,
        depth_m=2.0,
        intrinsics=((2.0, 0.0, 1.0), (0.0, 2.0, 1.0), (0.0, 0.0, 1.0)),
        camera_to_world=(
            (1.0, 0.0, 0.0, 0.5),
            (0.0, 1.0, 0.0, -0.5),
            (0.0, 0.0, 1.0, 1.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        steps_used=0,
        observation_timestamp="now",
    )

    assert point.world_xyz == pytest.approx((2.5, 0.5, 3.0))


def test_action_is_typed_and_preserves_provenance() -> None:
    action = RobotAction(
        kind="joint_delta",
        arguments={"values": [0.1, 0.0]},
        provenance={"provider": "fake-vla", "model": "fake-v1"},
    )

    assert action.to_dict() == {
        "kind": "joint_delta",
        "arguments": {"values": [0.1, 0.0]},
        "provenance": {"provider": "fake-vla", "model": "fake-v1"},
    }


def test_transition_requires_backend_success_to_be_terminal() -> None:
    observation = _observation()

    with pytest.raises(ValueError, match="success requires"):
        RobotTransition(
            observation=observation,
            steps_used=1,
            terminated=False,
            truncated=False,
            success=True,
        )
    with pytest.raises(ValueError, match="termination_reason"):
        RobotTransition(
            observation=observation,
            steps_used=1,
            terminated=True,
            truncated=False,
            success=False,
        )


def test_nonterminal_transition_has_no_invented_success() -> None:
    transition = RobotTransition(
        observation=_observation(),
        steps_used=2,
        terminated=False,
        truncated=False,
        success=None,
        info={"backend": "fake"},
    )

    assert transition.done is False
    assert transition.success is None
    assert transition.to_dict()["info"] == {"backend": "fake"}

    # success is three-valued: any definitive value mid-episode is invented.
    with pytest.raises(ValueError, match="terminal"):
        RobotTransition(
            observation=_observation(),
            steps_used=2,
            terminated=False,
            truncated=False,
            success=False,
        )


def test_truncation_is_terminal_without_fabricating_success() -> None:
    transition = RobotTransition(
        observation=_observation(),
        steps_used=0,
        terminated=False,
        truncated=True,
        success=False,
        termination_reason="time_limit",
    )

    assert transition.done is True
    assert transition.success is False


def test_identical_fixed_and_wrist_frames_may_share_one_artifact() -> None:
    # ArtifactStore is content-addressed: identical fixed and wrist frames
    # legitimately share one SHA256 ID, and the conversion must keep both
    # roles instead of letting one overwrite the other.
    shared_id = "d" * 64
    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        artifact_refs=({"id": shared_id, "type": "image/png", "created_by": "test"},),
        timestamp="2026-08-16T00:00:00Z",
        backend_metadata={
            "artifact_roles": {"fixed_camera": shared_id, "wrist_camera": shared_id},
        },
    )

    public = to_public_robot_observation(observation)

    assert [(view.name, view.role) for view in public.rgb_views] == [
        ("fixed_camera", RobotCameraRole.FIXED),
        ("wrist_camera", RobotCameraRole.WRIST),
    ]
    assert public.rgb_views[0].artifact_ref.id == shared_id
    assert public.rgb_views[1].artifact_ref.id == shared_id


def test_public_camera_name_map_promotes_and_aliases_backend_keys() -> None:
    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        timestamp="2026-08-16T00:00:00Z",
        backend_metadata={
            "backend": "othersim",
            "artifact_roles": {
                "robot0_agentview_left_image": "a" * 64,
                "robot0_agentview_right_image": "b" * 64,
                "robot0_eye_in_hand_image": "c" * 64,
            },
            "cameras": {
                "robot0_agentview_left_image": {"width": 4, "height": 4},
                "robot0_agentview_right_image": {"width": 4, "height": 4},
                "robot0_eye_in_hand_image": {"width": 4, "height": 4},
            },
        },
    )

    name_map = public_camera_name_map(observation)

    # Deterministic and round-trippable: every public name the Agent can see
    # translates back to exactly one Backend camera key.
    assert name_map == {
        "fixed_camera": "robot0_agentview_left_image",
        "wrist_camera": "robot0_eye_in_hand_image",
        "camera_view_1": "robot0_agentview_right_image",
    }
    # Stable across repeated observations of the same camera set.
    assert public_camera_name_map(observation) == name_map


def test_public_camera_name_map_keeps_already_public_names() -> None:
    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        timestamp="2026-08-16T00:00:00Z",
        backend_metadata={
            "backend": "libero",
            "artifact_roles": {"fixed_camera": "a" * 64, "wrist_camera": "b" * 64},
            "environment": {
                "cameras": {"fixed_camera": {"width": 4}, "wrist_camera": {"width": 4}}
            },
        },
    )

    assert public_camera_name_map(observation) == {
        "fixed_camera": "fixed_camera",
        "wrist_camera": "wrist_camera",
    }
