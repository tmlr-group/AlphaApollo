"""RoboDojo default toolset v0 on a constructed native RPC: contracts, not physics."""

import json
import math
import re
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.locate_geometry import (
    CameraCalibration,
    _ray,
    project_point,
)
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_named_arm_primitives import ServoRPC

FORBIDDEN = re.compile(r"success|score|reward|tier|object_pose|objects|ground_truth", re.I)


class GripperRPC(ServoRPC):
    """ServoRPC whose gripper channels follow the commands; an object can block closing."""

    numeric_protocol = True  # False: a worker that takes only open/closed gripper commands

    def __init__(self):
        super().__init__()
        self.gripper = [1.0, 1.0]
        self.commanded = {"left": False, "right": False}
        self.object_width_m = {"left": None, "right": None}
        self.numeric = None
        self.reach_error = 0.0

    def request(self, op, **kwargs):
        if op == "eef_joint_target":
            self.commanded = {arm: t["gripper_closed"] for arm, t in kwargs["targets"].items()}
            self.numeric = None
        if op == "eef_joint_target_numeric":
            self.calls.append((op, kwargs))
            self.pending = deepcopy(kwargs["targets"])
            self.numeric = {arm: t["gripper_command"] for arm, t in kwargs["targets"].items()}
            return dict(physical_steps=0, action=[0.0] * 14)
        if op == "ik_plan":
            return dict(
                step_id=self.tick,
                physical_steps=0,
                waypoints=[
                    dict(
                        reached=self.reach_error == 0,
                        position_error_m=self.reach_error,
                        orientation_error_rad=0.0,
                        iterations=3,
                    )
                ],
            )
        reply = super().request(op, **kwargs)
        if op == "metadata" and self.numeric_protocol:
            reply["gripper_command_protocol"] = "named_gripper_command.v1"
        if op == "chunk_step":
            for index, arm in enumerate(("left", "right")):
                if self.numeric is not None:
                    self.gripper[index] = self.numeric[arm]
                elif self.commanded[arm]:
                    width = self.object_width_m[arm]
                    self.gripper[index] = 0.0 if width is None else width / dt.GRIPPER_MAX_OPENING_M
                else:
                    self.gripper[index] = 1.0
        if op == "teacher_observation":
            states = np.asarray(reply["states"], dtype=float).copy()
            states[6], states[13] = self.gripper
            reply["states"] = states
        return reply


@pytest.fixture
def rig(tmp_path):
    rpc = GripperRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    tools = dt.DefaultToolset(episode)
    yield rpc, episode, tools
    episode.close()


def call(tools, tool_id, budget=None, **arguments):
    response = tools.execute(
        ToolRequest(call_id="t", tool_id=tool_id, arguments=arguments),
        ExecutionContext(session_id="t", max_steps=budget),
    )
    return response, response.public_receipt


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_descriptions_are_generated_from_constants():
    for spec in (*dt.TOOL_SPECS, dt.FINISH_SPEC):
        assert "{" not in spec.description.replace('{"', "").replace("{'", ""), spec.tool_id
    move = dt.SPECS_BY_ID["move"].description
    assert f"1 to {dt.MOVE_MAX_STEPS} control steps" in move
    assert f"steps of up to {dt.PROFILES['approach']['step_m']:g} m" in move
    assert f"to {dt.GRIPPER_MAX_OPENING_M:g} (open)" in dt.SPECS_BY_ID["observe"].description
    assert "x = -0.30" in dt.SYSTEM_PROMPT and "x = +0.30" in dt.SYSTEM_PROMPT
    assert "{" not in dt.SYSTEM_PROMPT
    assert [spec.tool_id for spec in (*dt.TOOL_SPECS, dt.FINISH_SPEC)] == list(dt.TOOL_IDS)


@pytest.mark.parametrize(
    "rpy", [(0, 0, 1.5708), (0, 1.5708, 1.1), (0.3, -0.4, 2.0), (0, -1.5708, -0.7)]
)
def test_site_pose_round_trip(rpy):
    rotation = Rotation.from_euler("xyz", rpy)
    position, quat = dt.link_target([0.1, -0.2, 0.9], rotation)
    pose = dt.site_pose(position, quat)
    assert pose[:3] == pytest.approx([0.1, -0.2, 0.9], abs=1e-9)
    back = dt.site_rotation(pose)
    assert (back * rotation.inv()).magnitude() < 1e-4
    if abs(rpy[1]) > 1.57:
        assert pose[3] == 0.0  # gimbal lock: yaw alone carries the vertical turn


def test_near_vertical_pose_reports_the_heading_not_a_large_roll():
    # 0.6 degrees from straight down, turned 0.3 rad about the vertical.
    rotation = Rotation.from_euler("xyz", [1.173, 1.56, 1.173 + 0.3])
    _, quat = dt.link_target([0, 0, 0.9], rotation)
    pose = dt.site_pose([0, 0, 0.9], quat)
    assert pose[3] == 0.0 and pose[4] == pytest.approx(math.pi / 2)
    assert (dt.site_rotation(pose) * rotation.inv()).magnitude() <= dt.VERTICAL_SNAP_RAD
    jaw = rotation.apply([0, 1, 0])
    assert pose[5] == pytest.approx(math.atan2(-jaw[0], jaw[1]), abs=0.02)
    tilted = Rotation.from_euler("xyz", [0.0, 1.3, 0.4])
    assert dt.site_pose([0, 0, 0.9], dt.link_target([0, 0, 0.9], tilted)[1])[3:] == pytest.approx(
        [0.0, 1.3, 0.4], abs=1e-6
    )


def test_pitch_down_points_fingers_down():
    rotation = dt.site_rotation([0, 0, 0, 0, math.pi / 2, 0.4])
    assert rotation.apply([1, 0, 0]) == pytest.approx([0, 0, -1], abs=1e-9)


def test_move_reaches_both_arms_and_reports_measured_state(rig):
    rpc, episode, tools = rig
    _, start = call(tools, "observe")
    goal_left = [*start["arms"]["left"]["pose"][:2], 0.25, 0.0, 1.5708, 0.0]
    goal_right = [0.35, 0.05, 0.3, *start["arms"]["right"]["pose"][3:]]
    response, receipt = call(
        tools,
        "move",
        targets=[{"arm": "left", "pose": goal_left}, {"arm": "right", "pose": goal_right}],
    )
    assert response.exit_code == 0
    assert receipt["stop_reason"] == "reached" and receipt["executed"]
    assert receipt["steps_used"] == episode.status().episode_steps_used
    for arm, goal in (("left", goal_left), ("right", goal_right)):
        assert receipt["arms"][arm]["pose_reached"]
        assert receipt["arms"][arm]["pose"][:3] == pytest.approx(goal[:3], abs=0.021)
    assert list(response.cameras) == ["head", "left_wrist", "right_wrist"]


def test_move_holds_unlisted_arm_and_respects_step_cap(rig):
    rpc, _, tools = rig
    held = deepcopy(rpc.positions[1])
    _, start = call(tools, "observe")
    goal = [*start["arms"]["left"]["pose"][:2], 0.5, *start["arms"]["left"]["pose"][3:]]
    response, receipt = call(
        tools, "move", targets=[{"arm": "left", "pose": goal}], profile="precision", max_steps=3
    )
    assert receipt["stop_reason"] == "max_steps" and receipt["steps_used"] == 3
    assert rpc.positions[1] == pytest.approx(held)
    assert list(response.cameras) == ["head", "left_wrist"]
    assert set(receipt["arms"]["left"]) >= {"pose_reached", "position_error_m"}
    assert "pose_reached" not in receipt["arms"]["right"]


def test_move_unreachable_moves_nothing(rig):
    rpc, episode, tools = rig
    rpc.reach_error = 0.2
    _, start = call(tools, "observe")
    response, receipt = call(
        tools, "move", targets=[{"arm": "right", "pose": start["arms"]["right"]["pose"]}]
    )
    assert response.exit_code == 1
    assert receipt["stop_reason"] == "unreachable" and not receipt["executed"]
    assert receipt["error"].startswith("unreachable: no joint solution for the right arm")
    assert episode.status().episode_steps_used == 0


@pytest.mark.parametrize(
    "arguments,fragment",
    [
        ({"targets": [{"arm": "left", "pose": [0, 0, 0]}]}, "six numbers"),
        ({"targets": [{"arm": "middle", "pose": [0] * 6}]}, "left or right"),
        ({"targets": [{"arm": "left", "pose": [0] * 6}], "max_steps": 99}, "from 1 to 24"),
        ({"targets": [{"arm": "left", "pose": [0] * 6}], "profile": "fast"}, "profile"),
    ],
)
def test_move_argument_errors_name_the_parameter(rig, arguments, fragment):
    _, episode, tools = rig
    response, receipt = call(tools, "move", **arguments)
    assert response.exit_code == 1 and receipt["executed"] is False
    assert receipt["error"].startswith("bad_argument") and fragment in receipt["error"]
    assert episode.status().episode_steps_used == 0


def test_grasp_contact_from_official_opening(rig):
    rpc, _, tools = rig
    rpc.object_width_m["left"] = 0.03
    _, receipt = call(tools, "grasp", arms=["left", "right"], steps=4)
    assert receipt["steps_used"] == 4
    assert receipt["arms"]["left"]["contact"] is True
    assert receipt["arms"]["left"]["opening_m"] == pytest.approx(0.03, abs=1e-4)
    assert receipt["arms"]["right"]["contact"] is False
    _, receipt = call(tools, "release", arms=["left"], steps=2)
    assert receipt["arms"]["left"]["opening_m"] == pytest.approx(dt.GRIPPER_MAX_OPENING_M)
    assert receipt["arms"]["right"]["opening_m"] == 0.0  # still commanded closed


def test_release_partial_opening_uses_numeric_command(rig):
    rpc, _, tools = rig
    call(tools, "grasp", arms=["right"], steps=1)
    _, receipt = call(tools, "release", arms=["left"], opening_m=0.044, steps=1)
    assert rpc.numeric == {"left": pytest.approx(0.5), "right": 0.0}
    assert receipt["arms"]["left"]["opening_m"] == pytest.approx(0.044)


def test_release_partial_opening_is_kept_until_grasp_or_full_release(rig):
    rpc, _, tools = rig
    call(tools, "grasp", arms=["right"], steps=1)
    _, receipt = call(tools, "release", arms=["left"], opening_m=0.03, steps=2)
    assert receipt["arms"]["left"]["opening_m"] == pytest.approx(0.03, abs=1e-4)
    partial = {"left": pytest.approx(0.03 / dt.GRIPPER_MAX_OPENING_M), "right": 0.0}

    pose = receipt["arms"]["left"]["pose"]
    goal = [*pose[:2], 0.5, *pose[3:]]
    _, receipt = call(
        tools, "move", targets=[{"arm": "left", "pose": goal}], profile="precision", max_steps=3
    )
    assert receipt["steps_used"] == 3 and rpc.numeric == partial
    assert receipt["arms"]["left"]["opening_m"] == pytest.approx(0.03, abs=1e-4)
    _, receipt = call(tools, "wait", steps=2)
    assert receipt["steps_used"] == 2 and rpc.numeric == partial
    _, state = call(tools, "observe")
    assert state["arms"]["left"]["opening_m"] == pytest.approx(0.03, abs=1e-4)
    assert state["arms"]["right"]["opening_m"] == 0.0  # the other arm is still closed

    _, receipt = call(tools, "release", arms=["left"], steps=1)  # a full release opens fully
    assert receipt["arms"]["left"]["opening_m"] == pytest.approx(dt.GRIPPER_MAX_OPENING_M)
    assert rpc.numeric is None and rpc.commanded == {"left": False, "right": True}

    call(tools, "release", arms=["left"], opening_m=0.03, steps=1)
    _, receipt = call(tools, "grasp", arms=["left"], steps=1)  # a grasp closes
    assert receipt["arms"]["left"]["opening_m"] == 0.0
    _, receipt = call(tools, "wait", steps=1)
    assert rpc.numeric is None and rpc.commanded == {"left": True, "right": True}


def test_release_partial_opening_is_refused_without_the_numeric_gripper_protocol(tmp_path):
    rpc = GripperRPC()
    rpc.numeric_protocol = False
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    try:
        tools = dt.DefaultToolset(episode)
        response, receipt = call(tools, "release", arms=["left"], opening_m=0.03)
        assert response.exit_code == 1
        assert receipt == {
            "executed": False,
            "error": (
                "bad_argument: opening_m is not available in this episode: the gripper can "
                "only open fully or close. Nothing moved. Omit opening_m to open fully."
            ),
        }
        assert episode.status().episode_steps_used == 0
        # The refusal changes nothing: the episode goes on with open/closed commands.
        call(tools, "grasp", arms=["left"], steps=1)
        _, receipt = call(tools, "release", arms=["left"], steps=1)
        assert receipt["arms"]["left"]["opening_m"] == pytest.approx(dt.GRIPPER_MAX_OPENING_M)
        assert all(op != "eef_joint_target_numeric" for op, _ in rpc.calls)
    finally:
        episode.close()


def test_wait_and_step_budget(rig):
    _, episode, tools = rig
    response, receipt = call(tools, "wait", steps=2, budget=5)
    assert receipt == {"executed": True, "stop_reason": "completed", "steps_used": 2}
    assert list(response.cameras) == ["head"]
    # Fewer steps are left in the episode than requested: it ends, the wait did not complete.
    _, receipt = call(tools, "wait", steps=5, budget=3)
    assert receipt == {"executed": True, "stop_reason": "episode_ended", "steps_used": 3}
    _, receipt = call(tools, "grasp", arms=["left"], budget=1)
    assert (receipt["stop_reason"], receipt["steps_used"]) == ("episode_ended", 1)
    _, receipt = call(tools, "wait", steps=41)
    assert receipt["error"].startswith("bad_argument: steps = 41")


def _calibration(name, position, look_at):
    forward = np.asarray(look_at, float) - np.asarray(position, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, down, forward))
    pose[:3, 3] = position
    intrinsics = [[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]
    return CameraCalibration(name, 640, 480, intrinsics, pose, "environment_origin")


def test_triangulation_valid_and_epipolar_suggestion():
    first = _calibration("fixed_camera", [0, -0.4, 1.3], [0, 0.1, 0.75])
    second = _calibration("left_wrist_camera", [-0.3, -0.1, 1.0], [0.05, 0.1, 0.76])
    point = np.asarray([0.05, 0.1, 0.76])
    p1 = tuple(int(round(v)) for v in project_point(first, point))
    p2 = tuple(int(round(v)) for v in project_point(second, point))
    good = dt.triangulate_marks([first, second], [p1, p2], _ray, project_point)
    assert good["valid"] and np.allclose(good["point"], point, atol=0.004)
    wrong = (p2[0] + 60, p2[1] + 25)
    bad = dt.triangulate_marks([first, second], [p1, wrong], _ray, project_point)
    assert not bad["valid"] and bad["suggestion"] is not None
    retry = tuple(int(round(v)) for v in bad["suggestion"])
    again = dt.triangulate_marks([first, second], [p1, retry], _ray, project_point)
    assert max(again["reprojection_error_px"]) <= dt.LOCATE_MAX_REPROJECTION_PX


def test_parallel_rays_give_a_finite_invalid_receipt():
    first = _calibration("fixed_camera", [0, -0.4, 1.3], [0, 0.1, 0.75])
    result = dt.triangulate_marks([first, first], [(320, 240), (320, 240)], _ray, project_point)
    assert not result["valid"] and "parallel" in result["reason"]
    receipt = {"valid": False}
    if all(math.isfinite(v) for v in result["reprojection_error_px"]):
        receipt["reprojection_error_px"] = result["reprojection_error_px"]
    json.dumps(receipt, allow_nan=False)


def test_locate_names_an_unseen_point_and_flags_repeats(rig, monkeypatch):
    from types import SimpleNamespace

    _, episode, tools = rig
    tools._start()
    head = _calibration("fixed_camera", [0, -0.4, 1.3], [0, 0.1, 0.75])
    # The wrist camera looks away to the left: the head ray through the image centre
    # never crosses its image, so there is no epipolar suggestion.
    wrist = _calibration("left_wrist_camera", [-0.3, -0.1, 1.0], [-0.9, -0.1, 0.9])
    meta = {
        c.camera: {
            "width": 640,
            "height": 480,
            "intrinsics": [[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]],
            "extrinsics": np.asarray(c.camera_to_world).tolist(),
        }
        for c in (head, wrist)
    }
    views = [SimpleNamespace(name=name, orientation="upright", artifact_ref=None) for name in meta]
    monkeypatch.setattr(type(episode), "camera_metadata", lambda self: meta)
    monkeypatch.setattr(type(episode), "observe", lambda self: SimpleNamespace(rgb_views=views))
    monkeypatch.setattr(tools, "_load_view", lambda view: _png())
    step = tools._steps_used()
    tools._delivered = {"head": step, "left_wrist": step}
    marks = [{"camera": "head", "x": 320, "y": 240}, {"camera": "left_wrist", "x": 320, "y": 240}]
    _, first = call(tools, "locate", points=marks)
    assert first["valid"] is False and "suggestion" not in first
    assert "the left_wrist camera cannot see that point" in first["reason"]
    assert "repeated" not in first
    _, second = call(tools, "locate", points=marks)
    assert second["repeated"] == 1 and second["note"].startswith("Same marks")
    moved = [marks[0], {"camera": "left_wrist", "x": 300, "y": 240}]
    _, third = call(tools, "locate", points=moved)
    assert "repeated" not in third


def test_locate_refuses_stale_wrist_image(rig):
    _, _, tools = rig
    tools._start()
    tools._delivered = {"head": 0, "left_wrist": 0}
    call(tools, "wait", steps=1)
    tools._delivered["head"] = 1
    response, receipt = call(
        tools,
        "locate",
        points=[{"camera": "head", "x": 10, "y": 10}, {"camera": "left_wrist", "x": 5, "y": 5}],
    )
    assert response.exit_code == 1
    assert receipt["error"].startswith("stale_image: the left_wrist image is from before")
    response, receipt = call(
        tools,
        "locate",
        points=[{"camera": "head", "x": 700, "y": 10}, {"camera": "left_wrist", "x": 5, "y": 5}],
    )
    assert receipt["error"] == (
        "bad_argument: points[0].x = 700 is outside the image width (0 to 639)."
    )


def test_model_visible_text_never_carries_outcome(rig):
    """Compliance: no result, projection or initial text names success/score/objects."""

    rpc, episode, tools = rig
    rpc.object_width_m["left"] = 0.02
    texts = [tools.initial_text(episode.observe(), {"remaining_steps": 10})]
    for tool_id, arguments in [
        ("observe", {}),
        ("grasp", {"arms": ["left"], "steps": 1}),
        ("release", {"arms": ["left"], "steps": 1}),
        ("wait", {"steps": 1}),
        ("move", {"targets": [{"arm": "left", "pose": [0, 0, 0, 0, 0, 0]}], "max_steps": 1}),
        ("move", {"targets": "bad"}),
    ]:
        response, receipt = call(tools, tool_id, **arguments)
        payload = {
            "environment_terminated": False,
            "environment_success": True,
            "remaining_steps": 5,
            "remaining_time_s": 100,
            "tool": {"result": receipt},
        }
        texts.append(tools.project(payload, response))
    texts.append(tools.project({"tool": {"advisory": True}, "environment_success": True}, None))
    for text in texts:
        assert not any(FORBIDDEN.search(key) for key in walk(text)), text
        assert "success" not in json.dumps(text)


def _png():
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (640, 480), (90, 90, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


def _toolset_environment(tmp_path, *, max_episode_steps=50):
    """A RobotEnvironment bound to the toolset, as the agent session builds it."""

    import time

    from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
    from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
    from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
    from alphaapollo.tool_execution.tools import ToolCatalog

    rpc = GripperRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    toolset = dt.DefaultToolset(episode)
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    env = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message("Stack the blocks."),
        task_id="tower-3",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.FINISH_SPEC)),
        max_episode_steps=max_episode_steps,
        deadline_monotonic=time.monotonic() + 600,
        load_artifact=lambda ref: png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    return episode, env


def _toolset_context():
    from alphaapollo.tool_execution.environments import EnvironmentContext

    return EnvironmentContext(
        session_id="toolset",
        actor="solver",
        task_id="tower-3",
        user_prompt=dt.task_message("Stack the blocks."),
        task_payload={},
    )


def _tool_call(name, arguments):
    return {
        "id": name,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_environment_turns_use_toolset_text_images_and_finish(tmp_path):
    episode, env = _toolset_environment(tmp_path)
    try:
        start = env.init(_toolset_context())
        content = start.observation
        texts = [b["text"] for b in content if b.get("type") == "text"]
        assert texts[0] == "Task (official description):\nStack the blocks."
        first = json.loads(texts[1])
        assert set(first) == {"arms", "steps_remaining", "seconds_remaining"}
        assert set(first["arms"]["left"]) == {"pose", "opening_m", "home_pose"}
        assert [t for t in texts[2:]] == ["HEAD", "LEFT_WRIST", "RIGHT_WRIST"]
        finish = {s.tool_id: s for s in env.tool_specs()}["finish"]
        assert finish.description == dt.FINISH_DESCRIPTION

        def step(name, args):
            return env.step(_tool_call(name, args))

        moved = step("wait", {"steps": 2})
        text = json.loads(moved.observation)
        assert text == {
            "executed": True,
            "stop_reason": "completed",
            "steps_used": 2,
            "steps_remaining": 48,
            "seconds_remaining": text["seconds_remaining"],
        }
        rejected = step("move", {"targets": [{"arm": "left"}]})
        text = json.loads(rejected.observation)
        assert text["executed"] is False and text["error"].startswith("bad_argument")
        located = step(
            "locate",
            {
                "points": [
                    {"camera": "head", "x": 1, "y": 1},
                    {"camera": "left_wrist", "x": 1, "y": 1},
                ]
            },
        )
        assert json.loads(located.observation)["error"].startswith("stale_image")
        done = step("finish", {"status": "success", "summary": "done"})
        text = json.loads(done.observation)
        assert text["finish"] == "recorded" and "success" not in json.dumps(text)
    finally:
        env.close()
        episode.close()


def test_evaluation_finish_turn_is_the_toolset_projection(tmp_path):
    """The accepted finish that stops an evaluation episode carries no outcome field."""

    from alphaapollo.domains.robotics.planning.methods._agentic.finish_environment import (
        _EvaluationFinishEnvironment,
    )

    episode, inner = _toolset_environment(tmp_path)
    env = _EvaluationFinishEnvironment(inner)
    try:
        env.init(_toolset_context())
        done = env.step(_tool_call("finish", {"status": "success", "summary": "done"}))
        assert done.done and done.termination_reason == "finish" and done.success is False
        text = json.loads(done.observation)
        assert text == {
            "finish": "recorded",
            "steps_remaining": 50,
            "seconds_remaining": text["seconds_remaining"],
            "episode_ended": True,
        }
        assert not FORBIDDEN.search(done.observation)
    finally:
        env.close()
        episode.close()


def test_environment_says_episode_ended_when_the_step_limit_cuts_a_wait_short(tmp_path):
    episode, env = _toolset_environment(tmp_path, max_episode_steps=3)
    try:
        env.init(_toolset_context())
        last = env.step(_tool_call("wait", {"steps": 5}))
        text = json.loads(last.observation)
        assert last.done
        assert (text["stop_reason"], text["steps_used"]) == ("episode_ended", 3)
        assert text["steps_remaining"] == 0 and text["episode_ended"] is True
    finally:
        env.close()
        episode.close()
