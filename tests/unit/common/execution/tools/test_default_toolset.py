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
from alphaapollo.domains.robotics.tools._default_toolset.geometry import _blocks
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


def call(tools, tool_id, budget=None, timeout_s=None, **arguments):
    response = tools.execute(
        ToolRequest(call_id="t", tool_id=tool_id, arguments=arguments),
        ExecutionContext(session_id="t", max_steps=budget, timeout_s=timeout_s),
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
    assert f"1 to {dt.MOVE_DISTANCE_MAX_STEPS}" in move
    assert f"steps of up to {dt.PROFILES['approach']['step_m']:g} m" in move
    assert f"to {dt.GRIPPER_MAX_OPENING_M:g} (open)" in dt.SPECS_BY_ID["observe"].description
    prompt = dt.system_prompt(dt.DEFAULT_TOOLSET_ID)
    assert "x = -0.30" in prompt and "x = +0.30" in prompt
    assert "{" not in prompt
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
        ({"targets": [{"arm": "left", "pose": [0] * 6}], "max_steps": 99}, "from 1 to 96"),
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
    assert receipt["steps_used"] == 3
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


def _single_view_rig(rig, monkeypatch, client):
    from types import SimpleNamespace

    _, episode, _ = rig
    tools = dt.DefaultToolset(episode, single_view=client)
    tools._start()
    head = _calibration("fixed_camera", [0, -0.4, 1.3], [0, 0.1, 0.75])
    meta = {
        "fixed_camera": {
            "width": 640,
            "height": 480,
            "intrinsics": [[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]],
            "extrinsics": np.asarray(head.camera_to_world).tolist(),
        }
    }
    view = SimpleNamespace(name="fixed_camera", orientation="upright", artifact_ref="png")
    monkeypatch.setattr(type(episode), "camera_metadata", lambda self: meta)
    monkeypatch.setattr(type(episode), "observe", lambda self: SimpleNamespace(rgb_views=[view]))
    tools.bind_artifact_loader(lambda ref: _png())
    tools._delivered = {"head": tools._steps_used()}
    return tools


def test_single_view_locate_sends_only_image_calibration_pixel_and_table(rig, monkeypatch):
    seen = {}

    def client(**kwargs):
        seen.update(kwargs)
        return {"valid": True, "point": [0.01, 0.12, 0.78]}

    tools = _single_view_rig(rig, monkeypatch, client)
    _, receipt = call(tools, "locate", points=[{"camera": "head", "x": 300, "y": 200}])
    assert receipt["valid"] is True and receipt["method"] == "single_view"
    assert receipt["point"] == [0.01, 0.12, 0.78]
    # timeout_s is the client's transport limit; the service is sent the other six.
    assert set(seen) == {*_SERVICE_INPUTS, "timeout_s"}
    assert seen["pixel"] == [300, 200] and seen["table_height_m"] == dt.TABLE_HEIGHT_M


_SERVICE_INPUTS = {"image_png", "intrinsics", "extrinsics", "pixel", "table_height_m", "cache_key"}
_ONE_MARK = [{"camera": "head", "x": 300, "y": 200}]


def _refused(**kwargs):
    raise OSError("connection refused")


@pytest.mark.parametrize(
    ("client", "fragment"),
    [
        (lambda **kwargs: {"valid": False, "reason": "pixel outside"}, "pixel outside"),
        # Finite numbers far from the table are a broken depth, not a point.
        (lambda **kwargs: {"valid": True, "point": [1e30, 0, 0]}, "outside the workspace"),
        (lambda **kwargs: {"valid": True, "point": [0.1, 0.2, -3.0]}, "outside the workspace"),
    ],
)
def test_single_view_failure_is_a_measurement_not_an_episode_error(
    rig, monkeypatch, client, fragment
):
    tools = _single_view_rig(rig, monkeypatch, client)
    response, receipt = call(tools, "locate", points=_ONE_MARK)
    assert response.exit_code == 0 and receipt["valid"] is False
    assert receipt["method"] == "single_view" and "point" not in receipt
    assert fragment in receipt["reason"] and "error" not in receipt
    audit = tools.single_view_audit
    assert (audit["calls"], audit["not_measured"], audit["service_faults"]) == (1, 1, 0)


def _http_500(**kwargs):
    import urllib.error

    raise urllib.error.HTTPError("http://127.0.0.1:1/locate", 500, "boom", {}, None)


@pytest.mark.parametrize(
    ("client", "fault"),
    [
        (_refused, "no usable answer (OSError)"),
        (_http_500, "HTTP status 500"),
        # Valid JSON that is not an object (an HTTP 200 with body null, a proxy page ...).
        (lambda **kwargs: None, "not a JSON object"),
        (lambda **kwargs: [], "not a JSON object"),
        (lambda **kwargs: "oops", "not a JSON object"),
        (lambda **kwargs: 3, "not a JSON object"),
        # An object that claims a measurement it does not carry.
        (lambda **kwargs: {"valid": True}, "without a finite 3D point"),
        (lambda **kwargs: {"valid": True, "point": "abc"}, "without a finite 3D point"),
        (lambda **kwargs: {"valid": True, "point": [math.nan, 0, 0.8]}, "finite 3D point"),
        (lambda **kwargs: {"valid": True, "point": [0.1, 0.2, True]}, "finite 3D point"),
        (lambda **kwargs: {"valid": "yes", "point": [0.1, 0.2, 0.8]}, "without valid true"),
        (lambda **kwargs: {}, "without valid true or false"),
        (lambda **kwargs: {"valid": False}, "failed measurement without a reason"),
    ],
)
def test_single_view_service_fault_is_reported_and_recorded_never_silent(
    rig, monkeypatch, client, fault
):
    tools = _single_view_rig(rig, monkeypatch, client)
    response, receipt = call(tools, "locate", points=_ONE_MARK)
    # The model gets a clear failed call (no episode error, no point) that names the
    # service as the cause, and the episode's audit counts it.
    assert response.exit_code == 0 and receipt["valid"] is False and "point" not in receipt
    assert receipt["method"] == "single_view" and receipt["error"] == "service_fault"
    assert receipt["reason"].startswith("the single-view depth service failed: ")
    assert fault in receipt["reason"] and "not caused by your mark" in receipt["reason"]
    audit = tools.single_view_audit
    assert (audit["calls"], audit["measured"], audit["service_faults"]) == (1, 0, 1)
    ((entry),) = audit["faults"]
    assert entry["camera"] == "head" and fault in entry["fault"]
    assert entry["step"] == tools._steps_used() and entry["timeout_s"] > 0


def test_single_view_audit_counts_every_call_and_keeps_the_first_faults(rig, monkeypatch):
    replies = iter([{"valid": True, "point": [0.01, 0.12, 0.78]}] + [None] * 7)
    tools = _single_view_rig(rig, monkeypatch, lambda **kwargs: next(replies))
    for _ in range(8):
        call(tools, "locate", points=_ONE_MARK)
    audit = tools.single_view_audit
    assert (audit["calls"], audit["measured"], audit["service_faults"]) == (8, 1, 7)
    assert len(audit["faults"]) == dt.SINGLE_VIEW_FAULTS_KEPT


@pytest.mark.parametrize(
    ("remaining_s", "low", "high"),
    [(None, 60.0, 60.0), (5.0, 4.0, 5.0), (0.2, 1.0, 1.0)],
)
def test_single_view_request_waits_no_longer_than_the_episode_has_left(
    rig, monkeypatch, remaining_s, low, high
):
    seen = {}

    def client(**kwargs):
        seen.update(kwargs)
        return {"valid": True, "point": [0.01, 0.12, 0.78]}

    tools = _single_view_rig(rig, monkeypatch, client)
    call(tools, "locate", timeout_s=remaining_s, points=_ONE_MARK)
    assert low <= seen["timeout_s"] <= high


@pytest.fixture
def locate_service():
    """A loopback HTTP server; ``state`` picks its reply and records what it was sent."""

    import threading
    import time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    state = {"body": b"null", "get": b"null", "delay_s": 0.0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append((self.path, None))
            self.send_response(200)
            self.send_header("Content-Length", str(len(state["get"])))
            self.end_headers()
            self.wfile.write(state["get"])

        def do_POST(self):
            sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((self.path, sent))
            time.sleep(state["delay_s"])
            self.send_response(200)
            self.send_header("Content-Length", str(len(state["body"])))
            self.end_headers()
            self.wfile.write(state["body"])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()


def test_single_view_client_goes_straight_to_the_service(rig, monkeypatch, locate_service):
    # A proxy from the environment would receive the image and cannot reach loopback.
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    locate_service["body"] = json.dumps({"valid": True, "point": [0.01, 0.12, 0.78]}).encode()
    tools = _single_view_rig(rig, monkeypatch, dt.SingleViewClient(locate_service["url"]))
    _, receipt = call(tools, "locate", points=_ONE_MARK)
    assert receipt["valid"] is True and receipt["point"] == [0.01, 0.12, 0.78]
    ((path, sent),) = locate_service["requests"]
    assert path == "/locate"
    assert set(sent) == {
        "image_png_b64",
        "intrinsics",
        "extrinsics",
        "pixel",
        "table_height_m",
        "cache_key",
    }
    # HTTP 200 with a JSON body that is not an object is a service fault.
    locate_service["body"] = b"null"
    response, receipt = call(tools, "locate", points=_ONE_MARK)
    assert response.exit_code == 0 and receipt["valid"] is False
    assert receipt["error"] == "service_fault" and "not a JSON object" in receipt["reason"]


_HEALTHY = {
    "ok": True,
    "model": "MoGe-2 ViT-L (normal)",
    "weights_sha256": "a" * 64,
    "code_sha256": "b" * 64,
}


def test_single_view_health_returns_the_identity_without_the_url(locate_service):
    locate_service["get"] = json.dumps(_HEALTHY).encode()
    identity = dt.SingleViewClient(locate_service["url"]).health()
    assert identity == {k: v for k, v in _HEALTHY.items() if k != "ok"}


@pytest.mark.parametrize(
    "reply",
    [
        None,
        [],
        {},
        {**_HEALTHY, "ok": False},
        {**_HEALTHY, "model": ""},
        {k: v for k, v in _HEALTHY.items() if k != "weights_sha256"},
        {**_HEALTHY, "weights_sha256": "A" * 64},
        {**_HEALTHY, "code_sha256": "b" * 63},
    ],
)
def test_single_view_health_refuses_a_reply_outside_the_protocol(locate_service, reply):
    locate_service["get"] = json.dumps(reply).encode()
    with pytest.raises(dt.SingleViewServiceError):
        dt.SingleViewClient(locate_service["url"]).health()


def test_single_view_health_refuses_an_unreachable_or_broken_service(locate_service):
    locate_service["get"] = b"<html>proxy</html>"
    with pytest.raises(dt.SingleViewServiceError, match="did not answer /health"):
        dt.SingleViewClient(locate_service["url"]).health()
    with pytest.raises(dt.SingleViewServiceError, match="did not answer /health"):
        dt.SingleViewClient("http://127.0.0.1:9").health(timeout_s=2)


def test_single_view_client_timeout_follows_the_caller(locate_service):
    import time

    locate_service["delay_s"] = 1.5
    client = dt.SingleViewClient(locate_service["url"])
    assert client.timeout_s == 60.0
    arguments = dict(
        image_png=_png(),
        intrinsics=np.eye(3),
        extrinsics=np.eye(4),
        pixel=[1, 1],
        table_height_m=dt.TABLE_HEIGHT_M,
        cache_key="head@0",
    )
    started = time.monotonic()
    with pytest.raises(OSError):
        client(**arguments, timeout_s=0.2)
    assert time.monotonic() - started < 1.2


def test_one_mark_is_refused_without_single_view(rig):
    _, _, tools = rig
    tools._start()
    _, receipt = call(tools, "locate", points=[{"camera": "head", "x": 300, "y": 200}])
    assert receipt["error"] == (
        f"bad_argument: points must list one to {dt.LOCATE_MAX_PAIRS} pairs of marks"
    )


class ScriptedRPC(GripperRPC):
    """GripperRPC that ends the episode, or loses the held object, at a control step."""

    def __init__(self, end_at=None, kind="terminated", slip_at=None):
        super().__init__()
        self.object_width_m["left"] = 0.04
        self.end_at, self.kind, self.slip_at = end_at, kind, slip_at
        self.chunks = 0

    def request(self, op, **kwargs):
        if op == "chunk_step":
            self.chunks += 1
            if self.slip_at is not None and self.chunks >= self.slip_at:
                self.object_width_m["left"] = None
        reply = super().request(op, **kwargs)
        if op == "chunk_step" and self.numeric is not None:
            # The object blocks a numeric close command as it blocks a boolean one.
            for index, arm in enumerate(("left", "right")):
                width = self.object_width_m[arm]
                if self.numeric[arm] == 0.0 and width is not None:
                    self.gripper[index] = width / dt.GRIPPER_MAX_OPENING_M
        if op == "chunk_step" and self.end_at is not None and self.chunks >= self.end_at:
            # RoboDojo ends the episode on the very step the task succeeds.
            reply["steps"][0].update({self.kind: True, "success": self.kind == "terminated"})
        return reply


def _scripted(tmp_path, **script):
    rpc = ScriptedRPC(**script)
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    return rpc, episode


def test_tools_report_a_finished_episode_instead_of_raising(tmp_path):
    rpc, episode = _scripted(tmp_path, end_at=2)
    episode.reset()
    tools = dt.DefaultToolset(episode)
    try:
        _, receipt = call(tools, "wait", steps=5)
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("episode_ended", 2)
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        target = [pose[0], pose[1], pose[2] - 0.05, *pose[3:]]
        for tool_id, arguments in [
            ("move", {"targets": [{"arm": "left", "pose": target}]}),
            ("grasp", {"arms": ["left"]}),
            ("release", {"arms": ["left"]}),
            ("wait", {"steps": 3}),
        ]:
            response, receipt = call(tools, tool_id, **arguments)
            assert response.exit_code == 0, tool_id
            assert (receipt["stop_reason"], receipt["steps_used"]) == ("episode_ended", 0)
            assert receipt["executed"] is False
        assert rpc.chunks == 2
    finally:
        episode.close()


def test_other_backend_errors_still_raise(rig, monkeypatch):
    _, episode, tools = rig
    tools._start()

    def broken(self, action):
        raise RuntimeError("worker connection lost")

    monkeypatch.setattr(type(episode), "execute", broken)
    with pytest.raises(RuntimeError, match="worker connection lost"):
        call(tools, "wait", steps=1)


def test_a_variant_cannot_be_granted_without_its_own_tool():
    with pytest.raises(ValueError, match="needs the tools \\['vla_act'\\]"):
        dt.validate_tool_ids(dt.TOOL_IDS, dt.TOOLSET_PROGRAMS_VLA_ID)
    without_locate = [tool_id for tool_id in dt.TOOL_IDS if tool_id != "locate"]
    with pytest.raises(ValueError, match="needs the tools \\['locate'\\]"):
        dt.validate_tool_ids(without_locate, dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID)
    # The base toolset keeps accepting any subset of its tools.
    assert dt.validate_tool_ids(without_locate) == tuple(without_locate)
    assert dt.toolset_identity() == dt.toolset_identity(dt.DEFAULT_TOOLSET_ID)


def test_projection_keeps_workspace_file_text(rig):
    from alphaapollo.tool_execution.tools import ToolResponse

    _, _, tools = rig
    tools._start()
    outcome = ToolResponse(
        call_id="w", tool_id="read", stdout="cup at [0.1, 0.2, 0.8]", exit_code=0
    )
    text = tools.project(
        {
            "tool": {"result": {"text": "cup at [0.1, 0.2, 0.8]"}},
            "remaining_steps": 9,
            "remaining_time_s": 30,
        },
        outcome,
    )
    assert text["result"] == "cup at [0.1, 0.2, 0.8]" and "error" not in text
    failed = tools.project({"tool": {"error": "no such file", "isError": True}}, outcome)
    assert failed["error"] == "no such file"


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

    pytest.importorskip("vla_eval")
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


# ---------------------------------------------------------------------------
# Active toolsets (base / P1 / general): grants, descriptions, prompt, identity
# ---------------------------------------------------------------------------

SKILLS = (("pick_and_place", "Pick one object and place it at a measured point."),)


def _sha256(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def test_active_toolsets_and_descriptions_match_contract():
    assert dt.TOOLSET_IDS == (
        "robodojo_base",
        "robodojo_programs",
        "robodojo_programs_vla",
        "robodojo_programs_single_view",
        "robodojo_programs_single_view_vla",
        "robodojo_general",
    )
    assert dt.GENERAL_TOOL_IDS == ("read", "bash", "edit", "write")
    single = dt.SPECS_BY_TOOLSET[dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID]["locate"]
    assert single.parameters["properties"]["points"]["minItems"] == 1
    for spec in (*dt.SPECS_BY_ID.values(), single, dt.VLA_ACT_GATED_SPEC):
        text = spec.description
        assert "{" not in text.replace('{"', "").replace("{'", ""), spec.tool_id
        assert ("When to use" in text) == (spec.tool_id in {"finish", "vla_act"}), spec.tool_id
        assert "Call: " in text
    move = dt.SPECS_BY_ID["move"].description
    assert f"1 to {dt.MOVE_DISTANCE_MAX_STEPS}" in move and "plus 6" in move
    assert f"steps of up to {dt.PROFILES['approach']['step_m']:g} m" in move
    assert f"to {dt.GRIPPER_MAX_OPENING_M:g} (open)" in dt.SPECS_BY_ID["observe"].description
    assert f"1 to {dt.WAIT_MAX_STEPS} control steps" in dt.SPECS_BY_ID["wait"].description
    assert f"at most {dt.LOCATE_MAX_REPROJECTION_PX:g} px" in dt.SPECS_BY_ID["locate"].description
    assert '"stalled": the arm stopped making progress' in move
    assert '"unreachable": no joint solution' in move
    assert "confirmed by\ncurrent observations" in dt.SPECS_BY_ID["finish"].description
    assert "home_pose" in dt.SPECS_BY_ID["finish"].description


def test_prompt_and_descriptions_split_the_text_and_repeat_four_rules():
    prompt = dt.system_prompt(dt.DEFAULT_TOOLSET_ID)
    descriptions = "\n".join(spec.description for spec in dt.SPECS_BY_ID.values())
    for owned in ("Rz(yaw) Ry(pitch) Rx(roll)", "reprojection_error_px", 'profile "approach"'):
        assert owned in descriptions and owned not in prompt
    assert "the move tool defines\n  the angle convention" in prompt
    for owned in ("The left arm base is at x = -0.30", "## Pick, carry, place", "## Finish"):
        assert owned in prompt and owned not in descriptions
    assert "Call finish only after every requirement is confirmed" in prompt
    repeated = {
        "a call that ran is not a physical effect": (
            "A tool call or a program that ran is not a physical effect",
            "It does not mean that it touches or\nholds anything",
        ),
        "reaching is not contact, contact is not a secure grasp": (
            "Reaching a pose is not contact. Contact is not a secure grasp",
            "contact = true does not prove a secure grasp",
        ),
        "no coordinates by eye": (
            "Do not estimate metric coordinates from an image by eye",
            "Never estimate coordinates from an image by eye",
        ),
        "fingers down": (
            "pitch = 1.5708 points the fingers straight down",
            "pitch = 1.5708 points the fingers straight down",
        ),
    }
    for rule, (in_prompt, in_description) in repeated.items():
        assert in_prompt in prompt, rule
        assert in_description in descriptions, rule


def test_prompt_variants_follow_the_grant():
    full = dt.system_prompt(dt.DEFAULT_TOOLSET_ID)
    assert full == dt.system_prompt(dt.DEFAULT_TOOLSET_ID, skills=None)
    assert full == dt.system_prompt(dt.DEFAULT_TOOLSET_ID, skills=[])
    assert full == dt.system_prompt(dt.DEFAULT_TOOLSET_ID, general_tools=True)
    assert "{" not in full and "x = -0.30" in full and "x = +0.30" in full
    assert f"opens to {dt.GRIPPER_MAX_OPENING_M:g} m" in full
    headings = [line for line in full.splitlines() if line.startswith("## ")]
    assert headings == [
        "## Robot and scene",
        "## Work from evidence",
        "## Locate",
        "## Workspace and programs",
        "## Pick, carry, place",
        "## Recover",
        "## Finish",
    ]
    for tool_id in dt.GENERAL_TOOL_IDS:
        assert f"Use {tool_id} " in full
    assert "from robot import observe, locate, move, grasp, release, wait" in full
    assert "Images from earlier turns may remain in your context" in full
    assert "0.765" not in full and "table height" not in full.lower()

    with_skills = dt.system_prompt(dt.DEFAULT_TOOLSET_ID, skills=SKILLS)
    assert [line for line in with_skills.splitlines() if line.startswith("## ")] == [
        *headings[:4],
        "## Skills",
        *headings[4:],
    ]
    section = with_skills.split("## Skills\n")[1].split("\n\n")[0]
    assert section.splitlines() == [
        "Skills are task-independent procedures with scripts that you can run or adapt.",
        "Read a skill's SKILL.md before you use it for the first time.",
        "- pick_and_place (skills/pick_and_place/SKILL.md): "
        "Pick one object and place it at a measured point.",
    ]
    assert with_skills.replace("## Skills\n" + section + "\n\n", "") == full
    two = dt.system_prompt(
        dt.DEFAULT_TOOLSET_ID, skills=[*SKILLS, ("push", "Push an object along the table.")]
    )
    assert two.count("/SKILL.md): ") == 2
    assert two.index("- pick_and_place") < two.index("- push")

    robot_only = dt.system_prompt(dt.DEFAULT_TOOLSET_ID, general_tools=False)
    assert [line for line in robot_only.splitlines() if line.startswith("## ")] == [
        *headings[:3],
        *headings[4:],
    ]
    for absent in ("program", "workspace", "notes/", "scripts/", "bash", "robot import", "Skill"):
        assert absent not in robot_only, absent
    assert "Act only\nthrough the tools." in robot_only
    assert "Keep a short record as you go" in robot_only
    with pytest.raises(ValueError, match="general tools"):
        dt.system_prompt(dt.DEFAULT_TOOLSET_ID, skills=SKILLS, general_tools=False)
    with pytest.raises(TypeError):
        dt.system_prompt(dt.DEFAULT_TOOLSET_ID, general_tools=1)


@pytest.mark.parametrize(
    "skills",
    (
        [("pick and place", "x")],
        [("../x", "x")],
        [("", "x")],
        [("a", "")],
        [("a", "two\nlines")],
        [("a", " padded ")],
        [("a", "x"), ("a", "y")],
        [("a", "x", "y")],
        ["ab"],
    ),
)
def test_prompt_refuses_malformed_skills(skills):
    with pytest.raises(ValueError):
        dt.system_prompt(dt.DEFAULT_TOOLSET_ID, skills=skills)


def test_text_is_the_same_for_every_task():
    import inspect

    from alphaapollo.domains.robotics.robodojo_requirements import DETAIL_DESCRIPTION_SHA256

    assert list(inspect.signature(dt.system_prompt).parameters) == [
        "toolset",
        "general_tools",
        "skills",
    ]
    texts = [
        *(
            dt.system_prompt(toolset, general_tools=general_tools)
            for toolset in dt.TOOLSET_IDS
            for general_tools in (True, False)
        ),
        dt.system_prompt(dt.DEFAULT_TOOLSET_ID, skills=SKILLS),
        *(
            spec.description
            for toolset in dt.TOOLSET_IDS
            for spec in dt.SPECS_BY_TOOLSET[toolset].values()
        ),
    ]
    assert len(DETAIL_DESCRIPTION_SHA256) >= 40
    for text in texts:
        lowered = text.lower()
        for task_name in DETAIL_DESCRIPTION_SHA256:
            assert task_name.lower() not in lowered
            words = re.escape(task_name.lower().replace("_", " "))
            assert not re.search(rf"\b{words}\b", lowered), task_name
    assert dt.task_message("Stack the blocks.") == "Task (official description):\nStack the blocks."


def test_identity_differs_per_variant_and_covers_the_grant():
    identities = {
        (toolset, general_tools, skills): dt.toolset_identity(
            toolset, general_tools=general_tools, skills=skills
        )
        for toolset in (
            dt.TOOLSET_PROGRAMS_ID,
            dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID,
        )
        for general_tools, skills in ((True, None), (False, None), (True, SKILLS))
    }
    hashes = {key: identity["sha256"] for key, identity in identities.items()}
    assert len(set(hashes.values())) == 6
    p1 = dt.TOOLSET_PROGRAMS_ID
    assert dt.toolset_identity(p1) == identities[p1, True, None]
    assert identities[p1, False, None]["general_tools"] == []
    assert identities[p1, True, SKILLS]["skills"] == ["pick_and_place"]
    reworded = dt.toolset_identity(p1, skills=[("pick_and_place", "Other.")])
    assert reworded["sha256"] != hashes[p1, True, SKILLS]
    assert reworded["skills"] == ["pick_and_place"]


def test_grant_is_the_seven_tools_plus_all_or_none_of_the_general_tools():
    p1 = dt.DEFAULT_TOOLSET_ID
    with_shell = ("read", "ls", "grep", "find", "write", "bash", "edit")
    robot = list(dt.TOOL_IDS)
    assert dt.validate_tool_ids(robot, p1) == dt.TOOL_IDS
    assert dt.validate_general_tool_ids(robot, p1, available=with_shell) == ()
    assert dt.validate_general_tool_ids(robot, p1, available=()) == ()
    grant = [*robot, "write", "edit", "bash", "read"]
    assert dt.validate_general_tool_ids(grant, p1, available=with_shell) == dt.GENERAL_TOOL_IDS
    today = ("read", "ls", "grep", "find", "write")
    with pytest.raises(ValueError, match=r"needs the workspace tools \['bash', 'edit'\]"):
        dt.validate_general_tool_ids(grant, p1, available=today)
    with pytest.raises(ValueError, match=r"all of .* or none of them; missing \['bash', 'edit'\]"):
        dt.validate_general_tool_ids([*robot, "read", "write"], p1, available=with_shell)
    for tool_id in dt.UNGRANTED_GENERAL_TOOL_IDS:
        with pytest.raises(ValueError, match=rf"does not grant \['{tool_id}'\]"):
            dt.validate_general_tool_ids([*grant, tool_id], p1, available=with_shell)
    with pytest.raises(ValueError, match="unknown robotics toolset 'unknown_toolset'"):
        dt.validate_general_tool_ids(grant, "unknown_toolset", available=with_shell)
    with pytest.raises(ValueError, match="has no tools"):
        dt.validate_tool_ids(grant, p1)
    without_locate = [tool_id for tool_id in robot if tool_id != "locate"]
    assert dt.validate_tool_ids(without_locate, p1) == tuple(without_locate)
    with pytest.raises(ValueError, match="needs the tools \\['locate'\\]"):
        dt.validate_tool_ids(without_locate, dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID)


def test_session_prompt_must_be_one_the_toolset_builds():
    for toolset in (
        dt.TOOLSET_BASE_ID,
        dt.TOOLSET_PROGRAMS_ID,
        dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID,
    ):
        for prompt in (
            dt.system_prompt(toolset),
            dt.system_prompt(toolset, general_tools=False),
            dt.system_prompt(toolset, skills=SKILLS),
            dt.system_prompt(
                toolset, skills=[*SKILLS, ("push", "Push an object along the table.")]
            ),
        ):
            assert dt.is_system_prompt(toolset, prompt)
        for prompt in (
            dt.system_prompt(toolset) + "\nPut the red block on the blue block.",
            dt.system_prompt(toolset, skills=SKILLS).replace(
                "## Recover", "## Recover\n- Task hint."
            ),
            dt.system_prompt(toolset, general_tools=False).replace(
                "## Finish", "## Skills\n- a: b"
            ),
            "",
        ):
            assert not dt.is_system_prompt(toolset, prompt)


def test_actions_record_the_toolset_family_that_sent_them(rig, monkeypatch):
    rpc, episode, tools = rig
    assert tools.provider == dt.PROVENANCE_PROVIDER
    seen = []
    execute = type(episode).execute

    def record(self, action):
        seen.append(action.provenance["provider"])
        return execute(self, action)

    monkeypatch.setattr(type(episode), "execute", record)
    _, receipt = call(tools, "wait", steps=1)
    assert receipt["executed"] is True
    assert seen == [dt.PROVENANCE_PROVIDER]


def test_images_reach_the_model_as_jpeg_on_request():
    import base64
    from io import BytesIO

    from PIL import Image

    # A camera-like image: texture, not a flat colour (which PNG stores in a few bytes).
    pixels = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    png = buffer.getvalue()
    (_, plain) = _blocks("HEAD", png)
    expected_png = f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}"
    assert plain["image_url"]["url"] == expected_png
    (label, jpeg) = _blocks("HEAD", png, "jpeg")
    assert label == {"type": "text", "text": "HEAD"}
    head, _, data = jpeg["image_url"]["url"].partition(",")
    assert head == "data:image/jpeg;base64"
    raw = base64.b64decode(data)
    assert raw[:3] == b"\xff\xd8\xff" and len(raw) < len(png)
    assert Image.open(BytesIO(raw)).size == (640, 480)
    # RGBA and palette PNGs convert cleanly to RGB before JPEG encoding.
    for mode, color in [("RGBA", (10, 20, 30, 128)), ("P", 7)]:
        buf = BytesIO()
        Image.new(mode, (32, 24), color).save(buf, format="PNG")
        (_, converted) = _blocks("HEAD", buf.getvalue(), "jpeg")
        conv_head, _, conv_data = converted["image_url"]["url"].partition(",")
        assert conv_head == "data:image/jpeg;base64"
        conv_raw = base64.b64decode(conv_data)
        assert conv_raw[:3] == b"\xff\xd8\xff"
        with Image.open(BytesIO(conv_raw)) as decoded:
            assert (decoded.mode, decoded.size) == ("RGB", (32, 24))
    with pytest.raises(ValueError, match="image_format must be one of"):
        dt.DefaultToolset(object(), image_format="webp")


def test_former_toolset_ids_are_refused_with_their_new_names():
    from alphaapollo.domains.robotics.tools._default_toolset.constants import (
        RENAMED_TOOLSET_IDS,
    )

    assert sorted(RENAMED_TOOLSET_IDS.values()) == sorted(dt.TOOLSET_IDS)
    assert not set(RENAMED_TOOLSET_IDS) & set(dt.TOOLSET_IDS)
    for old, new in RENAMED_TOOLSET_IDS.items():
        message = f"robotics toolset '{old}' was renamed to '{new}'"
        with pytest.raises(ValueError, match=message):
            dt.check_toolset(old)
        with pytest.raises(ValueError, match=message):
            dt.system_prompt(old)
        with pytest.raises(ValueError, match=message):
            dt.is_system_prompt(old, dt.system_prompt(new))
        with pytest.raises(ValueError, match=message):
            dt.toolset_identity(old)
        with pytest.raises(ValueError, match=message):
            dt.validate_tool_ids(dt.TOOL_IDS, old)
    unknown = "robotics toolset 'unknown_toolset'; expected one of"
    with pytest.raises(ValueError, match=unknown):
        dt.system_prompt("unknown_toolset")
    with pytest.raises(ValueError, match=unknown):
        dt.is_system_prompt("unknown_toolset", "")
    with pytest.raises(ValueError, match=unknown):
        dt.toolset_identity("unknown_toolset")


def test_default_toolset_actions_have_a_handler_parent_for_accounting(tmp_path):
    from alphaapollo.domains.robotics.planning.accounting import (
        _ALLOWED_PARENT_KINDS,
        _validate_occurrence_parents,
    )
    from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal, execution_scope

    _, episode = _scripted(tmp_path)
    episode.reset()
    tools = dt.DefaultToolset(episode)
    request = "environment/request/1"
    journal = ExecutionJournal("environment")
    try:
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        target = [pose[0], pose[1], pose[2] - 0.02, *pose[3:]]
        with execution_scope(journal, request):
            response, _ = call(tools, "move", targets=[{"arm": "left", "pose": target}])
        assert response.exit_code == 0
    finally:
        tools.close()
    rows = {row["id"]: row for row in journal.snapshot()["occurrences"]}
    kinds = [row["kind"] for row in rows.values()]
    assert kinds[0] == "handler" and "public_action" in kinds
    assert rows[next(iter(rows))]["parent_id"] == request
    for row in rows.values():
        parent = rows[row["parent_id"]]["kind"] if row["parent_id"] in rows else "root"
        assert parent in _ALLOWED_PARENT_KINDS[row["kind"]], row
    _validate_occurrence_parents(rows, {request})


class _RoboDojoJointVLA:
    """A pi0.5-shaped provider: 14-value joint_position rows in RoboDojo's action layout."""

    def __init__(self, *, declares_layout):
        from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import ACTION_LAYOUT

        if declares_layout:
            self.action_layout = ACTION_LAYOUT
        self.requests = []

    def predict(self, request):
        from alphacore.generation.vla.result import VLAResult

        from alphaapollo.domains.robotics.runtime import RobotAction

        self.requests.append(request)
        row = [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0]
        actions = tuple(RobotAction("joint_position", {"values": list(row)}) for _ in range(2))
        return VLAResult(
            actions=actions[: request.max_actions],
            provider="fake-pi05",
            model="fake",
            metadata={"inference_index": len(self.requests)},
        )

    def close(self):
        return None


@pytest.mark.parametrize("declares_layout", [True, False])
def test_default_toolset_vla_act_keeps_the_direct_vla_accounting_parents(tmp_path, declares_layout):
    """vla_act through the default toolset, wired as agent sessions wire it."""
    from alphaapollo.domains.robotics.planning.accounting import (
        _ALLOWED_PARENT_KINDS,
        _validate_occurrence_parents,
    )
    from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal, execution_scope
    from alphaapollo.domains.robotics.tools import (
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )

    _, episode = _scripted(tmp_path)
    episode.reset()
    provider = _RoboDojoJointVLA(declares_layout=declares_layout)
    vla = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode,
            tool_ids=("vla_act",),
            vla_provider=provider,
            vla_default_max_actions=dt.VLA_DEFAULT_ACTIONS,
            vla_max_actions_limit=dt.VLA_MAX_ACTIONS,
            vla_action_receipts=True,
        ),
        enforce_action_capabilities=True,
    )
    tools = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="fold the clothes")
    request = "environment/request/1"
    journal = ExecutionJournal("environment")
    try:
        with execution_scope(journal, request):
            response, _ = call(tools, "vla_act", max_actions=2)
    finally:
        tools.close()
    rows = {row["id"]: row for row in journal.snapshot()["occurrences"]}
    kinds = [row["kind"] for row in rows.values()]
    check = next(row for row in rows.values() if row["kind"] == "capability_check")
    assert check["parent_id"] == request and check["boundary"] == "pre_handler"
    if check["compatible"]:
        assert response.exit_code == 0, response.stdout
        handler = next(row for row in rows.values() if row["kind"] == "handler")
        assert handler["parent_id"] == request and "public_action" in kinds
        assert provider.requests
    else:
        assert "handler" not in kinds and "public_action" not in kinds
        assert not provider.requests
    assert check["compatible"] is declares_layout
    for row in rows.values():
        parent = rows[row["parent_id"]]["kind"] if row["parent_id"] in rows else "root"
        assert parent in _ALLOWED_PARENT_KINDS[row["kind"]], row
    _validate_occurrence_parents(rows, {request})


@pytest.mark.parametrize(
    "arguments", [{"max_actions": 999}, {"max_actions": 0}, {"instruction": "other task"}]
)
def test_default_toolset_vla_act_argument_refusal_records_its_handler(tmp_path, arguments):
    from alphaapollo.domains.robotics.planning.accounting import _validate_occurrence_parents
    from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal, execution_scope
    from alphaapollo.domains.robotics.tools import (
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )

    _, episode = _scripted(tmp_path)
    episode.reset()
    provider = _RoboDojoJointVLA(declares_layout=True)
    vla = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode,
            tool_ids=("vla_act",),
            vla_provider=provider,
            vla_default_max_actions=dt.VLA_DEFAULT_ACTIONS,
            vla_max_actions_limit=dt.VLA_MAX_ACTIONS,
            vla_action_receipts=True,
        ),
        enforce_action_capabilities=True,
    )
    tools = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="fold the clothes")
    request = "environment/request/1"
    journal = ExecutionJournal("environment")
    try:
        with execution_scope(journal, request):
            response, receipt = call(tools, "vla_act", **arguments)
    finally:
        tools.close()
    assert response.exit_code == 1 and receipt["executed"] is False
    assert "bad_argument" in receipt["error"] or "must be" in receipt["error"]
    (row,) = journal.snapshot()["occurrences"]
    assert (row["kind"], row["parent_id"], row["exit_code"]) == ("handler", request, 1)
    assert not provider.requests
    _validate_occurrence_parents({row["id"]: row}, {request})


@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [
        ("no_steps", "no_steps_left"),
        ("timeout_attr", "timeout"),
        ("timeout_method", "timeout"),
        ("episode_ended", "episode_ended"),
    ],
)
def test_default_toolset_vla_act_zero_segment_boundaries_record_handler_and_keep_grip(
    tmp_path, case, expected_reason
):
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.planning.accounting import _validate_occurrence_parents
    from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal, execution_scope
    from alphaapollo.domains.robotics.tools import (
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )

    _, episode = _scripted(tmp_path, end_at=1 if case == "episode_ended" else None)
    episode.reset()
    provider = _RoboDojoJointVLA(declares_layout=True)
    vla = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode,
            tool_ids=("vla_act",),
            vla_provider=provider,
            vla_default_max_actions=dt.VLA_DEFAULT_ACTIONS,
            vla_max_actions_limit=dt.VLA_MAX_ACTIONS,
            vla_action_receipts=True,
        ),
        enforce_action_capabilities=True,
    )
    tools = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="fold the clothes")
    request = "environment/request/1"
    journal = ExecutionJournal("environment")
    try:
        if case == "episode_ended":
            call(tools, "wait", steps=1)
            context = ExecutionContext(session_id="t")
            partial_before = dict(tools._partial)
        else:
            call(tools, "release", arms=["left"], opening_m=0.044, steps=1)
            partial_before = dict(tools._partial)
            assert partial_before == {"left": pytest.approx(0.5)}
            if case == "no_steps":
                context = SimpleNamespace(
                    max_steps=0,
                    effective_max_steps=lambda: 0,
                    effective_timeout_s=lambda: None,
                )
            elif case == "timeout_attr":
                context = SimpleNamespace(timeout_s=0.0, max_steps=None)
            else:
                context = SimpleNamespace(
                    effective_timeout_s=lambda: 0.0,
                    effective_max_steps=lambda: None,
                )
        with execution_scope(journal, request):
            response = tools.execute(
                ToolRequest(call_id="t", tool_id="vla_act", arguments={"max_actions": 10}),
                context,
            )
        receipt = response.public_receipt
        assert response.exit_code == 0
        assert receipt["executed"] is False
        assert receipt["steps_used"] == 0
        assert receipt["stop_reason"] == expected_reason
        assert list(response.cameras) == list(dt.CAMERAS)
        assert not provider.requests
        assert tools._partial == partial_before
    finally:
        tools.close()
        episode.close()
    (row,) = journal.snapshot()["occurrences"]
    assert (row["kind"], row["parent_id"], row["exit_code"]) == ("handler", request, 0)
    _validate_occurrence_parents({row["id"]: row}, {request})


def test_default_toolset_vla_act_handles_missing_stop_reason_and_terminal_precedence(
    tmp_path, monkeypatch
):
    from alphaapollo.tool_execution.tools import ToolResponse

    # Case A: sub-executor omits stop_reason -> continues segments and ends with max_actions.
    _, episode = _scripted(tmp_path / "missing")
    episode.reset()
    seen_segments: list[int] = []

    class _NoStopReasonVLA:
        def execute(self, sub_req, _sub_ctx):
            seg = sub_req.arguments["max_actions"]
            seen_segments.append(seg)
            return ToolResponse(
                call_id=sub_req.call_id,
                tool_id=sub_req.tool_id,
                stdout=json.dumps({"actions_executed": seg}),
                exit_code=0,
            )

    tools = dt.DefaultToolset(
        episode, vla=_NoStopReasonVLA(), vla_task_instruction="fold the clothes"
    )
    try:
        response, receipt = call(tools, "vla_act", max_actions=15)
        assert response.exit_code == 0
        assert seen_segments == [dt.VLA_HOLD_CHECK_ACTIONS, 5]
        assert receipt["stop_reason"] == "max_actions"
        assert receipt["steps_used"] == 15
        assert receipt["executed"] is True
    finally:
        tools.close()
        episode.close()

    # Case B: episode_ended / episode.status().done takes precedence over holding and stops loop.
    class _TerminalVLA:
        def __init__(self, ep, reported_reason: str, end_episode: bool) -> None:
            self._ep = ep
            self._reported_reason = reported_reason
            self._end_episode = end_episode
            self.calls = 0

        def execute(self, sub_req, _sub_ctx):
            self.calls += 1
            if self._end_episode:
                # Advance one step so the episode is actually terminal.
                ep_tools = dt.DefaultToolset(self._ep)
                call(ep_tools, "wait", steps=1)
            return ToolResponse(
                call_id=sub_req.call_id,
                tool_id=sub_req.tool_id,
                stdout=json.dumps(
                    {
                        "actions_executed": sub_req.arguments["max_actions"],
                        "stop_reason": self._reported_reason,
                    }
                ),
                exit_code=0,
            )

    for reported_reason, end_episode in [("episode_ended", False), ("action_limit", True)]:
        _, ep = _scripted(tmp_path / f"term_{reported_reason}_{end_episode}", end_at=1)
        ep.reset()
        vla = _TerminalVLA(ep, reported_reason, end_episode)
        t = dt.DefaultToolset(ep, vla=vla, vla_task_instruction="fold the clothes")
        monkeypatch.setattr(t, "_note_holds", lambda _obs, _lowest: "left")
        try:
            response, receipt = call(t, "vla_act", max_actions=30)
            assert response.exit_code == 0
            assert vla.calls == 1
            assert receipt["stop_reason"] == "episode_ended"
            assert "holding_arm" not in receipt
        finally:
            t.close()
            ep.close()


def test_default_toolset_vla_act_failed_zero_step_preserves_grip_and_rejects_bad_step_counts(
    tmp_path,
):
    from alphaapollo.tool_execution.tools import ToolResponse

    _, episode = _scripted(tmp_path)
    episode.reset()
    scripted_replies: list[ToolResponse] = []

    class _ScriptedFailVLA:
        def execute(self, sub_req, _sub_ctx):
            return scripted_replies.pop(0)

    tools = dt.DefaultToolset(
        episode, vla=_ScriptedFailVLA(), vla_task_instruction="fold the clothes"
    )
    try:
        call(tools, "release", arms=["left"], opening_m=0.044, steps=1)
        assert tools._partial == {"left": pytest.approx(0.5)}

        # Confirmed 0-step failure on segment 1 preserves partial gripper intent.
        scripted_replies.append(
            ToolResponse(
                call_id="t",
                tool_id="vla_act",
                stdout=json.dumps(
                    {
                        "error": "policy unreachable",
                        "actions_executed": 0,
                        "progress_uncertain": False,
                    }
                ),
                exit_code=1,
            )
        )
        response, receipt = call(tools, "vla_act", max_actions=10)
        assert response.exit_code == 1
        assert receipt["executed"] is False and receipt["steps_used"] == 0
        assert tools._partial == {"left": pytest.approx(0.5)}

        # Non-int bool or negative step count is treated as unknown progress (and never as 0).
        for bad_steps in (False, -1):
            scripted_replies.extend(
                [
                    ToolResponse(
                        call_id="t",
                        tool_id="vla_act",
                        stdout=json.dumps(
                            {
                                "actions_executed": dt.VLA_HOLD_CHECK_ACTIONS,
                                "stop_reason": "action_limit",
                            }
                        ),
                        exit_code=0,
                    ),
                    ToolResponse(
                        call_id="t",
                        tool_id="vla_act",
                        stdout=json.dumps(
                            {
                                "error": "vla_act timeout budget exhausted",
                                "actions_executed": bad_steps,
                                "progress_uncertain": False,
                            }
                        ),
                        exit_code=1,
                    ),
                ]
            )
            response, receipt = call(tools, "vla_act", timeout_s=5.0, max_actions=20)
            assert response.exit_code == 1
            assert receipt["executed"] == "unknown"
            assert "steps_used" not in receipt
            assert "note" in receipt
    finally:
        tools.close()
        episode.close()
