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


def _single_view_rig(rig, monkeypatch, client, *, faults=True):
    from types import SimpleNamespace

    _, episode, _ = rig
    # faults: the v1 family's service-fault receipts and audit; off is v0 single view.
    tools = dt.DefaultToolset(episode, single_view=client, single_view_faults=faults)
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


@pytest.mark.parametrize(
    ("client", "fragment"),
    [
        (_refused, "single-view depth is unavailable (OSError); use two cameras"),
        (_http_500, "single-view depth is unavailable (HTTPError); use two cameras"),
        (lambda **kwargs: None, "unusable reply; use two cameras"),
        (lambda **kwargs: [], "unusable reply; use two cameras"),
        (lambda **kwargs: {"valid": True}, "unusable point"),
        (lambda **kwargs: {"valid": True, "point": [math.nan, 0, 0.8]}, "unusable point"),
        (lambda **kwargs: {"valid": "yes", "point": [0.1, 0.2, 0.8]}, "no depth at this pixel"),
        (lambda **kwargs: {}, "no depth at this pixel"),
        (lambda **kwargs: {"valid": False}, "no depth at this pixel"),
        (lambda **kwargs: {"valid": False, "reason": "pixel outside"}, "pixel outside"),
        (lambda **kwargs: {"valid": True, "point": [1e30, 0, 0]}, "outside the workspace"),
    ],
)
def test_v0_single_view_keeps_every_fault_a_failed_measurement(rig, monkeypatch, client, fragment):
    # v0 single view is unchanged from earlier methods: no service_fault, nothing counted.
    tools = _single_view_rig(rig, monkeypatch, client, faults=False)
    response, receipt = call(tools, "locate", points=_ONE_MARK)
    assert response.exit_code == 0 and receipt["valid"] is False and "point" not in receipt
    assert receipt["method"] == "single_view" and fragment in receipt["reason"]
    assert "error" not in receipt
    assert tools.single_view_audit["calls"] == 0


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
    assert receipt["error"] == "bad_argument: points must list exactly two marks"


def _pick_place_tools(rig):
    _, episode, _ = rig
    tools = dt.DefaultToolset(episode)
    tools._start()
    return tools


def test_pick_and_place_runs_every_stage_and_counts_steps(rig):
    rpc, episode, _ = rig
    tools = _pick_place_tools(rig)
    rpc.object_width_m["left"] = 0.04
    _, start = call(tools, "observe")
    x, y, z = start["arms"]["left"]["pose"][:3]
    before = episode.status().episode_steps_used
    response, receipt = call(
        tools,
        "pick_and_place",
        arm="left",
        pick=[x, y, z - 0.10],
        place=[x + 0.05, y, z - 0.10],
        yaw=0.0,
        object_height_m=0.04,
    )
    assert response.exit_code == 0
    assert receipt["result"] == "placed", receipt
    assert receipt["contact_at_grasp"] is True
    stages = [stage["stage"] for stage in receipt["stages"]]
    assert stages[:4] == ["open", "approach_pick", "descend_pick", "grasp"]
    assert stages[-2:] == ["release", "retreat"]
    assert receipt["steps_used"] == episode.status().episode_steps_used - before
    assert list(response.cameras) == ["head", "left_wrist"]


def test_pick_and_place_without_contact_opens_and_rises(rig):
    _, _, _ = rig
    tools = _pick_place_tools(rig)
    _, start = call(tools, "observe")
    x, y, z = start["arms"]["left"]["pose"][:3]
    _, receipt = call(
        tools,
        "pick_and_place",
        arm="left",
        pick=[x, y, z - 0.10],
        place=[x, y + 0.05, z - 0.10],
        yaw=0.0,
    )
    assert receipt["result"] == "grasp" and receipt["contact_at_grasp"] is False
    assert [stage["stage"] for stage in receipt["stages"]][-2:] == ["recover_open", "recover_rise"]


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


def _pick_place_call(tools, budget=None, place_drop=0.10, **extra):
    _, start = call(tools, "observe")
    x, y, z = start["arms"]["left"]["pose"][:3]
    arguments = dict(
        arm="left",
        pick=[x, y, z - 0.10],
        place=[x + 0.05, y, z - place_drop],
        yaw=0.0,
        object_height_m=0.04,
    )
    return call(tools, "pick_and_place", budget=budget, **{**arguments, **extra})


def _stage_rows(receipt):
    return [(row["stage"], row["stop_reason"], row["steps"]) for row in receipt["stages"]]


# The undisturbed macro: open 1-10, approach_pick 11-18, descend_pick 19-30, grasp 31-40,
# lift 41-45, carry 46-48, descend_place 49-58, release 59-68, retreat 69-70.
@pytest.mark.parametrize(
    ("end_at", "kind", "stage"),
    [
        (5, "terminated", "open"),
        (25, "terminated", "descend_pick"),
        (35, "terminated", "grasp"),
        (35, "truncated", "grasp"),
        (43, "terminated", "lift"),
        (45, "terminated", "lift"),
        (47, "terminated", "carry"),
        (62, "terminated", "release"),
    ],
)
def test_pick_and_place_sends_nothing_after_the_episode_ended(tmp_path, end_at, kind, stage):
    rpc, episode = _scripted(tmp_path, end_at=end_at, kind=kind)
    episode.reset()
    tools = dt.DefaultToolset(episode)
    try:
        response, receipt = _pick_place_call(tools)
        assert response.exit_code == 0
        assert (receipt["result"], receipt["reason"]) == (stage, "episode_ended")
        rows = _stage_rows(receipt)
        assert rows[-1][:2] == (stage, "episode_ended")
        assert not [row for row in rows if row[0].startswith("recover")]
        # Not one control step after the one that ended the episode.
        assert rpc.chunks == end_at == receipt["steps_used"] == sum(row[2] for row in rows)
        # The gap of fingers that were still closing says nothing about contact.
        assert ("contact_at_grasp" in receipt) == (end_at > 40)
        assert episode.status().done
    finally:
        episode.close()


@pytest.mark.parametrize("end_at", [25, 45])
def test_environment_keeps_a_success_that_ends_the_episode_inside_the_macro(tmp_path, end_at):
    import time

    from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
    from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
    from alphaapollo.tool_execution.environments import EnvironmentContext
    from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
    from alphaapollo.tool_execution.tools import ToolCatalog

    rpc, episode = _scripted(tmp_path, end_at=end_at)
    toolset = dt.DefaultToolset(episode)
    tool_ids = dt.TOOL_IDS_BY_TOOLSET[dt.TOOLSET_PICK_PLACE_ID]
    specs = dt.SPECS_BY_TOOLSET[dt.TOOLSET_PICK_PLACE_ID]
    executors = {tool_id: toolset for tool_id in tool_ids if tool_id != "finish"}
    png = _png()
    env = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message("Stack the blocks."),
        task_id="tower-3",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog(tuple(specs[tool_id] for tool_id in tool_ids)),
        max_episode_steps=400,
        deadline_monotonic=time.monotonic() + 600,
        load_artifact=lambda ref: png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    try:
        start = env.init(
            EnvironmentContext(
                session_id="toolset",
                actor="solver",
                task_id="tower-3",
                user_prompt=dt.task_message("Stack the blocks."),
                task_payload={},
            )
        )
        first = json.loads([b["text"] for b in start.observation if b.get("type") == "text"][1])
        x, y, z = first["arms"]["left"]["pose"][:3]
        arguments = dict(
            arm="left",
            pick=[x, y, z - 0.10],
            place=[x + 0.05, y, z - 0.10],
            yaw=0.0,
            object_height_m=0.04,
        )
        transition = env.step(
            {
                "id": "macro",
                "type": "function",
                "function": {"name": "pick_and_place", "arguments": json.dumps(arguments)},
            }
        )
        assert transition.done and transition.success is True
        assert transition.metadata["termination_reason"] == "task_success"
        assert "internal_error" not in transition.metadata
        assert rpc.chunks == end_at
    finally:
        env.close()
        episode.close()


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
        response, receipt = _pick_place_call(tools)
        assert (receipt["result"], receipt["reason"]) == ("open", "episode_ended")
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


@pytest.mark.parametrize("budget", [30, 35])
def test_pick_and_place_stops_where_the_step_limit_runs_out(rig, budget):
    rpc, episode, _ = rig
    tools = _pick_place_tools(rig)
    rpc.object_width_m["left"] = 0.04
    before = episode.status().episode_steps_used
    response, receipt = _pick_place_call(tools, budget=budget)
    assert response.exit_code == 0
    # As for grasp itself, an episode whose step limit is used up is over; fingers that
    # did not finish closing (or never started) say nothing about contact.
    assert (receipt["result"], receipt["reason"]) == ("grasp", "episode_ended")
    assert "contact_at_grasp" not in receipt
    rows = _stage_rows(receipt)
    assert rows[3:] == [("grasp", "episode_ended", budget - 30)]
    assert sum(row[2] for row in rows) == receipt["steps_used"] == budget
    assert episode.status().episode_steps_used - before == budget


def test_pick_and_place_does_not_call_an_unfinished_grasp_no_contact(rig, monkeypatch):
    rpc, _, _ = rig
    tools = _pick_place_tools(rig)
    rpc.object_width_m["left"] = 0.04

    def timed_out(request, *, deadline, remaining_steps):
        receipt = {"executed": False, "stop_reason": "timeout", "steps_used": 0, "arms": {}}
        return dt.ToolsetResponse(request, receipt)

    monkeypatch.setattr(tools, "_grasp", timed_out)
    _, receipt = _pick_place_call(tools)
    assert receipt["result"] == "grasp"
    assert receipt["reason"] == (
        "the gripper did not finish closing (timeout), so contact was not measured"
    )
    assert "contact_at_grasp" not in receipt
    assert [row[0] for row in _stage_rows(receipt)][-2:] == ["recover_open", "recover_rise"]


def test_pick_and_place_keeps_the_other_arm_partly_open(tmp_path):
    rpc, episode = _scripted(tmp_path)
    episode.reset()
    tools = dt.DefaultToolset(episode)
    try:
        call(tools, "release", arms=["left", "right"], opening_m=0.03)
        assert set(tools._partial) == {"left", "right"}
        response, receipt = _pick_place_call(tools)
        assert receipt["result"] == "placed", receipt
        assert receipt["contact_at_grasp"] is True
        # The macro's own arm opened fully, closed on the object and opened again; the
        # other arm kept the opening it was released to through every step.
        assert tools._partial == {"right": pytest.approx(0.03 / dt.GRIPPER_MAX_OPENING_M)}
        assert receipt["arms"]["right"]["opening_m"] == 0.03
        assert receipt["arms"]["left"]["opening_m"] == dt.GRIPPER_MAX_OPENING_M
    finally:
        episode.close()


def test_pick_and_place_counts_every_move_call_of_a_stage(rig):
    rpc, episode, _ = rig
    tools = _pick_place_tools(rig)
    rpc.object_width_m["left"] = 0.04
    before = episode.status().episode_steps_used
    _, receipt = _pick_place_call(tools, place_drop=0.35)
    assert receipt["result"] == "placed", receipt
    steps = {row[0]: row[2] for row in _stage_rows(receipt)}
    # 0.35 m at 0.01 m per step needs more than one move call (24 steps each).
    assert steps["descend_place"] > dt.MOVE_MAX_STEPS
    total = sum(row[2] for row in _stage_rows(receipt))
    assert total == receipt["steps_used"] == episode.status().episode_steps_used - before


def test_pick_and_place_recovers_when_the_object_slips_during_the_lift(tmp_path):
    rpc, episode = _scripted(tmp_path, slip_at=42)
    episode.reset()
    tools = dt.DefaultToolset(episode)
    try:
        response, receipt = _pick_place_call(tools)
        assert response.exit_code == 0
        assert receipt["result"] == "lift"
        assert receipt["reason"] == "the object slipped out during the lift"
        assert receipt["contact_at_grasp"] is True
        rows = _stage_rows(receipt)
        assert [row[0] for row in rows[-3:]] == ["lift", "recover_open", "recover_rise"]
        assert rows[-2][1] == "completed" and rows[-1][1] == "reached"
        assert receipt["arms"]["left"]["opening_m"] == dt.GRIPPER_MAX_OPENING_M
    finally:
        episode.close()


def test_variant_identities_differ_and_none_of_them_moved():
    identities = {toolset: dt.toolset_identity(toolset)["sha256"] for toolset in dt.V0_TOOLSET_IDS}
    # Results were measured with exactly these texts: a new hash is a new method.
    assert identities == {
        dt.TOOLSET_ID: "624dbb12b614ff90495aa6f4e228f43e9b1f2fe70b9bcaa5c8d451b6feeecdcd",
        dt.TOOLSET_SINGLE_VIEW_ID: (
            "9e182005cbe36f958e279992b1a5762648ea781c5a0ca3ed42a4eaeef2f1c29e"
        ),
        dt.TOOLSET_PICK_PLACE_ID: (
            "14c09b07e6bebc7920b68cce752b85c52c996d73a518a7a323b7cec211f904fd"
        ),
    }
    assert len(set(identities.values())) == 3
    assert dt.toolset_identity() == dt.toolset_identity(dt.TOOLSET_ID)


def test_a_variant_cannot_be_granted_without_its_own_tool():
    with pytest.raises(ValueError, match="needs the tools \\['pick_and_place'\\]"):
        dt.validate_tool_ids(dt.TOOL_IDS, dt.TOOLSET_PICK_PLACE_ID)
    without_locate = [tool_id for tool_id in dt.TOOL_IDS if tool_id != "locate"]
    with pytest.raises(ValueError, match="needs the tools \\['locate'\\]"):
        dt.validate_tool_ids(without_locate, dt.TOOLSET_SINGLE_VIEW_ID)
    # The base toolset keeps accepting any subset of its tools.
    assert dt.validate_tool_ids(without_locate) == tuple(without_locate)


def test_pick_and_place_refuses_bad_arguments_and_is_not_in_the_default_grant(rig):
    tools = _pick_place_tools(rig)
    _, receipt = call(tools, "pick_and_place", arm="left", pick=[0, 0], place=[0, 0, 0.8], yaw=0.0)
    assert receipt["error"] == "bad_argument: pick must be three numbers [x, y, z] in metres"
    _, receipt = call(
        tools,
        "pick_and_place",
        arm="left",
        pick=[0, 0, 0.8],
        place=[0, 0, 0.8],
        yaw=0.0,
        grasp_depth_m=0.5,
    )
    assert receipt["error"].startswith("bad_argument: grasp_depth_m = 0.5")
    with pytest.raises(ValueError, match="pick_and_place"):
        dt.validate_tool_ids([*dt.TOOL_IDS, "pick_and_place"])
    assert dt.validate_tool_ids([*dt.TOOL_IDS, "pick_and_place"], dt.TOOLSET_PICK_PLACE_ID)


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
# robodojo_default_v1: grants, descriptions, system prompt, identity
# ---------------------------------------------------------------------------

SKILLS = (("pick_and_place", "Pick one object and place it at a measured point."),)


def _sha256(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def test_v0_texts_and_identities_are_pinned_whatever_v1_adds():
    """v0 and v0.1 results stay comparable: their texts and identities are byte-identical."""

    assert dt.TOOLSET_IDS == (
        *dt.V0_TOOLSET_IDS,
        *dt.V1_TOOLSET_IDS,
        *dt.V1_1_TOOLSET_IDS,
        *dt.VLA_TOOLSET_IDS,
        *dt.V1_2_TOOLSET_IDS,
        *dt.V1_2_1_TOOLSET_IDS,
    )
    assert dt.V0_TOOLSET_IDS == (
        "robodojo_default_v0",
        "robodojo_default_v0_single_view",
        "robodojo_default_v0_pick_place",
    )
    prompt = "ba6a3fd03cf8fc02e56a0454af48a803592024a38eec2856cc3793ebc3561179"
    assert {t: _sha256(dt.SYSTEM_PROMPT_BY_TOOLSET[t]) for t in dt.V0_TOOLSET_IDS} == {
        dt.TOOLSET_ID: prompt,
        dt.TOOLSET_SINGLE_VIEW_ID: prompt,
        dt.TOOLSET_PICK_PLACE_ID: (
            "6164345d248ae7f8ba99048e4394591056546acc7ef3835b4e327b0e30f610c8"
        ),
    }
    assert set(dt.SYSTEM_PROMPT_BY_TOOLSET) == set(dt.V0_TOOLSET_IDS)
    base = {
        "toolset": dt.TOOLSET_ID,
        "version": "v0",
        "sha256": "624dbb12b614ff90495aa6f4e228f43e9b1f2fe70b9bcaa5c8d451b6feeecdcd",
    }
    # The grant never enters a v0 identity: v0 with the workspace file tools is v0.
    for general_tools in (True, False):
        assert dt.toolset_identity(dt.TOOLSET_ID, general_tools=general_tools) == base
        for toolset in dt.V0_TOOLSET_IDS:
            assert (
                dt.system_prompt(toolset, general_tools=general_tools)
                == (dt.SYSTEM_PROMPT_BY_TOOLSET[toolset])
            )
            assert dt.is_system_prompt(toolset, dt.SYSTEM_PROMPT_BY_TOOLSET[toolset])
    with pytest.raises(ValueError, match="has no skills"):
        dt.toolset_identity(dt.TOOLSET_ID, skills=SKILLS)
    assert not dt.is_system_prompt(dt.TOOLSET_ID, dt.build_system_prompt())


def test_v1_keeps_the_seven_tools_and_their_schemas():
    for toolset in dt.V1_TOOLSET_IDS:
        specs = dt.SPECS_BY_TOOLSET[toolset]
        assert dt.TOOL_IDS_BY_TOOLSET[toolset] == dt.TOOL_IDS == tuple(specs)
        v0 = dt.SPECS_BY_TOOLSET[toolset.replace("_v1", "_v0")]
        for tool_id in dt.TOOL_IDS:
            assert specs[tool_id].parameters == v0[tool_id].parameters, tool_id
            assert specs[tool_id].adaptations == v0[tool_id].adaptations
            # finish repeats v0's condition on purpose (see FINISH_V1_DESCRIPTION).
            if tool_id != "finish":
                assert specs[tool_id].description != v0[tool_id].description
    single = dt.SPECS_BY_TOOLSET[dt.TOOLSET_V1_SINGLE_VIEW_ID]
    assert single["locate"].parameters["properties"]["points"]["minItems"] == 1
    assert {k: v for k, v in single.items() if k != "locate"} == {
        k: v for k, v in dt.V1_SPECS_BY_ID.items() if k != "locate"
    }
    assert dt.GENERAL_TOOL_IDS == ("read", "bash", "edit", "write")


def test_v1_descriptions_state_one_tool_contract_generated_from_constants():
    specs = dt.V1_SPECS_BY_ID
    single = dt.SPECS_BY_TOOLSET[dt.TOOLSET_V1_SINGLE_VIEW_ID]["locate"]
    for spec in (*specs.values(), single):
        text = spec.description
        assert "{" not in text.replace('{"', "").replace("{'", ""), spec.tool_id
        # No cross-tool procedure: the v0 "When to use" paragraphs are gone, except
        # finish's, a deliberate repeat of the prompt's Finish rule (early termination
        # was a frequent failure).
        assert ("When to use" in text) == (spec.tool_id == "finish"), spec.tool_id
        assert "Call: " in text or "One camera: " in text
    move = specs["move"].description
    assert f"1 to {dt.MOVE_MAX_STEPS} control steps" in move
    assert f"steps of up to {dt.PROFILES['approach']['step_m']:g} m" in move
    assert f"to {dt.GRIPPER_MAX_OPENING_M:g} (open)" in specs["observe"].description
    assert f"1 to {dt.WAIT_MAX_STEPS} control steps" in specs["wait"].description
    assert f"at most {dt.LOCATE_MAX_REPROJECTION_PX:g} px" in specs["locate"].description
    # What a stop reason means stays with move; what to do next is the prompt's.
    assert '"stalled": the arm stopped making progress' in move
    assert '"unreachable": no joint solution' in move
    for procedure in ("Move back to clear space", "Try the other arm", "return home"):
        assert procedure not in move
    assert "locate the object again" not in specs["grasp"].description
    # The one deliberate duplicate: finish states the prompt's Finish rule again.
    assert "confirmed by\ncurrent observations" in specs["finish"].description
    assert "home_pose" in specs["finish"].description
    assert "Add your own offset" not in specs["locate"].description
    total = sum(len(spec.description) for spec in specs.values())
    assert total < sum(len(spec.description) for spec in dt.SPECS_BY_ID.values())


def test_v1_prompt_and_descriptions_split_the_text_and_repeat_four_rules():
    prompt = dt.build_system_prompt()
    descriptions = "\n".join(spec.description for spec in dt.V1_SPECS_BY_ID.values())
    # Only in the description of the tool that owns it.
    for owned in ("Rz(yaw) Ry(pitch) Rx(roll)", "reprojection_error_px", 'profile "approach"'):
        assert owned in descriptions and owned not in prompt
    assert "the move tool defines\n  the angle convention" in prompt
    # Only in the prompt: robot and scene facts, and procedure across tools.
    for owned in ("The left arm base is at x = -0.30", "## Pick, carry, place", "## Finish"):
        assert owned in prompt and owned not in descriptions
    assert "Call finish only after every requirement is confirmed" in prompt
    # The deliberate duplicates.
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


def test_v1_prompt_variants_follow_the_grant():
    full = dt.build_system_prompt()
    assert full == dt.build_system_prompt(None) == dt.build_system_prompt([])
    assert full == dt.build_system_prompt(general_tools=True)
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
    assert "Keep a short record in notes/ as you go" in full
    # True with every image kept and with a window of the latest images.
    assert "Images from earlier turns may remain in your context" in full
    assert "0.765" not in full and "table height" not in full.lower()

    with_skills = dt.build_system_prompt(SKILLS)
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
    # The section is the only difference, and it disappears as a whole.
    assert with_skills.replace("## Skills\n" + section + "\n\n", "") == full
    two = dt.build_system_prompt([*SKILLS, ("push", "Push an object along the table.")])
    assert two.count("/SKILL.md): ") == 2
    assert two.index("- pick_and_place") < two.index("- push")

    robot_only = dt.build_system_prompt(general_tools=False)
    assert [line for line in robot_only.splitlines() if line.startswith("## ")] == [
        *headings[:3],
        *headings[4:],
    ]
    for absent in ("program", "workspace", "notes/", "scripts/", "bash", "robot import", "Skill"):
        assert absent not in robot_only, absent
    assert "Act only\nthrough the tools." in robot_only
    assert "Keep a short record as you go" in robot_only
    # Everything from the pick procedure on is shared.
    tail = full[full.index("## Pick, carry, place") :]
    assert robot_only.endswith(tail) and with_skills.endswith(tail)
    with pytest.raises(ValueError, match="general tools"):
        dt.build_system_prompt(SKILLS, general_tools=False)
    with pytest.raises(TypeError):
        dt.build_system_prompt(general_tools=1)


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
def test_v1_prompt_refuses_malformed_skills(skills):
    with pytest.raises(ValueError):
        dt.build_system_prompt(skills)


def test_v1_text_is_the_same_for_every_task():
    import inspect

    from alphaapollo.domains.robotics.robodojo_requirements import DETAIL_DESCRIPTION_SHA256

    # The prompt is a function of the grant only: nothing about a task can reach it.
    assert list(inspect.signature(dt.build_system_prompt).parameters) == ["skills", "general_tools"]
    assert list(inspect.signature(dt.system_prompt).parameters) == [
        "toolset",
        "general_tools",
        "skills",
    ]
    prompts = {
        dt.system_prompt(toolset, general_tools=general_tools)
        for toolset in dt.V1_TOOLSET_IDS
        for general_tools in (True, False)
    }
    assert prompts == {dt.build_system_prompt(), dt.build_system_prompt(general_tools=False)}
    texts = [
        *prompts,
        dt.build_system_prompt(SKILLS),
        *(
            spec.description
            for toolset in dt.V1_TOOLSET_IDS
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


def test_v1_identity_differs_per_variant_and_covers_the_grant():
    identities = {
        (toolset, general_tools, skills): dt.toolset_identity(
            toolset, general_tools=general_tools, skills=skills
        )
        for toolset in dt.V1_TOOLSET_IDS
        for general_tools, skills in ((True, None), (False, None), (True, SKILLS))
    }
    hashes = {key: identity["sha256"] for key, identity in identities.items()}
    assert len(set(hashes.values())) == 6
    v0 = {dt.toolset_identity(toolset)["sha256"] for toolset in dt.V0_TOOLSET_IDS}
    assert not v0 & set(hashes.values())
    # The default call is the default system: general tools granted, no skills.
    assert dt.toolset_identity(dt.TOOLSET_V1_ID) == identities[dt.TOOLSET_V1_ID, True, None]
    assert identities[dt.TOOLSET_V1_ID, True, None] == {
        "toolset": "robodojo_default_v1",
        "version": "v1",
        "sha256": "69028d771470b637c578d93862bce7c4363fa2eb6e71c876d87b914249c8620e",
        "general_tools": ["read", "bash", "edit", "write"],
        "skills": [],
    }
    # A new hash is a new method: these texts are what the v1 runs measure.
    assert hashes[dt.TOOLSET_V1_SINGLE_VIEW_ID, True, None] == (
        "e5d7b24fd14393156e6939e083f4182ea861910eafc32851462a3a5ac06aa23a"
    )
    assert hashes[dt.TOOLSET_V1_ID, False, None] == (
        "d4ec70071842cc33b292a8bf29e1ae67a5605655915107c632d44b1663fe422d"
    )
    assert identities[dt.TOOLSET_V1_ID, False, None]["general_tools"] == []
    assert identities[dt.TOOLSET_V1_ID, True, SKILLS]["skills"] == ["pick_and_place"]
    # A reworded skill description is another prompt, so another identity.
    reworded = dt.toolset_identity(dt.TOOLSET_V1_ID, skills=[("pick_and_place", "Other.")])
    assert reworded["sha256"] != hashes[dt.TOOLSET_V1_ID, True, SKILLS]
    assert reworded["skills"] == ["pick_and_place"]


def test_v1_grant_is_the_seven_tools_plus_all_or_none_of_the_general_tools():
    v1 = dt.TOOLSET_V1_ID
    with_shell = ("read", "ls", "grep", "find", "write", "bash", "edit")
    robot = list(dt.TOOL_IDS)
    assert dt.validate_tool_ids(robot, v1) == dt.TOOL_IDS
    assert dt.validate_general_tool_ids(robot, v1, available=with_shell) == ()
    # Robot tools only needs nothing from the workspace.
    assert dt.validate_general_tool_ids(robot, v1, available=()) == ()
    grant = [*robot, "write", "edit", "bash", "read"]
    assert dt.validate_general_tool_ids(grant, v1, available=with_shell) == dt.GENERAL_TOOL_IDS
    # Before the container shell exists the missing tools are named.
    today = ("read", "ls", "grep", "find", "write")
    with pytest.raises(ValueError, match=r"needs the workspace tools \['bash', 'edit'\]"):
        dt.validate_general_tool_ids(grant, v1, available=today)
    with pytest.raises(ValueError, match=r"all of .* or none of them; missing \['bash', 'edit'\]"):
        dt.validate_general_tool_ids([*robot, "read", "write"], v1, available=with_shell)
    for tool_id in dt.UNGRANTED_GENERAL_TOOL_IDS:
        with pytest.raises(ValueError, match=rf"does not grant \['{tool_id}'\]"):
            dt.validate_general_tool_ids([*grant, tool_id], v1, available=with_shell)
    with pytest.raises(ValueError, match="does not own general tools"):
        dt.validate_general_tool_ids(grant, dt.TOOLSET_ID, available=with_shell)
    # General tools are the workspace's, never the toolset's own.
    with pytest.raises(ValueError, match="has no tools"):
        dt.validate_tool_ids(grant, v1)
    without_locate = [tool_id for tool_id in robot if tool_id != "locate"]
    assert dt.validate_tool_ids(without_locate, v1) == tuple(without_locate)
    with pytest.raises(ValueError, match="needs the tools \\['locate'\\]"):
        dt.validate_tool_ids(without_locate, dt.TOOLSET_V1_SINGLE_VIEW_ID)


def test_v1_session_prompt_must_be_one_the_toolset_builds():
    for toolset in dt.V1_TOOLSET_IDS:
        for prompt in (
            dt.build_system_prompt(),
            dt.build_system_prompt(general_tools=False),
            dt.build_system_prompt(SKILLS),
            dt.build_system_prompt([*SKILLS, ("push", "Push an object along the table.")]),
        ):
            assert dt.is_system_prompt(toolset, prompt)
        for prompt in (
            dt.SYSTEM_PROMPT,
            dt.build_system_prompt() + "\nPut the red block on the blue block.",
            dt.build_system_prompt(SKILLS).replace("## Recover", "## Recover\n- Task hint."),
            dt.build_system_prompt(general_tools=False).replace("## Finish", "## Skills\n- a: b"),
            "",
        ):
            assert not dt.is_system_prompt(toolset, prompt)


def test_actions_record_the_toolset_family_that_sent_them(rig, monkeypatch):
    rpc, episode, tools = rig
    assert tools.provider == dt.TOOLSET_ID
    v1 = dt.DefaultToolset(episode, provider=dt.TOOLSET_V1_ID)
    seen = []
    execute = type(episode).execute

    def record(self, action):
        seen.append(action.provenance["provider"])
        return execute(self, action)

    monkeypatch.setattr(type(episode), "execute", record)
    for toolset in (tools, v1):
        _, receipt = call(toolset, "wait", steps=1)
        assert receipt["executed"] is True
    assert seen == [dt.TOOLSET_ID, dt.TOOLSET_V1_ID]


def test_images_reach_the_model_as_jpeg_on_request():
    import base64
    from io import BytesIO

    from PIL import Image

    # A camera-like image: texture, not a flat colour (which PNG stores in a few bytes).
    pixels = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    png = buffer.getvalue()
    (_, plain) = dt._blocks("HEAD", png)
    expected_png = f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}"
    assert plain["image_url"]["url"] == expected_png
    (label, jpeg) = dt._blocks("HEAD", png, "jpeg")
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
        (_, converted) = dt._blocks("HEAD", buf.getvalue(), "jpeg")
        conv_head, _, conv_data = converted["image_url"]["url"].partition(",")
        assert conv_head == "data:image/jpeg;base64"
        conv_raw = base64.b64decode(conv_data)
        assert conv_raw[:3] == b"\xff\xd8\xff"
        with Image.open(BytesIO(conv_raw)) as decoded:
            assert (decoded.mode, decoded.size) == ("RGB", (32, 24))
    with pytest.raises(ValueError, match="image_format must be one of"):
        dt.DefaultToolset(object(), image_format="webp")
