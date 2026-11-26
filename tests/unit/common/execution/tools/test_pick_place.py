"""pick_place on the constructed native RPC servo: stage accounting and outcomes.

The fake reaches every commanded pose in one step, so this checks sequencing,
gripper evidence and budgets, not Isaac Sim kinematics.
"""

import json

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.pose import rotate_quaternion
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools.primitives import _X5_FORWARD_QUATERNION
from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_named_arm_primitives import ServoRPC


def _pad_centre(target):
    """Pad centre of a commanded link pose (wxyz quaternion), as the skill defines it."""
    w, x, y, z = target["quaternion_wxyz"]
    local = np.array([0.1493, 0.0, -0.00085])
    axis = np.array([x, y, z])
    return (
        np.asarray(target["position"])
        + local
        + 2 * np.cross(axis, np.cross(axis, local) + w * local)
    )


_RESET = ([-0.2995, -0.3523, 0.9215], [0.3005, -0.3523, 0.9215])
# The fake's joints for any pose away from the reset pose (unequal, below the fold).
_MOVED_JOINTS = np.array([0.10, 0.30, 0.20, -0.15, 0.05, 0.25])


class GraspRPC(ServoRPC):
    """Jaws stall on an object when they close at its position, else close fully."""

    def __init__(self):
        super().__init__()
        self.positions = [[-0.2995, -0.3523, 0.9215], [0.3005, -0.3523, 0.9215]]
        self.objects: list[list[float]] = []
        self.opening = [1.0, 1.0]
        self.held: list[int | None] = [None, None]
        self.reach = 10.0
        self.slip_after_close = False
        self.measured_fingers = False
        self.ik_available = True
        self.ik_blocked_calls = 0  # the first N reach checks report the grasp leg blocked
        self.ik_calls = []
        self.miss_at_wrist = None  # a wrist quaternion (xyzw) at which the arm stops 15 mm short
        self.floor_z = None  # something solid: the pad centre cannot go below this height
        # Arm joints; an arm with any joint past 0.5 rad is folded: Cartesian targets
        # leave it where it is, and only joint commands back to zero bring it home.
        self.joints = np.zeros((2, 6))

    def request(self, op, **kwargs):
        if op == "ik_plan":
            # Same workspace rule as the motion below: the link cannot leave its disc.
            self.ik_calls.append(kwargs)
            if not self.ik_available:
                return {"step_id": kwargs["step_id"], "error": "reach check failed: ValueError"}
            index = ("left", "right").index(kwargs["arm"])
            home = np.array([-0.30, -0.35] if index == 0 else [0.30, -0.35])
            rows = []
            for leg, waypoint in enumerate(kwargs["waypoints"]):
                short = max(
                    0.0,
                    float(np.linalg.norm(np.asarray(waypoint["position"][:2]) - home)) - self.reach,
                )
                if leg == 1 and len(self.ik_calls) <= self.ik_blocked_calls:
                    short = 0.05
                rows.append(
                    {
                        "reached": short == 0.0,
                        "position_error_m": round(short, 4),
                        "orientation_error_rad": 0.0,
                        "iterations": 1,
                    }
                )
            return {"step_id": kwargs["step_id"], "physical_steps": 0, "waypoints": rows}
        if op == "eef_joint_target":
            limited = {}
            for index, name in enumerate(("left", "right")):
                target = dict(kwargs["targets"][name])
                w, x, y, z = target["quaternion_wxyz"]
                if (
                    self.miss_at_wrist is not None
                    and abs(float(np.dot([x, y, z, w], self.miss_at_wrist))) > 0.999
                ):
                    target["position"] = [target["position"][0] + 0.015, *target["position"][1:]]
                if self.floor_z is not None:
                    below = self.floor_z - float(_pad_centre(target)[2])
                    if below > 0:
                        target["position"] = [
                            *target["position"][:2],
                            target["position"][2] + below,
                        ]
                if np.max(np.abs(self.joints[index])) > 0.5:
                    target["position"] = list(self.positions[index])
                else:
                    # Joints follow the pose: away from the reset pose they are not zero.
                    away = np.linalg.norm(np.asarray(target["position"]) - _RESET[index]) > 0.001
                    self.joints[index] = _MOVED_JOINTS if away else np.zeros(6)
                home = np.array([-0.30, -0.35] if index == 0 else [0.30, -0.35])
                offset = np.asarray(target["position"][:2]) - home
                if np.linalg.norm(offset) > self.reach:  # An arm cannot leave its workspace.
                    offset *= self.reach / np.linalg.norm(offset)
                    target["position"] = [*(home + offset), target["position"][2]]
                limited[name] = target
                closed = target["gripper_closed"]
                if closed and self.opening[index] == 1.0:
                    tip = _pad_centre(target)
                    near = [
                        i
                        for i, item in enumerate(self.objects)
                        if np.linalg.norm(tip - item) < 0.03
                    ]
                    self.held[index] = near[0] if near else None
                    self.opening[index] = 0.4 if near else 0.0
                    self.closed_at = self.tick + 10  # the hold stage reads the stalled jaws
                elif not closed:
                    if self.held[index] is not None:
                        self.objects[self.held[index]] = _pad_centre(target).tolist()
                    self.held[index], self.opening[index] = None, 1.0
            kwargs = {**kwargs, "targets": limited}
        if op == "chunk_step" and self.pending is None:  # a joint_position action
            values = np.asarray(kwargs["actions"][0], dtype=float)
            before = self.joints.copy()
            self.joints = np.stack([values[0:6], values[7:13]])
            for index in range(2):
                if np.max(np.abs(before[index])) > 0.02 >= np.max(np.abs(self.joints[index])):
                    self.positions[index] = list(_RESET[index])
                    self.quaternions[index] = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
        reply = super().request(op, **kwargs)
        if op == "chunk_step" and self.slip_after_close:
            self.opening = [
                0.1 if value == 0.4 and self.tick > self.closed_at else value
                for value in self.opening
            ]
        if op == "teacher_observation":
            states = np.zeros(14)
            states[0:6], states[7:13] = self.joints
            states[6], states[13] = self.opening
            reply["states"] = states
            if self.measured_fingers:
                # Each finger travels up to 25 mm; a held object stops them part way.
                reply["finger_joint_positions_m"] = [[0.025 * v, 0.025 * v] for v in self.opening]
                # Measured pad gaps are published with calibrated depth only.
                reply.setdefault("metric_depth_cameras", ["fixed_camera"])
                reply.setdefault("camera_calibration", {"fixed_camera": {}})
            else:
                # Older workers report only the policy vector (normalized fallback).
                reply.pop("finger_joint_positions_m", None)
        return reply


@pytest.fixture
def robot(tmp_path, request):
    rpc = GraspRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    tools = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode,
            tool_ids=("pick_place", *getattr(request, "param", ())),
        ),
        enforce_action_capabilities=True,
    )
    yield rpc, episode, tools
    tools.close()
    episode.close()


def invoke(tools, **arguments):
    response = tools.execute(
        ToolRequest(call_id="test", tool_id="pick_place", arguments=arguments),
        ExecutionContext(session_id="test"),
    )
    return response, json.loads(response.stdout)


def point(x, y, z):
    return {"x": x, "y": y, "z": z}


def test_pick_and_place_moves_the_object_and_accounts_every_step(robot):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    response, result = invoke(
        tools,
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.02,
        place=point(-0.10, -0.10, 0.77),
        release_height_m=0.02,
    )

    assert response.exit_code == 0 and result["outcome"] == "placed" and result["arm"] == "left"
    assert [stage["stage"] for stage in result["stages"]] == [
        "approach",
        "descend",
        "close",
        "lift",
        "carry",
        "lower",
        "release",
        "retreat",
    ]
    assert result["gripper_opening"]["after_lift"] == 0.4
    assert sum(stage["steps"] for stage in result["stages"]) == result["simulator_steps_executed"]
    assert result["simulator_steps_executed"] == episode.status().episode_steps_used
    # The place is beyond the vertical wrist's reach, so the tilted wrist releases short
    # along its fingers (+Y here) to offset the measured forward landing.
    lead = result["gripper_opening"]["release_shifted_m"]
    assert lead > 0
    assert np.allclose(rpc.objects[0], [-0.10, -0.10 - lead, 0.79], atol=0.01)
    assert rpc.positions[1] == [0.3005, -0.3523, 0.9215]  # the other arm held its pose


@pytest.mark.parametrize(("height", "lead"), [(0.02, 0.014), (0.05, 0.025)])
def test_a_flat_object_is_released_less_short(robot, height, lead):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        place=point(-0.10, -0.10, 0.77),
        object_height_m=height,
    )

    assert result["outcome"] == "placed"
    assert result["gripper_opening"]["release_shifted_m"] == lead


def test_empty_grasp_skips_the_place_and_reopens(robot):
    rpc, _, tools = robot

    _, result = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(0.25, 0.05, 0.84))

    assert result["outcome"] == "empty_grasp" and result["arm"] == "right"
    assert result["gripper_opening"]["after_lift"] == 0.0
    assert [stage["stage"] for stage in result["stages"]][-1] == "open"
    assert rpc.opening[1] == 1.0


def test_pick_only_then_place_only_supports_a_relay(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])

    _, held = invoke(tools, pick=point(0.20, -0.15, 0.785))
    assert held["outcome"] == "holding" and rpc.held[1] == 0

    missing_arm, _ = invoke(tools, place=point(0.0, -0.28, 0.765))
    assert missing_arm.exit_code != 0

    _, placed = invoke(tools, arm="right", place=point(0.0, -0.28, 0.765))
    assert placed["outcome"] == "placed"
    assert np.allclose(rpc.objects[0][:2], [0.0, -0.28], atol=0.01)


def test_route_check_refuses_an_unreachable_place_before_moving(robot):
    rpc, episode, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    rpc.reach = 0.35

    _, result = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(0.0, 0.05, 0.84))

    assert result["outcome"] == "place_unreachable" and result["stages"] == []
    assert result["simulator_steps_executed"] == 0 == episode.status().episode_steps_used
    assert {entry["blocked_at"] for entry in result["reach_check"]} <= {
        "place_above",
        "place_release",
    }
    assert result["other_arm"] == "left" and rpc.held == [None, None]


def test_route_check_tries_the_next_wrist_yaw_before_refusing(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    rpc.ik_blocked_calls = 1

    _, result = invoke(
        tools,
        pick=point(-0.20, -0.15, 0.785),
        long_axis_yaw_deg=60,
        object_length_m=0.03,
        place=point(-0.25, -0.20, 0.77),
    )

    assert result["outcome"] == "placed"
    first, second = result["reach_check"]
    assert first == {"wrist_yaw_deg": -30, "blocked_at": "pick_grasp", "short_by_m": 0.05}
    # A short object is taken across its width first, then along it, still fully aligned.
    assert second == {"wrist_yaw_deg": 60, "blocked_at": None}


def test_unreachable_place_keeps_the_object_held(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    rpc.reach = 0.35
    rpc.ik_available = False  # without a prediction the carry finds the limit by stalling

    _, result = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(0.0, 0.05, 0.84))

    assert result["outcome"] == "place_unreachable"
    assert result["stages"][-1] == {
        "stage": "carry",
        "steps": result["stages"][-1]["steps"],
        "stop_reason": "stalled",
        "error_m": result["stages"][-1]["error_m"],
    }
    assert rpc.held[1] == 0 and rpc.opening[1] == 0.4


def test_known_reach_limits_are_refused_before_any_motion(robot):
    rpc, episode, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])

    _, far_pick = invoke(tools, arm="left", pick=point(0.30, -0.10, 0.785))

    assert far_pick["outcome"] == "pick_unreachable" and far_pick["stages"] == []
    assert far_pick["other_arm"] == "right" and len(far_pick["handover_point_xy"]) == 2
    assert episode.status().episode_steps_used == 0 and rpc.held == [None, None]


def test_a_move_the_named_arm_cannot_reach_is_made_by_the_other_arm(robot):
    rpc, episode, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])

    _, result = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(-0.30, 0.05, 0.84))

    assert result["outcome"] == "placed" and result["arm"] == "left"
    assert result["arm_switch"] == {
        "requested_arm": "right",
        "requested_outcome": "place_unreachable",
    }
    assert result["simulator_steps_executed"] == episode.status().episode_steps_used


def test_a_move_neither_arm_reaches_alone_is_relayed_through_the_handover_point(robot):
    rpc, episode, tools = robot
    rpc.reach = 0.40  # each arm reaches its own side and the middle, not the far side
    rpc.objects.append([0.30, -0.15, 0.775])

    _, result = invoke(
        tools, arm="right", pick=point(0.30, -0.15, 0.785), place=point(-0.30, -0.05, 0.775)
    )

    assert result["outcome"] == "placed" and result["arm"] == "left"
    relay = result["relay"]
    assert (relay["pick_arm"], relay["place_arm"]) == ("right", "left")
    assert relay["first_leg"]["outcome"] == "placed"
    assert np.allclose(rpc.objects[0][:2], [-0.30, -0.05], atol=0.02)
    assert result["simulator_steps_executed"] == episode.status().episode_steps_used


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_relay_looks_again_for_an_object_its_first_arm_hid(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.reach = 0.40
    rpc.objects.append([0.30, -0.15, 0.775])
    release = rpc.request

    def rolling(op, **kwargs):
        # A round object rolls 4 cm toward the camera after it is released.
        held = list(rpc.held)
        reply = release(op, **kwargs)
        for index, item in enumerate(held):
            if item is not None and rpc.held[index] is None:
                x, y, z = rpc.objects[item]
                rpc.objects[item] = [x, y - 0.04, z]
        return reply

    def surfaces(self, camera):
        # The right arm hides the table in front of it unless it is home.
        hidden = np.linalg.norm(np.asarray(rpc.positions[1][:2]) - _RESET[1][:2]) > 0.05
        regions = (
            []
            if hidden
            else [
                {
                    "id": index + 1,
                    "centre_xyz": [x, y, z + 0.01],
                    "height_m": 0.02,
                    "length_m": 0.03,
                    "width_m": 0.03,
                    "long_axis_yaw_rad": 0.0,
                    "pixel": [320, 240],
                    "bbox": [300, 220, 340, 260],
                }
                for index, (x, y, z) in enumerate(rpc.objects)
            ]
        )
        step = self.status().episode_steps_used
        return {
            "episode_steps_used": step,
            "support_plane_z_m": 0.765,
            "image_size": [640, 480],
            "regions": regions,
        }

    monkeypatch.setattr(rpc, "request", rolling)
    monkeypatch.setattr(type(episode), "surface_objects", surfaces)

    _, result = invoke(
        tools, arm="right", pick=point(0.30, -0.15, 0.785), place=point(-0.30, -0.05, 0.775)
    )

    assert result["outcome"] == "placed" and "retry" not in result
    assert result["relay"]["looked_again"]["landed"]["seen"] is True
    assert result["simulator_steps_executed"] == episode.status().episode_steps_used


def test_a_relay_is_tried_when_both_arms_refuse_the_place(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.reach = 0.50
    rpc.objects.append([-0.15, -0.25, 0.775])
    plan = rpc.request

    def lift_blocked(op, **kwargs):
        # The right arm reaches down to a pick far on the left, but not the raised lift above it.
        reply = plan(op, **kwargs)
        if (
            op == "ik_plan"
            and kwargs["arm"] == "right"
            and kwargs["waypoints"][0]["position"][0] < -0.1
        ):
            if len(reply["waypoints"]) > 2:
                reply["waypoints"][2].update(reached=False, position_error_m=0.05)
        return reply

    monkeypatch.setattr(rpc, "request", lift_blocked)

    _, result = invoke(
        tools, arm="left", pick=point(-0.15, -0.25, 0.785), place=point(0.30, -0.05, 0.775)
    )

    assert result["outcome"] == "placed" and result["arm"] == "right"
    assert (result["relay"]["pick_arm"], result["relay"]["place_arm"]) == ("left", "right")
    assert result["simulator_steps_executed"] == episode.status().episode_steps_used


def test_no_relay_starts_when_its_second_leg_cannot_finish(robot):
    rpc, episode, tools = robot
    rpc.reach = 0.35
    rpc.objects.append([0.20, -0.15, 0.775])

    # The left arm cannot reach the pick, nor this place from the handover point.
    _, result = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(0.0, 0.05, 0.84))

    assert result["outcome"] == "place_unreachable" and result["relay"]["possible"] is False
    assert episode.status().episode_steps_used == 0 and rpc.held == [None, None]


def test_object_squeezed_out_while_lifting_is_not_reported_as_placed(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    rpc.slip_after_close = True

    _, result = invoke(tools, pick=point(-0.20, -0.15, 0.785), place=point(-0.10, -0.10, 0.77))

    assert result["outcome"] == "grasp_slipped"
    assert result["gripper_opening"] == {"after_close": 0.4, "after_lift": 0.1}
    assert [stage["stage"] for stage in result["stages"]][-1] == "open"


def test_idle_arm_over_the_working_point_is_sent_home_first(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    # A handover: the right arm leaves the object at a shared point and stays above it.
    _, staged = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(0.0, -0.28, 0.765))
    assert staged["outcome"] == "placed" and staged["arm"] == "right"

    _, result = invoke(tools, arm="left", pick=point(*rpc.objects[0][:2], 0.785))

    assert result["outcome"] == "holding" and rpc.held[0] == 0
    assert result["stages"][0]["stage"] == "clear_other_arm"
    assert np.allclose(rpc.positions[1], [0.3005, -0.3523, 0.9215], atol=0.01)
    assert sum(stage["steps"] for stage in result["stages"]) == result["simulator_steps_executed"]


def _fold(rpc, index):
    """Joints measured on T5 after a relay: gripper near home, base and wrist at 1.57 rad."""
    rpc.joints[index] = [1.57, 0.09, 0.28, -1.56, 1.56, 1.38]


def _joint_actions(rpc):
    # The fake's Cartesian path sends all-zero actions; joint actions carry open grips (1.0).
    return [np.asarray(action) for action in rpc.actions if np.any(np.asarray(action))]


def test_a_folded_arm_is_unwound_in_joint_space_and_approaches_again(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    _fold(rpc, 1)

    _, result = invoke(tools, arm="right", pick=point(0.20, -0.15, 0.785))

    names = [stage["stage"] for stage in result["stages"]]
    assert names[:3] == ["approach", "unwind", "approach"]
    assert result["stages"][0]["stop_reason"] == "stalled"
    assert result["stages"][1]["stop_reason"] == "target_reached"
    assert result["outcome"] == "holding" and rpc.held[1] == 0
    moves = _joint_actions(rpc)
    assert len(moves) == result["stages"][1]["steps"]
    # The IK's own joint bound per step; the left arm and both open grippers are held.
    trajectory = np.stack([[1.57, 0.09, 0.28, -1.56, 1.56, 1.38]] + [move[7:13] for move in moves])
    assert np.max(np.abs(np.diff(trajectory, axis=0))) <= 0.10 + 1e-9
    assert all(np.allclose(move[0:6], 0.0) and move[6] == 1.0 and move[13] == 1.0 for move in moves)
    assert sum(stage["steps"] for stage in result["stages"]) == result["simulator_steps_executed"]


def test_a_folded_idle_arm_is_sent_home_in_joint_space(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    # A relay leaves the right arm over the shared point, folded (seen from the next step).
    _, staged = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(0.0, -0.28, 0.765))
    assert staged["outcome"] == "placed" and staged["arm"] == "right"
    _fold(rpc, 1)

    _, result = invoke(tools, arm="left", pick=point(*rpc.objects[0][:2], 0.785))

    names = [stage["stage"] for stage in result["stages"]]
    # No Cartesian servo that would stall first: the joints go straight back to zero.
    assert names[0] == "clear_other_arm" and "unwind" not in names
    assert result["stages"][0]["stop_reason"] == "target_reached"
    assert np.allclose(rpc.positions[1], [0.3005, -0.3523, 0.9215], atol=0.01)
    assert result["outcome"] == "holding" and rpc.held[0] == 0


def test_a_park_returns_in_joint_space_with_every_joint_arriving_together(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    # A handover leaves the right arm raised over the shared point. On T1 a Cartesian
    # park from there ran into a joint limit (54 steps); a joint-space line took 17.
    _, staged = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(0.0, -0.28, 0.765))
    assert staged["outcome"] == "placed" and staged["arm"] == "right"
    start = rpc.joints[1].copy()
    before = len(_joint_actions(rpc))

    _, result = invoke(tools, arm="right", park=True)

    assert result["outcome"] == "parked"
    assert [stage["stage"] for stage in result["stages"]] == ["park"]
    moves = _joint_actions(rpc)[before:]
    assert len(moves) == result["simulator_steps_executed"] == 3
    # A straight line in joint space (a per-joint clip lowered the pad toward the table
    # first): each command is the start scaled down, at most 0.10 rad per joint per step.
    trajectory = np.stack([start] + [move[7:13] for move in moves])
    assert np.max(np.abs(np.diff(trajectory, axis=0))) <= 0.10 + 1e-9
    for row in trajectory[1:]:
        assert np.allclose(row, start * (row[1] / start[1]), atol=1e-9)
    assert np.allclose(rpc.positions[1], [0.3005, -0.3523, 0.9215], atol=0.01)


def test_an_approach_that_moved_most_of_the_way_is_not_unwound(robot):
    rpc, _, tools = robot
    rpc.reach = 0.25  # the arm stops at the edge of its workspace, 8 cm short
    rpc.ik_available = False  # no advisory route check: the servo itself finds the limit
    rpc.objects.append([0.14, -0.05, 0.775])

    _, result = invoke(tools, arm="right", pick=point(0.14, -0.05, 0.785))

    names = [stage["stage"] for stage in result["stages"]]
    assert names[0] == "approach" and result["stages"][0]["stop_reason"] == "stalled"
    assert "unwind" not in names
    assert result["outcome"] == "pick_unreachable" and not _joint_actions(rpc)


def test_a_long_approach_is_progress_not_a_stall(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.02, -0.06, 0.775])
    # A short lead makes the approach outlast the stall window in this fake.
    monkeypatch.setattr("alphaapollo.domains.robotics.tools.primitives._SERVO_LEAD_M", 0.03)
    monkeypatch.setattr("alphaapollo.domains.robotics.tools.primitives._SERVO_LEAD_RAD", 0.125)

    _, result = invoke(tools, arm="left", pick=point(-0.02, -0.06, 0.785))

    approach = result["stages"][0]
    assert approach["stage"] == "approach" and approach["stop_reason"] == "target_reached"
    assert approach["steps"] > 12  # longer than the stall window
    assert result["outcome"] == "holding"


def test_measured_pad_gap_decides_whether_anything_is_held(robot):
    rpc, episode, tools = robot
    rpc.measured_fingers = True
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, held = invoke(tools, arm="left", pick=point(-0.20, -0.15, 0.785))
    rpc.objects.clear()
    _, missed = invoke(tools, arm="right", pick=point(0.20, -0.15, 0.785))

    assert held["outcome"] == "holding" and held["gripper_opening"]["unit"] == "pad_gap_mm"
    assert held["gripper_opening"]["after_lift"] > 3.0
    assert missed["outcome"] == "empty_grasp"
    assert missed["gripper_opening"]["after_lift"] <= 3.0


def test_turn_rotates_the_held_object_with_the_wrist(robot):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        place=point(-0.15, -0.20, 0.77),
        turn_deg=90,
    )

    assert result["outcome"] == "placed"
    assert result["gripper_opening"]["object_turned_deg"] == 90


@pytest.mark.parametrize(
    ("axis", "turn", "turned", "limited"),
    [
        # Grasped along its axis (65 deg) the tilted place wrist (|yaw| <= 40) would
        # turn it -25; grasped across (-25) it keeps its orientation.
        (65, 0, 0, False),
        # A quarter turn fits when grasped across the width.
        (0, 90, 90, False),
        # A half turn cannot fit either way and is reported.
        (0, 180, 130, True),
    ],
)
def test_far_place_picks_the_grasp_that_lets_the_turn_fit(robot, axis, turn, turned, limited):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        place=point(0.0, -0.10, 0.77),
        long_axis_yaw_deg=axis,
        object_length_m=0.045,
        turn_deg=turn,
    )

    assert result["gripper_opening"]["object_turned_deg"] == turned
    assert ("turn_limited" in result) is limited


def test_without_a_requested_turn_a_far_place_keeps_the_across_width_grasp(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        place=point(0.0, -0.10, 0.77),
        long_axis_yaw_deg=0,
        object_length_m=0.045,
    )

    # Along the axis (0 deg) would keep the orientation, as turn_deg=0 asks; unasked,
    # the across-width grasp (90 deg) is kept and the tilted place wrist turns it.
    assert abs(result["reach_check"][0]["wrist_yaw_deg"]) == 90
    assert result["outcome"] == "placed" and "turn_limited" not in result


def test_a_centimetre_stall_tries_the_next_wrist_yaw_before_closing(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    top_down = rotate_quaternion(_X5_FORWARD_QUATERNION, [-np.pi / 2, 0.0, 0.0])
    rpc.miss_at_wrist = rotate_quaternion(top_down, [0.0, 0.0, np.radians(-45)])  # across

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        long_axis_yaw_deg=45,
        object_length_m=0.045,
    )

    approaches = [stage for stage in result["stages"] if stage["stage"] == "approach"]
    assert approaches[0]["stop_reason"] == "stalled" and approaches[0]["error_m"] > 0.01
    assert len(approaches) == 2 and approaches[1]["stop_reason"] == "target_reached"
    assert result["outcome"] == "holding"


def test_the_other_arm_takes_a_pick_the_requested_arm_reaches_only_off_axis(robot, monkeypatch):
    rpc, _, tools = robot
    rpc.objects.append([0.0, -0.15, 0.775])
    plan = rpc.request
    first_wrist = []

    def left_reaches_only_unturned(op, **kwargs):
        # The left arm reaches the pick only with the wrist unturned (yaw 0), 45 deg off
        # the across-width grasp tried first (v30a T5 l0: the car pinched off-axis dropped).
        reply = plan(op, **kwargs)
        if op == "ik_plan" and kwargs["arm"] == "left":
            for leg, waypoint in enumerate(kwargs["waypoints"][:2]):
                w, x, y, z = waypoint["quaternion_wxyz"]
                if not first_wrist:
                    first_wrist.append([x, y, z, w])  # the across-width yaw, -45 deg
                unturned = rotate_quaternion(first_wrist[0], [0.0, 0.0, np.radians(45)])
                if abs(float(np.dot([x, y, z, w], unturned))) < 0.999:
                    reply["waypoints"][leg].update(reached=False, position_error_m=0.05)
        return reply

    monkeypatch.setattr(rpc, "request", left_reaches_only_unturned)

    _, result = invoke(
        tools,
        arm="left",
        pick=point(0.0, -0.15, 0.785),
        long_axis_yaw_deg=45,
        object_length_m=0.07,
        place=point(0.0, -0.05, 0.77),
    )

    assert result["outcome"] == "placed" and result["arm"] == "right"
    assert (
        result["arm_switch"]["reason"] == "aligned_grasp"
        and result["arm_switch"]["requested_arm"] == "left"
    )


def test_the_only_arm_that_reaches_a_pick_off_axis_still_takes_it(robot, monkeypatch):
    # v31a/v32a T1 l1: the requested arm could not reach the car, the other only off
    # axis, and the internal off_axis_grasp outcome reached the planner at 0 steps.
    rpc, _, tools = robot
    rpc.reach = 0.40
    rpc.objects.append([0.25, -0.15, 0.775])
    plan = rpc.request
    first_wrist = []

    def right_reaches_only_unturned(op, **kwargs):
        reply = plan(op, **kwargs)
        if op == "ik_plan" and kwargs["arm"] == "right":
            for leg, waypoint in enumerate(kwargs["waypoints"][:2]):
                w, x, y, z = waypoint["quaternion_wxyz"]
                if not first_wrist:
                    first_wrist.append([x, y, z, w])
                unturned = rotate_quaternion(first_wrist[0], [0.0, 0.0, np.radians(45)])
                if abs(float(np.dot([x, y, z, w], unturned))) < 0.999:
                    reply["waypoints"][leg].update(reached=False, position_error_m=0.05)
        return reply

    monkeypatch.setattr(rpc, "request", right_reaches_only_unturned)

    _, result = invoke(
        tools,
        arm="left",
        pick=point(0.25, -0.15, 0.785),
        long_axis_yaw_deg=45,
        object_length_m=0.07,
        place=point(0.20, -0.05, 0.77),
    )

    assert result["outcome"] == "placed" and result["arm"] == "right"


def test_park_returns_the_arm_to_its_reset_pose(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    invoke(tools, pick=point(-0.20, -0.15, 0.785), place=point(-0.10, -0.10, 0.77))

    _, result = invoke(tools, arm="left", park=True)

    assert result["outcome"] == "parked"
    assert np.allclose(rpc.positions[0], [-0.30, -0.35, 0.92], atol=0.01)


def test_a_held_object_is_moved_at_the_slower_lead(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    sent = []
    original = rpc.request

    def record(op, **kwargs):
        if op == "eef_joint_target":
            sent.append({name: dict(target) for name, target in kwargs["targets"].items()})
        return original(op, **kwargs)

    rpc.request = record
    _, result = invoke(
        tools, arm="left", pick=point(-0.20, -0.15, 0.785), place=point(-0.10, 0.05, 0.77)
    )

    assert result["outcome"] == "placed"
    steps = [
        np.linalg.norm(np.subtract(b["left"]["position"], a["left"]["position"]))
        for a, b in zip(sent, sent[1:], strict=False)
    ]
    held = [d for a, d in zip(sent, steps, strict=False) if a["left"]["gripper_closed"]]
    free = [d for a, d in zip(sent, steps, strict=False) if not a["left"]["gripper_closed"]]
    assert max(held) <= 0.02 + 1e-6 < max(free)


def test_step_budget_bounds_the_whole_skill(robot):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, result = invoke(
        tools,
        pick=point(-0.20, -0.15, 0.785),
        place=point(-0.10, -0.10, 0.77),
        max_steps=20,
    )

    assert result["outcome"] == "interrupted"
    assert result["simulator_steps_executed"] <= 20
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


def _surfaces(step):
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 3,
                "centre_xyz": [-0.20, -0.15, 0.785],
                "height_m": 0.02,
                "length_m": 0.09,
                "width_m": 0.03,
                "long_axis_yaw_rad": 0.5,
            },
            {
                "id": 5,
                "centre_xyz": [-0.25, -0.20, 0.770],
                "height_m": 0.005,
                "length_m": 0.1,
                "width_m": 0.1,
                "long_axis_yaw_rad": 0.0,
            },
        ],
    }


def test_region_references_take_height_and_axis_from_measurement(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _surfaces(0))

    _, result = invoke(
        tools,
        pick_region={"id": 3, "episode_steps_used": 0},
        place_region={"id": 5, "episode_steps_used": 0},
    )

    assert result["outcome"] == "placed"
    assert result["measured_targets"]["pick"] == {
        "region": 3,
        "top_xyz": [-0.2, -0.15, 0.785],
        "size_m": [0.09, 0.03, 0.02],
        "long_axis_yaw_deg": 29,
    }
    assert result["measured_targets"]["place"] == {"region": 5, "top_xyz": [-0.25, -0.2, 0.77]}


def test_stale_region_reference_costs_no_steps(robot, monkeypatch):
    _, episode, tools = robot
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _surfaces(0))

    _, stale = invoke(tools, pick_region={"id": 3, "episode_steps_used": 7})
    _, missing = invoke(tools, pick_region={"id": 9, "episode_steps_used": 0})

    for result in (stale, missing):
        assert result["outcome"] == "stale_region_ref" and result["simulator_steps_executed"] == 0
    assert episode.status().episode_steps_used == 0


def test_repeated_failures_at_one_spot_are_reported(robot):
    _, _, tools = robot

    _, first = invoke(tools, pick=point(0.20, -0.15, 0.785))
    _, second = invoke(tools, pick=point(0.205, -0.15, 0.785))
    _, elsewhere = invoke(tools, pick=point(0.10, -0.20, 0.785))

    assert first["outcome"] == second["outcome"] == "empty_grasp"
    assert "repeated_failure" not in first and "repeated_failure" not in elsewhere
    assert second["repeated_failure"]["earlier_failures_within_2cm"] == 1
    assert second["repeated_failure"]["earlier_outcomes"] == ["empty_grasp"]


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_copied_pick_point_snaps_to_the_fresh_measurement(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _surfaces(0))

    _, result = invoke(
        tools, pick=point(-0.21, -0.16, 0.80), object_height_m=0.05, place=point(-0.25, -0.20, 0.77)
    )

    assert result["outcome"] == "placed"
    snapped = result["measured_targets"]["pick"]
    assert snapped["snapped_from_m"] == 0.014 and snapped["size_m"] == [0.09, 0.03, 0.02]
    assert snapped["top_xyz"] == [-0.2, -0.15, 0.785]


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_pick_point_far_from_any_measured_top_is_used_as_given(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _surfaces(0))

    _, result = invoke(tools, pick=point(0.20, -0.15, 0.785))

    assert result["outcome"] == "holding" and "measured_targets" not in result


def test_a_thin_object_is_flagged_and_a_lost_hold_is_a_slip(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.770])
    rpc.slip_after_close = True

    _, result = invoke(tools, pick=point(0.20, -0.15, 0.775), object_height_m=0.01)

    assert "thin_object" in result
    assert result["outcome"] in {"grasp_slipped", "holding"}


@pytest.mark.parametrize(("height", "release"), [(0.015, 0.012), (0.06, 0.032)])
def test_default_release_lets_the_object_down_just_above_the_place_point(robot, height, release):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.765 + height - 0.005])

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.765 + height),
        object_height_m=height,
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["outcome"] == "placed"
    # The fake releases the object at the pad centre.
    assert rpc.objects[0][2] == pytest.approx(0.77 + release, abs=0.003)


def _landing_surfaces(step):
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            # The empty target pad is not taken for the object.
            {
                "id": 1,
                "centre_xyz": [-0.10, -0.10, 0.770],
                "height_m": 0.005,
                "length_m": 0.07,
                "width_m": 0.07,
                "long_axis_yaw_rad": 0.0,
                "pixel": [300, 260],
                "bbox": [280, 240, 320, 280],
            },
            {
                "id": 2,
                "centre_xyz": [-0.10, -0.04, 0.785],
                "height_m": 0.02,
                "length_m": 0.05,
                "width_m": 0.03,
                "long_axis_yaw_rad": 0.0,
                "pixel": [300, 220],
                "bbox": [290, 210, 310, 230],
            },
        ],
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_place_reports_where_the_object_was_measured_afterwards(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _landing_surfaces(0))

    _, result = invoke(
        tools,
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.02,
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["outcome"] == "placed"
    steps = episode.status().episode_steps_used
    assert result["landed"] == {
        "seen": True,
        "top_xyz": [-0.1, -0.04, 0.785],
        "offset_from_place_m": 0.06,
        "off_target": True,
        "region_ref": {"id": 2, "episode_steps_used": steps, "camera": "fixed_camera"},
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_place_with_nothing_raised_nearby_says_so(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    empty = {**_landing_surfaces(0), "regions": _landing_surfaces(0)["regions"][:1]}
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: empty)

    _, result = invoke(
        tools,
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.02,
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["landed"]["seen"] is False


def test_no_landing_report_without_measurement(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, result = invoke(tools, pick=point(-0.20, -0.15, 0.785), place=point(-0.10, -0.10, 0.77))

    assert result["outcome"] == "placed" and "landed" not in result


def _shown(step):
    surfaces = _surfaces(step)
    for region in surfaces["regions"]:
        region.update(pixel=[320, 240], bbox=[300, 220, 340, 260])
    return surfaces


def locate(tools):
    response = tools.execute(
        ToolRequest(call_id="locate", tool_id="locate_objects", arguments={}),
        ExecutionContext(session_id="test"),
    )
    return json.loads(response.stdout)


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_region_ids_count_only_from_a_map_the_planner_was_shown(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(
        type(episode),
        "surface_objects",
        lambda self, camera: _shown(self.status().episode_steps_used),
    )

    _, unseen = invoke(tools, pick_region={"id": 3, "episode_steps_used": 0})
    assert unseen["outcome"] == "stale_region_ref" and unseen["simulator_steps_executed"] == 0
    assert "no fixed_camera surface map has been shown" in unseen["note"]

    locate(tools)
    _, placed = invoke(
        tools, pick_region={"id": 3, "episode_steps_used": 0}, place=point(-0.10, -0.10, 0.77)
    )
    assert placed["outcome"] == "placed"

    # The move returned the map measured after it; an id from the step-0 map is stale.
    steps = episode.status().episode_steps_used
    assert placed["landed"]["region_ref"] == {
        "id": 3,
        "episode_steps_used": steps,
        "camera": "fixed_camera",
    }
    _, old = invoke(tools, pick_region={"id": 5, "episode_steps_used": 0})
    assert old["outcome"] == "stale_region_ref"
    assert f"latest fixed_camera surface map shown is from step {steps}" in old["note"]
    assert episode.status().episode_steps_used == steps


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_landed_region_ref_can_be_picked_again(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(
        type(episode),
        "surface_objects",
        lambda self, camera: _landing_surfaces(self.status().episode_steps_used),
    )

    _, first = invoke(
        tools,
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.02,
        place=point(-0.10, -0.10, 0.77),
    )
    _, again = invoke(
        tools, pick_region=first["landed"]["region_ref"], place=point(-0.10, -0.10, 0.77)
    )

    assert again["outcome"] != "stale_region_ref"
    assert again["measured_targets"]["pick"]["region"] == first["landed"]["region_ref"]["id"]


def test_a_descent_stopped_far_above_the_grasp_is_reported_without_another_yaw(robot):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    rpc.floor_z = 0.85  # below the hover, 8 cm above the grasp

    _, result = invoke(
        tools, arm="left", pick=point(-0.20, -0.15, 0.785), place=point(-0.10, -0.10, 0.77)
    )

    assert result["outcome"] == "pick_blocked"
    names = [stage["stage"] for stage in result["stages"]]
    assert names == ["approach", "descend", "lift"]
    assert result["stages"][1]["stop_reason"] == "stalled" and result["stages"][1]["error_m"] > 0.05
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


def test_a_stall_that_repeats_at_another_yaw_ends_the_yaw_retries(robot):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    # Something 2 cm above the grasp stops the pads whatever the wrist yaw (v36c T5 l0:
    # four descents stalled 1.1-1.9 cm short, 130 steps, before the last one closed).
    rpc.floor_z = 0.79

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        place=point(-0.10, -0.10, 0.77),
        long_axis_yaw_deg=30,
        object_length_m=0.05,
    )

    descents = [stage for stage in result["stages"] if stage["stage"] == "descend"]
    assert len(descents) == 2
    assert all(stage["stop_reason"] == "stalled" for stage in descents)
    # The second stall matches the first, so the yaw was not the cause: close there.
    assert "close" in [stage["stage"] for stage in result["stages"]]
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


def test_the_planner_sees_the_landed_report_and_stale_reference_note():
    from alphaapollo.domains.robotics.environment.projection import _project_tool_result

    landed = {
        "seen": True,
        "top_xyz": [-0.1, -0.04, 0.785],
        "offset_from_place_m": 0.06,
        "off_target": True,
        "region_ref": {"id": 2, "episode_steps_used": 40, "camera": "fixed_camera"},
    }
    shown = _project_tool_result(
        "pick_place", {"outcome": "placed", "landed": landed, "note": "n", "internal": 1}
    )

    assert shown == {"outcome": "placed", "landed": landed, "note": "n"}


def test_the_planner_sees_an_arm_switch_and_a_relay():
    from alphaapollo.domains.robotics.environment.projection import _project_tool_result

    switch = {"requested_arm": "right", "requested_outcome": "place_unreachable"}
    relay = {
        "pick_arm": "right",
        "place_arm": "left",
        "handover_xyz": [0.0, -0.28, 0.765],
        "first_leg": {"outcome": "placed", "simulator_steps_executed": 120},
    }
    shown = _project_tool_result(
        "pick_place", {"outcome": "placed", "arm_switch": switch, "relay": relay, "internal": 1}
    )

    assert shown == {"outcome": "placed", "arm_switch": switch, "relay": relay}


def _two_objects(step):
    region = dict(
        pixel=[320, 240],
        bbox=[300, 220, 340, 260],
        height_m=0.02,
        length_m=0.03,
        width_m=0.03,
        long_axis_yaw_rad=0.0,
    )
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {**region, "id": 3, "centre_xyz": [-0.20, -0.15, 0.785]},
            {**region, "id": 4, "centre_xyz": [-0.10, -0.20, 0.785]},
            {
                **region,
                "id": 5,
                "centre_xyz": [-0.25, -0.05, 0.770],
                "height_m": 0.005,
                "length_m": 0.1,
                "width_m": 0.1,
            },
        ],
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_further_moves_run_in_one_call_from_one_shown_map(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.extend([[-0.20, -0.15, 0.775], [-0.10, -0.20, 0.775]])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _two_objects(0))
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place_region={"id": 5, "episode_steps_used": 0},
        then=[
            {
                "arm": "left",
                "pick_region": {"id": 4, "episode_steps_used": 0},
                "place_region": {"id": 5, "episode_steps_used": 0},
            }
        ],
    )

    assert [move["outcome"] for move in result["moves"]] == ["placed", "placed"]
    assert result["simulator_steps_executed"] == sum(
        m["simulator_steps_executed"] for m in result["moves"]
    )
    # Each move reports how far the held object turned.
    assert all("object_turned_deg" in move for move in result["moves"])
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]
    assert "not_attempted" not in result
    assert np.allclose(rpc.objects[1][:2], [-0.25, -0.05], atol=0.02)


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_sequence_stops_at_the_first_move_that_is_not_placed(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])  # nothing at the second pick point
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _two_objects(0))
    locate(tools)
    place = {"x": -0.25, "y": -0.05, "z": 0.77}

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place=place,
        then=[
            {"arm": "left", "pick_region": {"id": 4, "episode_steps_used": 0}, "place": place},
            {"arm": "left", "pick_region": {"id": 3, "episode_steps_used": 0}, "place": place},
        ],
    )

    assert [move["outcome"] for move in result["moves"]] == ["placed", "empty_grasp"]
    assert result["outcome"] == "empty_grasp" and result["not_attempted"] == [2]
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_later_move_whose_object_left_with_an_earlier_one_is_skipped(robot, monkeypatch):
    rpc, episode, tools = robot
    # A watch measured as two regions (f909m/v30a T1 l0): taking the first takes both.
    rpc.objects.extend([[-0.20, -0.15, 0.775], [-0.18, -0.15, 0.775], [-0.10, -0.20, 0.775]])
    move = rpc.request

    def carried_along(op, **kwargs):
        reply = move(op, **kwargs)
        rpc.objects[1] = list(rpc.objects[0])
        return reply

    def surfaces(self, camera):
        regions = [
            {
                "id": index + 1,
                "centre_xyz": [x, y, z + 0.01],
                "height_m": 0.02,
                "length_m": 0.03,
                "width_m": 0.03,
                "long_axis_yaw_rad": 0.0,
                "pixel": [320, 240],
                "bbox": [300, 220, 340, 260],
            }
            for index, (x, y, z) in enumerate(rpc.objects)
        ]
        return {
            "episode_steps_used": self.status().episode_steps_used,
            "support_plane_z_m": 0.765,
            "image_size": [640, 480],
            "regions": regions,
        }

    monkeypatch.setattr(rpc, "request", carried_along)
    monkeypatch.setattr(type(episode), "surface_objects", surfaces)
    place = point(-0.30, -0.05, 0.775)

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        place=place,
        then=[
            {"arm": "left", "pick": point(-0.18, -0.15, 0.785), "place": place},
            {"arm": "left", "pick": point(-0.10, -0.20, 0.785), "place": place},
        ],
    )

    assert [m["outcome"] for m in result["moves"]] == ["placed", "pick_gone", "placed"]
    assert result["moves"][1]["simulator_steps_executed"] == 0
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_hidden_later_pick_beside_an_object_already_taken_is_skipped(robot, monkeypatch):
    rpc, episode, tools = robot
    # v36a T1 l0: a pepper split into two regions by the parked right arm's finger;
    # the chain took the larger part, then closed on the empty point (57 steps).
    rpc.objects.append([0.32, -0.16, 0.775])

    def surfaces(self, camera):
        regions = [
            {
                "id": index + 1,
                "centre_xyz": [x, y, z + 0.01],
                "height_m": 0.02,
                "length_m": 0.04,
                "width_m": 0.03,
                "long_axis_yaw_rad": 0.0,
                "pixel": [320, 240],
                "bbox": [300, 220, 340, 260],
            }
            for index, (x, y, z) in enumerate(rpc.objects)
        ]
        return {
            "episode_steps_used": self.status().episode_steps_used,
            "support_plane_z_m": 0.765,
            "image_size": [640, 480],
            "regions": regions,
        }

    monkeypatch.setattr(type(episode), "surface_objects", surfaces)

    _, result = invoke(
        tools,
        arm="right",
        pick=point(0.32, -0.16, 0.785),
        object_length_m=0.04,
        place=point(0.10, -0.05, 0.775),
        park=True,
        then=[
            {
                "arm": "right",
                "pick": point(0.29, -0.16, 0.785),
                "object_length_m": 0.02,
                "place": point(0.10, -0.05, 0.775),
            }
        ],
    )

    # The parked hand hides the second point, so the map cannot confirm it is empty;
    # the object right beside it has just been carried away.
    assert [m["outcome"] for m in result["moves"]] == ["placed", "pick_gone"]
    assert "earlier move" in result["moves"][1]["note"]
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_stale_reference_anywhere_in_a_sequence_refuses_the_call(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _two_objects(0))
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place={"x": -0.25, "y": -0.05, "z": 0.77},
        then=[
            {
                "arm": "left",
                "pick_region": {"id": 9, "episode_steps_used": 0},
                "place": {"x": -0.25, "y": -0.05, "z": 0.77},
            }
        ],
    )

    assert result["outcome"] == "stale_region_ref" and result["simulator_steps_executed"] == 0
    assert episode.status().episode_steps_used == 0


def _basket_surfaces(step, size):
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 7,
                "centre_xyz": [0.13, -0.35, 0.80],
                "height_m": 0.035,
                "length_m": size,
                "width_m": size,
                "long_axis_yaw_rad": 0.0,
            },
        ],
    }


def test_an_out_of_reach_basket_centre_is_entered_toward_the_arm(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.reach = 0.40  # the left arm's base is at x -0.30: the basket centre is 3 cm too far
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(
        type(episode), "surface_objects", lambda self, camera: _basket_surfaces(0, 0.20)
    )

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.02,
        object_length_m=0.04,
        place_region={"id": 7, "episode_steps_used": 0},
    )

    assert result["outcome"] == "placed"
    assert result["place_shift"]["shift_m"] in (0.04, 0.06)
    assert result["place_shift"]["place_xyz"][0] < 0.13
    assert result["reach_check"][0]["blocked_at"] == "place_above"


def test_a_small_out_of_reach_region_is_reached_by_a_relay(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.reach = 0.40
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(
        type(episode), "surface_objects", lambda self, camera: _basket_surfaces(0, 0.07)
    )

    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.02,
        object_length_m=0.04,
        place_region={"id": 7, "episode_steps_used": 0},
    )

    # No point inside a basket this small is in the left arm's reach: the right arm places.
    assert result["outcome"] == "placed" and "place_shift" not in result
    assert (result["relay"]["pick_arm"], result["relay"]["place_arm"]) == ("left", "right")
    assert np.allclose(rpc.objects[0][:2], [0.13, -0.35], atol=0.02)


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_move_returns_the_fresh_map_whose_ids_the_next_call_can_use(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(
        type(episode),
        "surface_objects",
        lambda self, camera: _landing_surfaces(self.status().episode_steps_used),
    )

    _, first = invoke(
        tools,
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.02,
        place=point(-0.10, -0.10, 0.77),
    )
    steps = episode.status().episode_steps_used

    assert first["camera"] == "fixed_camera" and first["table_z_m"] == 0.765
    assert [region["id"] for region in first["regions"]] == [1, 2]
    assert first["regions"][1]["centre_xyz"] == [-0.1, -0.04, 0.785]
    # Region 1 was not the landed object, yet its id is valid now without locate_objects.
    _, again = invoke(
        tools,
        pick_region={"id": 2, "episode_steps_used": steps},
        place_region={"id": 1, "episode_steps_used": steps},
    )
    assert again["outcome"] != "stale_region_ref"


def test_no_map_is_attached_without_surface_measurement(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])

    _, result = invoke(tools, pick=point(-0.20, -0.15, 0.785), place=point(-0.10, -0.10, 0.77))

    assert result["outcome"] == "placed" and "regions" not in result


def test_a_further_move_may_carry_a_reason_like_the_first():
    from alphaapollo.domains.robotics.tools.primitives import PICK_PLACE_SPEC

    move = PICK_PLACE_SPEC.parameters["properties"]["then"]["items"]
    assert "reason" in move["properties"] and move.get("additionalProperties") is False


def _offset_then_true(step):
    # At step 0 the region centre is measured 4 cm beside the object; afterwards, on it.
    x = -0.16 if step == 0 else -0.20
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 3,
                "centre_xyz": [x, -0.15, 0.785],
                "height_m": 0.02,
                "length_m": 0.03,
                "width_m": 0.03,
                "long_axis_yaw_rad": 0.0,
                "pixel": [320, 240],
                "bbox": [300, 220, 340, 260],
            },
        ],
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_an_empty_grasp_is_retried_once_on_the_object_measured_again(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(
        type(episode),
        "surface_objects",
        lambda self, camera: _offset_then_true(self.status().episode_steps_used),
    )
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["retry"]["attempted"] and result["retry"]["first_outcome"] == "empty_grasp"
    assert result["outcome"] == "placed"
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_no_retry_without_a_similar_top_nearby(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.30, -0.25, 0.775])  # nothing where the region was measured
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _offset_then_true(0))
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["outcome"] == "empty_grasp"
    assert result["retry"]["attempted"] is False


def _finger_after_motion(step):
    # After the first attempt an open finger hangs 4 cm beside the missed pick point.
    regions = (
        []
        if step == 0
        else [
            {
                "id": 1,
                "centre_xyz": [-0.16, -0.15, 0.885],
                "height_m": 0.12,
                "length_m": 0.013,
                "width_m": 0.0,
                "long_axis_yaw_rad": 1.57,
                "pixel": [330, 240],
                "bbox": [325, 200, 335, 280],
            },
        ]
    )
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": regions,
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_retry_does_not_take_a_finger_for_the_missed_object(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.30, -0.25, 0.775])  # nothing at the pick point
    monkeypatch.setattr(
        type(episode),
        "surface_objects",
        lambda self, camera: _finger_after_motion(self.status().episode_steps_used),
    )

    # The size comes with the move (as when a chained move was resolved from a region),
    # not from a measurement at the pick point.
    _, result = invoke(
        tools,
        arm="left",
        pick=point(-0.20, -0.15, 0.785),
        object_height_m=0.04,
        object_length_m=0.02,
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["outcome"] == "empty_grasp"
    assert result["retry"]["attempted"] is False


def _car_then_tipped(step):
    # A toy car (70 x 39 x 46 mm); after a slip it lies on its nose, now 70 mm tall (v30c T1 l1).
    tall = 0.046 if step == 0 else 0.07
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 3,
                "centre_xyz": [-0.20, -0.15, 0.765 + tall],
                "height_m": tall,
                "length_m": 0.07,
                "width_m": 0.039,
                "long_axis_yaw_rad": 0.0,
                "pixel": [320, 240],
                "bbox": [300, 220, 340, 260],
            },
        ],
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_slipped_object_that_tipped_over_is_still_retried(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    rpc.slip_after_close = True
    monkeypatch.setattr(
        type(episode),
        "surface_objects",
        lambda self, camera: _car_then_tipped(self.status().episode_steps_used),
    )
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place=point(-0.10, -0.10, 0.77),
    )

    assert (
        result["retry"]["attempted"] is True and result["retry"]["first_outcome"] == "grasp_slipped"
    )
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


def _offset_with_pad(step):
    surfaces = _offset_then_true(step)
    surfaces["regions"].append(
        {
            "id": 4,
            "centre_xyz": [-0.10, -0.10, 0.770],
            "height_m": 0.005,
            "length_m": 0.07,
            "width_m": 0.07,
            "long_axis_yaw_rad": 0.0,
            "pixel": [300, 260],
            "bbox": [280, 240, 320, 280],
        }
    )
    return surfaces


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_retry_keeps_the_place_region_resolved_before_the_first_attempt(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(
        type(episode),
        "surface_objects",
        lambda self, camera: _offset_with_pad(self.status().episode_steps_used),
    )
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place_region={"id": 4, "episode_steps_used": 0},
    )

    assert result["retry"]["attempted"] and result["outcome"] == "placed"
    assert result["measured_targets"]["place"]["region"] == 4
    assert episode.status().episode_steps_used == result["simulator_steps_executed"]


def _basket_with_item(step):
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 4,
                "centre_xyz": [-0.29, 0.05, 0.842],
                "height_m": 0.077,
                "length_m": 0.247,
                "width_m": 0.173,
                "long_axis_yaw_rad": 3.0,
                "pixel": [195, 176],
                "bbox": [125, 140, 257, 211],
                "on_top": [
                    {
                        "centre_xyz": [-0.27, 0.06, 0.80],
                        "height_above_support_m": 0.03,
                        "length_m": 0.04,
                        "width_m": 0.03,
                        "long_axis_yaw_rad": 0.0,
                        "offset_xy_m": [0.02, 0.01],
                    }
                ],
            },
        ],
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_container_is_refused_as_a_pick_before_any_motion(robot, monkeypatch):
    rpc, episode, tools = robot
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _basket_with_item(0))
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 4, "episode_steps_used": 0},
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["outcome"] == "not_graspable" and result["simulator_steps_executed"] == 0
    assert "on_top" in result["note"] and episode.status().episode_steps_used == 0


def _scene_with_arm_base(step):
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 1,
                "centre_xyz": [0.272, -0.441, 0.883],
                "height_m": 0.118,
                "length_m": 0.083,
                "width_m": 0.052,
                "long_axis_yaw_rad": 1.4,
                "pixel": [527, 436],
                "bbox": [480, 400, 570, 470],
            },
            {
                "id": 2,
                "centre_xyz": [0.27, -0.30, 0.883],
                "height_m": 0.118,
                "length_m": 0.083,
                "width_m": 0.052,
                "long_axis_yaw_rad": 1.4,
                "pixel": [520, 380],
                "bbox": [480, 360, 560, 400],
            },
        ],
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_the_robot_base_is_refused_as_a_pick(robot, monkeypatch):
    rpc, episode, tools = robot
    monkeypatch.setattr(
        type(episode), "surface_objects", lambda self, camera: _scene_with_arm_base(0)
    )
    locate(tools)

    _, base = invoke(
        tools,
        arm="right",
        pick_region={"id": 1, "episode_steps_used": 0},
        place=point(0.10, -0.10, 0.77),
    )

    assert base["outcome"] == "not_graspable" and "robot" in base["note"]
    assert episode.status().episode_steps_used == 0


def _pad_with_digit(step):
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 4,
                "centre_xyz": [-0.17, -0.12, 0.785],
                "height_m": 0.02,
                "length_m": 0.072,
                "width_m": 0.072,
                "long_axis_yaw_rad": 0.0,
                "pixel": [300, 260],
                "bbox": [280, 240, 320, 280],
                "on_top": [
                    {
                        "centre_xyz": [-0.20, -0.15, 0.786],
                        "height_above_support_m": 0.016,
                        "length_m": 0.045,
                        "width_m": 0.03,
                        "long_axis_yaw_rad": 0.0,
                        "offset_xy_m": [-0.03, -0.03],
                    }
                ],
            },
        ],
    }


def _watch_with_bumps(step):
    # A lying watch (f909m T5 l0): 50 x 22 x 18 mm, its face and buckle measured as two items on
    # top.
    return {
        "episode_steps_used": step,
        "support_plane_z_m": 0.765,
        "image_size": [640, 480],
        "regions": [
            {
                "id": 3,
                "centre_xyz": [-0.26, -0.155, 0.783],
                "height_m": 0.018,
                "length_m": 0.05,
                "width_m": 0.022,
                "long_axis_yaw_rad": 0.0,
                "pixel": [190, 262],
                "bbox": [180, 254, 204, 272],
                "on_top": [
                    {
                        "centre_xyz": [-0.24, -0.147, 0.783],
                        "height_above_support_m": 0.01,
                        "length_m": 0.02,
                        "width_m": 0.006,
                        "long_axis_yaw_rad": 0.0,
                        "offset_xy_m": [0.021, 0.008],
                    },
                    {
                        "centre_xyz": [-0.277, -0.166, 0.784],
                        "height_above_support_m": 0.012,
                        "length_m": 0.032,
                        "width_m": 0.013,
                        "long_axis_yaw_rad": 0.0,
                        "offset_xy_m": [-0.013, -0.011],
                    },
                ],
            },
        ],
    }


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_small_object_with_parts_on_top_is_picked_itself(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.26, -0.155, 0.775])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _watch_with_bumps(0))
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 3, "episode_steps_used": 0},
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["outcome"] == "placed"
    assert "on_top" not in result["measured_targets"]["pick"]


@pytest.mark.parametrize("robot", [("locate_objects",)], indirect=True)
def test_a_pick_region_carrying_one_item_picks_that_item(robot, monkeypatch):
    rpc, episode, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    monkeypatch.setattr(type(episode), "surface_objects", lambda self, camera: _pad_with_digit(0))
    locate(tools)

    _, result = invoke(
        tools,
        arm="left",
        pick_region={"id": 4, "episode_steps_used": 0},
        place=point(-0.10, -0.10, 0.77),
    )

    assert result["outcome"] == "placed"
    assert result["measured_targets"]["pick"]["on_top"] == 0
    assert result["measured_targets"]["pick"]["top_xyz"][:2] == [-0.2, -0.15]
