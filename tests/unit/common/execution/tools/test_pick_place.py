"""pick_place on the constructed native RPC servo: stage accounting and outcomes.

The fake reaches every commanded pose in one step, so this checks sequencing,
gripper evidence and budgets, not Isaac Sim kinematics.
"""

import json

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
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

    def request(self, op, **kwargs):
        if op == "eef_joint_target":
            limited = {}
            for index, name in enumerate(("left", "right")):
                target = dict(kwargs["targets"][name])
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
        reply = super().request(op, **kwargs)
        if op == "chunk_step" and self.slip_after_close:
            self.opening = [
                0.1 if value == 0.4 and self.tick > self.closed_at else value
                for value in self.opening
            ]
        if op == "teacher_observation":
            states = np.zeros(14)
            states[6], states[13] = self.opening
            reply["states"] = states
            if self.measured_fingers:
                # Each finger travels up to 25 mm; a held object stops them part way.
                reply["finger_joint_positions_m"] = [[0.025 * v, 0.025 * v] for v in self.opening]
            else:
                # Older workers report only the policy vector (normalized fallback).
                reply.pop("finger_joint_positions_m", None)
        return reply


@pytest.fixture
def robot(tmp_path):
    rpc = GraspRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    tools = RoboticsToolExecutor(
        build_robotics_tool_executors(episode=episode, tool_ids=("pick_place",)),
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


def test_unreachable_place_keeps_the_object_held(robot):
    rpc, _, tools = robot
    rpc.objects.append([0.20, -0.15, 0.775])
    rpc.reach = 0.35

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

    _, far_place = invoke(tools, pick=point(0.20, -0.15, 0.785), place=point(-0.30, 0.05, 0.84))
    _, far_pick = invoke(tools, arm="left", pick=point(0.30, -0.10, 0.785))

    assert far_place["outcome"] == "place_unreachable" and far_place["stages"] == []
    assert far_pick["outcome"] == "pick_unreachable" and far_pick["stages"] == []
    assert far_place["other_arm"] == "left" and len(far_place["handover_point_xy"]) == 2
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


def test_a_long_approach_is_progress_not_a_stall(robot):
    rpc, episode, tools = robot
    rpc.objects.append([-0.02, -0.06, 0.775])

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


def test_park_returns_the_arm_to_its_reset_pose(robot):
    rpc, _, tools = robot
    rpc.objects.append([-0.20, -0.15, 0.775])
    invoke(tools, pick=point(-0.20, -0.15, 0.785), place=point(-0.10, -0.10, 0.77))

    _, result = invoke(tools, arm="left", park=True)

    assert result["outcome"] == "parked"
    assert np.allclose(rpc.positions[0], [-0.30, -0.35, 0.92], atol=0.01)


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
