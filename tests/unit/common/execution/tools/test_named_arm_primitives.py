"""Constructed native RPC servo: exercises real Episode, tools and Dojo backend.

This checks contracts and feedback, not Isaac Sim kinematics or benchmark success.
"""

import json
from copy import deepcopy

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
)
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools.primitives import (
    MOVE_TO_SPEC,
    primitive_spec,
)
from alphaapollo.tool_execution.tools import ExecutionContext, ToolCatalog, ToolError, ToolRequest
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import NativeRPC, task


class ServoRPC(NativeRPC):
    def __init__(self, *, metric_depth=False):
        super().__init__()
        self.metric_depth = metric_depth
        self.quaternions = [[1.0, 0.0, 0.0, 0.0] for _ in range(2)]
        self.pending = None

    def request(self, op, **kwargs):
        if op == "eef_joint_target":
            self.calls.append((op, kwargs))
            self.pending = deepcopy(kwargs["targets"])
            return dict(physical_steps=0, action=[0.0] * 14)
        reply = super().request(op, **kwargs)
        if op == "teacher_observation":
            reply["eef_quaternions_wxyz"] = np.asarray(self.quaternions)
            if self.metric_depth:
                reply.update(
                    metric_depth_cameras=["fixed_camera"], camera_calibration={"fixed_camera": {}}
                )
            reply["finger_joint_positions_m"] = [[0.01, 0.011], [0.024, 0.025]]
        if op == "chunk_step":
            # Only acknowledged physical motion updates the measured pose.
            if self.pending is not None:
                for index, name in enumerate(("left", "right")):
                    self.positions[index] = self.pending[name]["position"]
                    self.quaternions[index] = self.pending[name]["quaternion_wxyz"]
                self.pending = None
            reply["steps"][0].update(terminated=False, truncated=False, success=False)
        return reply


@pytest.fixture
def dual(request, tmp_path):
    # A back_project grant selects the grounded-grasp ablation primitive contract.
    grounded = getattr(request, "param", False)
    rpc = ServoRPC(metric_depth=grounded)
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    tools = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode,
            tool_ids=(
                "set_gripper",
                "move_to",
                "retreat",
                "rotate_wrist",
                *(("back_project",) if grounded else ()),
            ),
        ),
        enforce_action_capabilities=True,
    )
    yield rpc, episode, tools
    tools.close()
    episode.close()


def invoke(tools, tool_id, context=None, **arguments):
    response = tools.execute(
        ToolRequest(call_id="test", tool_id=tool_id, arguments=arguments),
        context or ExecutionContext(session_id="test"),
    )
    return response, json.loads(response.stdout)


def prime(tools):
    response, _ = invoke(
        tools,
        "set_gripper",
        arm="left",
        open=False,
        steps=1,
        other_grippers_closed={"right": False},
    )
    assert response.exit_code == 0


@pytest.mark.parametrize(
    "tool_id,arguments",
    [
        ("move_to", {"x": 0.08, "y": 0.0, "z": 0.2}),
        ("retreat", {"distance_m": 0.06}),
        ("rotate_wrist", {"delta_yaw_rad": 0.2}),
    ],
)
@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("dual", [False, True], indirect=True, ids=["default", "grounded"])
def test_named_primitive_closes_on_selected_pose_and_holds_other_arm(
    request, dual, tool_id, arguments, arm
):
    rpc, episode, tools = dual
    prime(tools)
    other = "right" if arm == "left" else "left"
    held = deepcopy(rpc.positions[1 if arm == "left" else 0])
    before = episode.status().episode_steps_used
    response, result = invoke(tools, tool_id, arm=arm, **arguments)
    assert response.exit_code == 0 and result["reached"]
    grounded_fields = {
        "arm",
        "gripper_opening_normalized",
        "jaw_opening_m",
        "initial_eef_pos",
        "eef_delta_m",
    }
    if not request.node.callspec.params["dual"]:
        assert not grounded_fields & set(result)
    else:
        assert result["arm"] == arm
        assert result["gripper_opening_normalized"] == episode.observe().arms[arm].gripper_opening
        assert result["jaw_opening_m"] == pytest.approx(0.021807 if arm == "left" else 0.049807)
    assert result["simulator_steps_executed"] == episode.status().episode_steps_used - before
    assert episode.gripper_commands() == {"left": True, "right": False}
    for op, params in rpc.calls:
        if op != "eef_joint_target":
            continue
        assert params["targets"][other] == {
            "position": held,
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "gripper_closed": other == "left",
        }


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"arm": "third"},
        {"arm": "left", "hold_gripper_closed": True},
        {"arm": "left", "other_grippers_closed": {"right": False}},
        {"arm": "left", "hold_gripper_closed": True, "other_grippers_closed": {"left": False}},
        {"arm": "left", "hold_gripper_closed": True, "other_grippers_closed": {"right": 1}},
        {"arm": "left", "hold_gripper_closed": True, "other_gripper_closed": "false"},
        {
            "arm": "left",
            "hold_gripper_closed": True,
            "other_gripper_closed": False,
            "other_grippers_closed": {"right": True},
        },
    ],
)
def test_bad_arm_or_unknown_other_grip_refused_before_motion(dual, arguments):
    rpc, episode, tools = dual
    response, _ = invoke(tools, "move_to", x=0.05, y=0, z=0.2, **arguments)
    assert response.exit_code != 0
    assert rpc.actions == [] and episode.status().episode_steps_used == 0
    assert not any(op == "eef_joint_target" for op, _ in rpc.calls)


def test_policy_fraction_invalidates_all_boolean_intent_without_guessing(dual):
    rpc, episode, tools = dual
    prime(tools)
    # Native VLA action uses partial opening fractions, not boolean commands.
    episode.execute(RobotAction(kind="joint_position", arguments={"values": [0.3] * 14}))
    assert episode.gripper_commands() == {}
    before = len(rpc.actions)
    response, payload = invoke(tools, "retreat", arm="left", hold_gripper_closed=True)
    assert response.exit_code != 0 and "unknown" in payload["error"]
    assert len(rpc.actions) == before
    response, payload = invoke(
        tools,
        "retreat",
        arm="left",
        hold_gripper_closed=True,
        other_grippers_closed={"right": False},
        distance_m=0.03,
    )
    assert response.exit_code == 0 and payload["reached"]


@pytest.mark.parametrize("selected,opposite", [("left", "right"), ("right", "left")])
@pytest.mark.parametrize("dual", [True], indirect=True)
def test_two_arm_gripper_argument_shared_with_grasp(dual, selected, opposite):
    _, episode, tools = dual
    response, _ = invoke(
        tools, "set_gripper", arm=selected, open=False, steps=1, other_gripper_closed=False
    )
    assert response.exit_code == 0
    assert episode.gripper_commands() == {selected: True, opposite: False}
    for names in ((selected,), (selected, opposite, "third")):
        assert (
            "other_gripper_closed"
            not in primitive_spec(MOVE_TO_SPEC, names, grounded=True).parameters["properties"]
        )
    two_arms = (selected, opposite)
    assert (
        "other_gripper_closed"
        in (primitive_spec(MOVE_TO_SPEC, two_arms, grounded=True).parameters["properties"])
    )
    assert (
        "other_gripper_closed"
        not in (primitive_spec(MOVE_TO_SPEC, two_arms).parameters["properties"])
    )


def test_noop_pose_still_sends_changed_other_gripper_and_does_not_replay(dual):
    rpc, episode, tools = dual
    prime(tools)
    before = len(rpc.actions)
    response, payload = invoke(
        tools,
        "move_to",
        arm="left",
        x=0,
        y=0,
        z=0.2,
        other_grippers_closed={"right": True},
    )
    assert response.exit_code == 0 and payload["reached"]
    assert payload["simulator_steps_executed"] == len(rpc.actions) - before == 1
    known = episode.gripper_commands()
    known["right"] = False
    assert episode.gripper_commands()["right"] is True
    response, payload = invoke(tools, "move_to", arm="left", x=0, y=0, z=0.2)
    assert response.exit_code == 0 and payload["simulator_steps_executed"] == 0


def test_a_repeated_call_that_moves_nothing_is_counted(dual):
    rpc, episode, tools = dual
    prime(tools)
    _, moved = invoke(tools, "move_to", arm="left", x=0.04, y=0, z=0.2)
    assert moved["simulator_steps_executed"] > 0 and "no_motion" not in moved

    payloads = [invoke(tools, "move_to", arm="left", x=0.04, y=0, z=0.2)[1] for _ in range(3)]

    assert [p["simulator_steps_executed"] for p in payloads] == [0, 0, 0]
    assert [p["no_motion"]["repeats"] for p in payloads] == [1, 2, 3]
    assert "nothing moved" in payloads[0]["no_motion"]["note"]
    _, back = invoke(tools, "move_to", arm="left", x=0, y=0, z=0.2)
    assert back["simulator_steps_executed"] > 0 and "no_motion" not in back
    _, again = invoke(tools, "move_to", arm="left", x=0, y=0, z=0.2)
    assert again["no_motion"]["repeats"] == 1


def test_named_servo_obeys_native_step_budget(dual):
    _, _, tools = dual
    prime(tools)
    response, payload = invoke(
        tools,
        "move_to",
        arm="left",
        x=0.5,
        y=0,
        z=0.2,
        context=ExecutionContext(session_id="test", max_steps=2),
    )
    assert response.exit_code == 0 and not payload["reached"]
    assert payload["simulator_steps_executed"] == 2


def test_lost_native_ack_is_uncertain_and_never_retried(dual):
    rpc, _, tools = dual
    prime(tools)
    rpc.fail_step = True
    before = len(rpc.actions)
    response, payload = invoke(tools, "retreat", arm="left")
    assert response.exit_code != 0 and payload["progress_uncertain"] is True
    assert "simulator_steps_executed" not in payload
    assert len(rpc.actions) == before + 1


def test_specialized_schema_rejects_missing_arm_and_keeps_single_arm_schema():
    spec = primitive_spec(MOVE_TO_SPEC, ("left", "right"))
    assert "arm" not in MOVE_TO_SPEC.parameters["properties"]
    catalog = ToolCatalog((spec,))
    request = ToolRequest(call_id="test", tool_id="move_to", arguments={"x": 0, "y": 0, "z": 0})
    error = catalog.resolve(request)
    assert isinstance(error, ToolError) and "arm" in error.message


@pytest.fixture
def depth_grasp(tmp_path, request):
    calibration = dict(
        width=3,
        height=2,
        intrinsics=[[10, 0, 1], [0, 10, 1], [0, 0, 1]],
        extrinsics=np.eye(4).tolist(),
    )

    class DepthServo(ServoRPC):
        def request(self, op, **kwargs):
            if op == "depth_sample":
                return {**calibration, "step_id": self.tick, "depth_m": 0.2}
            reply = super().request(op, **kwargs)
            if op == "teacher_observation":
                reply["camera_calibration"] = {"fixed_camera": calibration}
                reply["metric_depth_cameras"] = ["fixed_camera"]
            return reply

    rpc = DepthServo()
    raw = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path))
    robot_task = task()
    context = EpisodeResetContext("apollo", 3, 7)
    backend = raw
    if getattr(request, "param", None) == "controller":
        from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction

        reset = raw.reset(robot_task, context)
        interaction = EpisodeInteraction(
            backend=raw,
            task=robot_task,
            reset_context=context,
            reset=reset,
            observation=raw.observe(),
            policy_horizon=500,
        )
        backend = interaction.attach_backend()
    episode = BackendRobotEpisode(backend=backend, task=robot_task, reset_context=context)
    episode.reset()
    tools = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode,
            tool_ids=("view_camera_meta", "back_project", "grasp_plan", "execute_grasp"),
        ),
        enforce_action_capabilities=True,
    )
    yield rpc, episode, tools, calibration
    tools.close()
    episode.close()
    if backend is not raw:
        raw.close()


@pytest.mark.parametrize("coordinate_type", [int, float])
def test_depth_grasp_uses_public_episode_timestamp_and_calibrated_view(
    depth_grasp, coordinate_type
):
    rpc, _, tools, calibration = depth_grasp
    response, meta = invoke(tools, "view_camera_meta", camera="fixed_camera")
    assert response.exit_code == 0 and meta["cameras"]["fixed_camera"] == calibration
    response, point = invoke(tools, "back_project", camera="fixed_camera", pixel={"x": 1, "y": 1})
    assert response.exit_code == 0
    ref = point["target_ref"]
    ref["pixel"] = {axis: coordinate_type(value) for axis, value in ref["pixel"].items()}
    response, plan = invoke(
        tools,
        "grasp_plan",
        arm="right",
        target_ref=ref,
        edge_pixels=[{"x": coordinate_type(x), "y": ref["pixel"]["y"]} for x in (0, 2)],
    )
    assert response.exit_code == 0 and rpc.tick == 0
    assert plan["measured_span_m"] == pytest.approx(0.04)
    response, done = invoke(
        tools,
        "execute_grasp",
        candidate_id=plan["candidates"][0]["candidate_id"],
        other_gripper_closed=False,
    )
    assert response.exit_code == 0
    assert done["stop_reason"] == "retention_unverified"
    assert done["simulator_steps_executed"] == rpc.tick
    assert len(done["stages"]) == 5


@pytest.mark.parametrize(
    "delay_at,expected_steps",
    [("primitive_entry", 0), ("gripper_read", 0), ("first_step", 0), ("second_step", 1)],
)
def test_grasp_deadline_reaches_native_dispatch(depth_grasp, monkeypatch, delay_at, expected_steps):
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.tools import grasp, primitives

    rpc, episode, tools, _ = depth_grasp
    _, point = invoke(tools, "back_project", camera="fixed_camera", pixel={"x": 1, "y": 1})
    _, plan = invoke(tools, "grasp_plan", arm="right", target_ref=point["target_ref"])
    args = dict(candidate_id=plan["candidates"][0]["candidate_id"], other_gripper_closed=False)
    clock = SimpleNamespace(now=0.0)
    with monkeypatch.context() as patch:
        patch.setattr(grasp, "time", SimpleNamespace(monotonic=lambda: clock.now))
        patch.setattr(primitives, "_monotonic", lambda: clock.now)
        if delay_at == "primitive_entry":
            execute = primitives.PrimitiveTools.execute

            def delayed_entry(self, *args, **kwargs):
                clock.now = 2.0
                return execute(self, *args, **kwargs)

            patch.setattr(primitives.PrimitiveTools, "execute", delayed_entry)
        elif delay_at == "gripper_read":
            read = type(episode).gripper_commands

            def slow_read(self):
                clock.now = 2.0
                return read(self)

            patch.setattr(type(episode), "gripper_commands", slow_read)
        else:
            step = primitives.PrimitiveTools._step

            def delayed_step(self, *args, **kwargs):
                if rpc.tick == expected_steps:
                    clock.now = 2.0
                return step(self, *args, **kwargs)

            patch.setattr(primitives.PrimitiveTools, "_step", delayed_step)
        _, receipt = invoke(
            tools, "execute_grasp", context=ExecutionContext(session_id="slow", timeout_s=1), **args
        )
    assert receipt["stop_reason"] == "timeout"
    assert rpc.tick == receipt["simulator_steps_executed"] == expected_steps
    assert len(rpc.actions) == expected_steps
    assert len([op for op, _ in rpc.calls if op == "eef_joint_target"]) == expected_steps
    assert receipt["attempts"] == (1 if expected_steps else 0)
    assert [s["stage"] for s in receipt["stages"]] == (["open"] if expected_steps else [])
    response, retried = invoke(tools, "execute_grasp", **args)
    if expected_steps:
        assert response.exit_code and retried["selection_error"] == "stale_candidate"
    else:
        assert response.exit_code == 0 and rpc.tick == retried["simulator_steps_executed"] > 0


def assert_controller_accounting(interaction, journal, expected_steps):
    from alphaapollo.domains.robotics.planning.accounting import project_robotics_accounting

    result = project_robotics_accounting(
        {
            "driver_attempts": [],
            "action_attempts": [
                {
                    "phase": "policy",
                    "phase_index": attempt.policy_index,
                    "steps_before": attempt.raw_steps_before,
                    "steps_after": attempt.raw_steps_after,
                    "backend_entered": attempt.backend_entered,
                    "consumed": attempt.consumed,
                }
                for attempt in interaction.action_attempts
            ],
            "execution": {
                "schema_version": 2,
                "episode_execution_id": journal.execution_id,
                "retry_ordinal": 0,
                "boundaries": journal.snapshot(),
            },
        }
    )
    assert result["status"] == "available", result["rejection"]
    for metric in ("native_action_attempts", "confirmed_policy_steps"):
        assert result["metrics"][metric]["value"] == expected_steps


@pytest.mark.parametrize(
    "depth_grasp,managed",
    [("direct", False), ("direct", True), ("controller", False)],
    indirect=["depth_grasp"],
)
@pytest.mark.parametrize(
    "delay,previous_steps,stage_steps",
    [
        ("ik", 0, []),
        ("ik", 1, [1]),
        ("ik", 12, [12]),
        ("ack", 0, [1]),
    ],
)
def test_grasp_deadline_at_chunk_send(
    depth_grasp, monkeypatch, managed, delay, previous_steps, stage_steps
):
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
        ManagedRoboDojoBackend,
    )
    from alphaapollo.domains.robotics.tools import grasp, primitives

    rpc, episode, tools, _ = depth_grasp
    interaction = getattr(episode._backend, "_interaction", None)
    if interaction is not None:
        from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal

        journal = ExecutionJournal("deadline", metadata={"driver_mode": "interactive"})
        monkeypatch.setattr(interaction, "_episode_execution_id", journal.execution_id)
        monkeypatch.setattr(interaction, "_execution_journal", journal)
    if managed:
        # Exercise the production forwarding path using the already-reset RPC peer.
        wrapper = object.__new__(ManagedRoboDojoBackend)
        wrapper.worker = {"enable_depth": True}
        wrapper._backend = episode._backend
        wrapper._broken = False
        wrapper._fatal_error = None
        monkeypatch.setattr(episode, "_backend", wrapper)
    _, point = invoke(tools, "back_project", camera="fixed_camera", pixel={"x": 1, "y": 1})
    _, plan = invoke(tools, "grasp_plan", arm="right", target_ref=point["target_ref"])
    args = dict(candidate_id=plan["candidates"][0]["candidate_id"], other_gripper_closed=False)

    now = 0.0
    send_times = []
    request = rpc.request

    def delayed_reply(op, **kwargs):
        nonlocal now
        before = rpc.tick
        if op == "chunk_step":
            send_times.append(now)
        reply = request(op, **kwargs)
        if before == previous_steps:
            if delay == "ik" and op == "eef_joint_target":
                assert reply["physical_steps"] == 0 and rpc.tick == before
                now = 2.0
            elif delay == "ack" and op == "chunk_step":
                now = 2.0
        return reply

    with monkeypatch.context() as clock:
        clock.setattr(grasp, "time", SimpleNamespace(monotonic=lambda: now))
        clock.setattr(primitives, "_monotonic", lambda: now)
        clock.setattr(rpc, "request", delayed_reply)
        response, receipt = invoke(
            tools,
            "execute_grasp",
            context=ExecutionContext(session_id="deadline", timeout_s=1),
            **args,
        )

    assert response.exit_code == 0 and receipt["stop_reason"] == "timeout"
    assert rpc.tick == receipt["simulator_steps_executed"] == sum(stage_steps)
    assert send_times == [0.0] * rpc.tick
    assert receipt["attempts"] == int(bool(stage_steps))
    assert [stage["simulator_steps_executed"] for stage in receipt["stages"]] == stage_steps
    if managed:
        assert not wrapper._broken and wrapper.fatal_error is None
    if interaction is not None:
        assert_controller_accounting(interaction, journal, rpc.tick)
        assert interaction.fatal_error is None
        assert (
            interaction.policy_steps
            == len(interaction.actions)
            == len(interaction.action_attempts)
            == rpc.tick
        )
    response, retried = invoke(tools, "execute_grasp", **args)
    if stage_steps:
        assert response.exit_code and retried["selection_error"] == "stale_candidate"
        assert rpc.tick == sum(stage_steps)
    else:
        assert response.exit_code == 0 and rpc.tick == retried["simulator_steps_executed"] > 0
        if interaction is not None:
            assert_controller_accounting(interaction, journal, rpc.tick)


@pytest.mark.parametrize("depth_grasp", ["direct", "controller"], indirect=True)
def test_grasp_lost_native_ack_counts_dispatch_without_replaying(depth_grasp):
    rpc, _, tools, _ = depth_grasp
    _, point = invoke(tools, "back_project", camera="fixed_camera", pixel={"x": 1, "y": 1})
    _, plan = invoke(tools, "grasp_plan", arm="right", target_ref=point["target_ref"])
    args = dict(candidate_id=plan["candidates"][0]["candidate_id"], other_gripper_closed=False)
    rpc.fail_step = True
    response, receipt = invoke(tools, "execute_grasp", **args)
    assert response.exit_code and receipt["progress_uncertain"]
    assert receipt["attempts"] == 1 and receipt["stop_reason"] == "execution_uncertain"
    assert "simulator_steps_executed" not in receipt
    assert len(rpc.actions) == 1
    response, _ = invoke(tools, "execute_grasp", **args)
    assert response.exit_code and len(rpc.actions) == 1


@pytest.mark.parametrize("profile,limit", [("standard", 0.03), ("precision", 0.01)])
@pytest.mark.parametrize("dual", [True], indirect=True)
def test_move_profile_bounds_native_command_and_holds_other_arm(dual, profile, limit):
    rpc, _, tools = dual
    prime(tools)
    start, other = deepcopy(rpc.positions)
    reply, receipt = invoke(
        tools,
        "move_to",
        arm="left",
        profile=profile,
        mode="relative",
        x=0.09,
        y=0.0,
        z=0.0,
        max_steps=1,
    )
    assert reply.exit_code == 0 and receipt["profile"] == profile
    assert receipt["stop_reason"] == "step_limit"
    assert rpc.positions[0] == pytest.approx(np.array(start) + [limit, 0, 0])
    assert rpc.positions[1] == other


@pytest.mark.parametrize("dual", [True], indirect=True)
def test_precision_uses_five_mm_default_and_rejects_contact_profile(dual):
    rpc, episode, tools = dual
    prime(tools)
    args = dict(arm="left", mode="relative", x=0.008, y=0.0, z=0.0)
    before = episode.status().episode_steps_used
    reply, _ = invoke(tools, "move_to", profile="contact_approach", **args)
    assert reply.exit_code != 0 and episode.status().episode_steps_used == before
    _, standard = invoke(tools, "move_to", profile="standard", **args)
    assert standard["reached"] and standard["simulator_steps_executed"] == 0
    _, precise = invoke(tools, "move_to", profile="precision", **args)
    assert precise["reached"] and precise["simulator_steps_executed"] == 1


def test_the_planner_sees_a_call_that_moved_nothing():
    from alphaapollo.domains.robotics.environment.projection import _project_tool_result

    note = {"repeats": 2, "note": "nothing moved"}
    shown = _project_tool_result(
        "move_to", {"reached": True, "simulator_steps_executed": 0, "no_motion": note}
    )

    assert shown["no_motion"] == note


def test_default_grants_keep_grounded_parameters_opt_in():
    """Default-off grounded actions publish the exact schemas of the #697 base.

    The digest covers every non-grounded catalog spec, named-arm primitive
    specializations and narrowed vla_act specs; it was computed on a4a1c8ac.
    """
    import hashlib

    from alphaapollo.domains.robotics.tools import ROBOTICS_TOOL_SPECS, vla_act_spec
    from alphaapollo.domains.robotics.tools._shared import thaw_json
    from alphaapollo.domains.robotics.tools.grasp import GROUNDED_TOOL_IDS

    def public(spec):
        return {
            "tool_id": spec.tool_id,
            "description": spec.description,
            "parameters": thaw_json(spec.parameters),
        }

    primitives = {"set_gripper", "retreat", "move_to", "rotate_wrist"}
    specs = [public(spec) for spec in ROBOTICS_TOOL_SPECS if spec.tool_id not in GROUNDED_TOOL_IDS]
    specs += [
        public(primitive_spec(spec, arms))
        for spec in ROBOTICS_TOOL_SPECS
        if spec.tool_id in primitives
        for arms in (("left", "right"), ("a", "b", "c"))
    ]
    specs += [
        public(vla_act_spec(max_actions_limit=limit, supports_gripper_handoff=handoff))
        for limit in (15, 25, 200)
        for handoff in (True, False)
    ]
    digest = hashlib.sha256(json.dumps(specs, sort_keys=True).encode()).hexdigest()
    # Default descriptions clarify boolean gripper-command provenance; grounded
    # parameters remain opt-in. Pin both the descriptions and parameter schemas.
    # The catalog also lists locate_objects and pick_place (published only when
    # granted), and vla_act has the optional stop_when_object_lifted flag.
    assert digest == "70babb39431d8be8cd7daa1ef0eb0c9a34ff1196c8d36177fc93dea7709cc3a2"
