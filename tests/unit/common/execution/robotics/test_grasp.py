"""Exercise the composite tool's observation identity, motion budget and retry decisions."""

import json
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.tools.grasp import GraspTools
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest, ToolResponse


class Scene:
    def __init__(self):
        self.step = 0
        self.opening = 0.0
        self.shift = 0.0
        self.report_pose = True
        self.position = (0.0, 0.0, 0.8)
        from alphaapollo.domains.robotics.runtime.backends.robodojo.grasp_geometry import (
            X5_GRASP_GEOMETRY,
        )

        self.geometry = X5_GRASP_GEOMETRY

    def grasp_geometry(self):
        return self.geometry

    def action_capabilities(self):
        from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION
        from alphacore.environments.robotics.schemas import RobotActionCapabilities

        from alphaapollo.domains.robotics.runtime.grasp_geometry import PARALLEL_JAW_GRASP

        return RobotActionCapabilities(
            semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION, PARALLEL_JAW_GRASP})
        )

    def status(self):
        return SimpleNamespace(done=False, episode_steps_used=self.step)

    def observe(self):
        return SimpleNamespace(
            observation_timestamp=str(self.step),
            arms={
                arm: SimpleNamespace(
                    gripper_opening=self.opening,
                    end_effector_frame="environment_origin",
                    end_effector_position_m=self.position if self.report_pose else None,
                    end_effector_quaternion_xyzw=(0, 0, 0, 1),
                )
                for arm in self.geometry.arm_names
            },
            rgb_views=(SimpleNamespace(name=self.geometry.camera),),
        )

    def jaw_openings_m(self):
        return {"right": self.opening * 0.08}

    def back_project(self, *, camera, pixel_x, pixel_y):
        return SimpleNamespace(
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            steps_used=self.step,
            observation_timestamp=str(self.step),
            world_xyz=(pixel_x * 0.001, 0.0, 0.8 + (self.shift if self.step else 0.0)),
        )


class Motion:
    def __init__(self, scene, grounded=False):
        assert grounded, "grasp stages use the grounded primitive contract"
        self.scene = scene
        self.calls = []
        self.lose_ack = False

    def execute(self, request, context, *, deadline, on_first_dispatch):
        on_first_dispatch()
        self.calls.append(request)
        if self.lose_ack:
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                exit_code=1,
                stdout=json.dumps({"progress_uncertain": True}),
            )
        steps = min(context.max_steps, 3)
        self.scene.step += steps
        if steps == 3 and request.tool_id == "move_to":
            self.scene.position = tuple(request.arguments[axis] for axis in ("x", "y", "z"))
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(
                {
                    "simulator_steps_executed": steps,
                    "stop_reason": "target_reached" if steps == 3 else "step_limit",
                    "reached": steps == 3,
                }
            ),
        )


@pytest.fixture
def rig(monkeypatch):
    scene = Scene()
    monkeypatch.setattr("alphaapollo.domains.robotics.tools.grasp.PrimitiveTools", Motion)
    return GraspTools(scene)


def call(tool, name, args, cap=100):
    r = tool.execute(
        ToolRequest(call_id=name, tool_id=name, arguments=args),
        ExecutionContext(session_id="fixture", max_steps=cap),
    )
    return json.loads(r.stdout)


def target(step, rigid=True):
    return {
        "arm": "right",
        "target_ref": {
            "camera": "fixed_camera",
            "episode_steps_used": step,
            "pixel": {"x": 20, "y": 10},
        },
        "edge_pixels": [{"x": 10, "y": 10}, {"x": 30, "y": 10}],
        "rigid": rigid,
    }


def plan(tool, rigid=True):
    return call(tool, "grasp_plan", target(tool.episode.step, rigid))["candidates"]


def execute(tool, candidates, cap=100):
    return call(
        tool,
        "execute_grasp",
        {"candidate_id": candidates[0]["candidate_id"], "other_gripper_closed": False},
        cap,
    )


def test_empty_close_retries_once_with_distinct_pose_and_shared_budget(rig):
    candidates = plan(rig)
    assert rig.episode.step == 0
    assert candidates[0]["jaw_width_m"] == pytest.approx(0.028)
    assert candidates[0]["quaternion_xyzw"] != candidates[1]["quaternion_xyzw"]
    result = execute(rig, candidates)
    assert result["stop_reason"] == "empty_close"
    assert result["attempts"] == 2 and result["simulator_steps_executed"] == 30
    assert [s["stage"] for s in result["stages"]] == [
        "open",
        "approach",
        "descend",
        "close",
        "test_lift",
    ] * 2
    assert "stale" in execute(rig, candidates)["error"]


@pytest.mark.parametrize("rigid,opening,shift", [(False, 0, 0), (True, 0.5, 0), (True, 0, 0.04)])
def test_uncertain_close_preserves_grip_and_asks_for_observation(rig, rigid, opening, shift):
    rig.episode.opening = opening
    rig.episode.shift = shift
    result = execute(rig, plan(rig, rigid))
    assert result["attempts"] == 1 and result["stop_reason"] == "retention_unverified"
    assert rig.motion.calls[-1].arguments["hold_gripper_closed"]


def test_missing_physical_aperture_never_retries_on_policy_state(rig):
    rig.episode.jaw_openings_m = lambda: {}
    result = execute(rig, plan(rig))
    assert result["attempts"] == 1 and result["stop_reason"] == "retention_unverified"


@pytest.mark.parametrize("sensor", ["jaw_openings_m", "back_project"])
def test_lift_read_failure_preserves_public_receipt_without_retry(rig, monkeypatch, sensor):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    args = {"candidate_id": plan(rig)[0]["candidate_id"], "other_gripper_closed": False}

    def unavailable(**kwargs):
        assert rig.episode.step == 15
        raise OSError("sensor unavailable")

    monkeypatch.setattr(rig.episode, sensor, unavailable)
    request = ToolRequest(call_id="lift", tool_id="execute_grasp", arguments=args)
    response = rig.execute(request, ExecutionContext(session_id="fixture"))
    public = agent_tool_response_payload(response, request=request)
    assert rig.episode.step == 15 and len(rig.motion.calls) == 5
    assert response.exit_code == 0, public
    result = public["result"]
    assert result["attempts"] == 1 and result["stop_reason"] == "retention_unverified"
    assert result["simulator_steps_executed"] == result["episode_steps_used"] == 15
    assert [s["stage"] for s in result["stages"]] == [
        "open",
        "approach",
        "descend",
        "close",
        "test_lift",
    ]
    assert result["stages"][-1]["grasp_evidence"] == "retention_unverified"


def test_integral_json_budget_executes_the_current_plan(rig):
    args = {"candidate_id": plan(rig)[0]["candidate_id"], "other_gripper_closed": False}
    invalid = call(rig, "execute_grasp", {**args, "max_steps": 17.5})
    assert "error" in invalid and not rig.motion.calls
    result = call(rig, "execute_grasp", {**args, "max_steps": 17.0})
    assert rig.episode.step == 17, result
    assert result["simulator_steps_executed"] == 17 and result["stop_reason"] == "step_limit"


def test_deadline_before_first_motion_preserves_candidate(rig, monkeypatch):
    import alphaapollo.domains.robotics.tools.grasp as grasp

    args = {
        "candidate_id": plan(rig, rigid=False)[0]["candidate_id"],
        "other_gripper_closed": False,
    }
    with monkeypatch.context() as clock:
        clock.setattr(grasp, "time", SimpleNamespace(monotonic=iter([0.0, 2.0]).__next__))
        request = ToolRequest(call_id="timeout", tool_id="execute_grasp", arguments=args)
        response = rig.execute(request, ExecutionContext(session_id="fixture", timeout_s=1))
    receipt = json.loads(response.stdout)
    assert receipt["stop_reason"] == "timeout"
    assert receipt["stages"] == [] and receipt["simulator_steps_executed"] == 0
    assert receipt["attempts"] == 0
    assert not rig.motion.calls
    result = call(rig, "execute_grasp", args)
    assert result.get("simulator_steps_executed") == 15, result


def test_slow_pre_dispatch_measurement_preserves_candidate(rig, monkeypatch):
    candidate = plan(rig, rigid=False)
    clock = SimpleNamespace(now=0.0)
    measure = rig._measured_state

    def slow_measure(*args):
        clock.now = 2.0
        return measure(*args)

    with monkeypatch.context() as patch:
        patch.setattr(
            "alphaapollo.domains.robotics.tools.grasp.time",
            SimpleNamespace(monotonic=lambda: clock.now),
        )
        patch.setattr(rig, "_measured_state", slow_measure)
        request = ToolRequest(
            call_id="slow",
            tool_id="execute_grasp",
            arguments={"candidate_id": candidate[0]["candidate_id"], "other_gripper_closed": False},
        )
        response = rig.execute(request, ExecutionContext(session_id="fixture", timeout_s=1))
    receipt = json.loads(response.stdout)
    assert receipt["stop_reason"] == "timeout"
    assert receipt["attempts"] == receipt["simulator_steps_executed"] == rig.episode.step == 0
    assert not receipt["stages"] and not rig.motion.calls
    assert execute(rig, candidate)["simulator_steps_executed"] == 15


@pytest.mark.parametrize("acknowledged_steps, attempts", [(3, 1), (18, 2)])
def test_status_failure_after_ack_preserves_confirmed_stages(
    rig, monkeypatch, acknowledged_steps, attempts
):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    start = rig.episode.step = 7
    candidate = plan(rig)[0]["candidate_id"]
    status = rig.episode.status
    failed = False

    def fail_once_after_ack():
        nonlocal failed
        if not failed and rig.episode.step == start + acknowledged_steps:
            failed = True
            raise OSError("private status backend details")
        return status()

    monkeypatch.setattr(rig.episode, "status", fail_once_after_ack)
    request = ToolRequest(
        call_id="status-read",
        tool_id="execute_grasp",
        arguments={"candidate_id": candidate, "other_gripper_closed": False},
    )
    response = rig.execute(request, ExecutionContext(session_id="fixture"))
    public = agent_tool_response_payload(response, request=request)
    assert failed and rig.episode.status().episode_steps_used == start + acknowledged_steps
    assert response.exit_code != 0 and public["isError"]
    assert "episode status" in public["error"]
    assert "private status backend details" not in json.dumps(public)
    assert public.get("simulator_steps_executed") == acknowledged_steps, public
    result = public["result"]
    assert result["stop_reason"] == "status_read_failed"
    assert result["attempts"] == attempts
    assert result["episode_steps_used"] == start + acknowledged_steps
    assert len(result["stages"]) == len(rig.motion.calls) == acknowledged_steps // 3
    assert sum(s["simulator_steps_executed"] for s in result["stages"]) == acknowledged_steps
    assert result["stages"][-1]["stage"] == "open" and result["stages"][-1]["reached"]
    assert "progress_uncertain" not in public


def test_empty_close_at_budget_limit_does_not_count_undispatched_retry(rig):
    result = execute(rig, plan(rig), cap=15)
    assert result["simulator_steps_executed"] == rig.episode.step == 15
    assert result["stages"][-1]["grasp_evidence"] == "empty_close"
    assert result["stop_reason"] == "step_limit"
    assert result["attempts"] == 1 and len(rig.motion.calls) == 5


def test_shared_budget_cannot_restart_for_retry(rig):
    result = execute(rig, plan(rig), cap=17)
    assert result["simulator_steps_executed"] == rig.episode.step == 17
    assert result["stop_reason"] == "step_limit"


def test_uncertain_execution_never_replays_or_reports_exact_progress(rig):
    rig.motion.lose_ack = True
    candidates = plan(rig)
    result = execute(rig, candidates)
    assert result["progress_uncertain"] and "simulator_steps_executed" not in result
    assert execute(rig, candidates)["selection_error"] == "stale_candidate"
    assert len(rig.motion.calls) == 1


def test_stale_candidate_rejected_before_any_motion(rig):
    candidates = plan(rig)
    rig.episode.step += 1
    assert "stale" in execute(rig, candidates)["error"]
    assert not rig.motion.calls


def test_x5_directions_identify_pose_and_reject_parallel_jaws():
    from alphaapollo.domains.robotics.runtime.pose import x5_orientation

    assert x5_orientation([1, 0, 0], [0, 1, 0]) == pytest.approx([0, 0, 0, 1])
    with pytest.raises(ValueError, match="perpendicular"):
        x5_orientation([1, 0, 0], [1, 0.01, 0])


def test_candidate_jaw_tracks_measured_edges_on_an_inclined_board(rig):
    from scipy.spatial.transform import Rotation

    original = rig.episode.back_project

    def inclined(**kwargs):
        point = original(**kwargs)
        x, y, z = point.world_xyz
        point.world_xyz = (x, y, z + 0.5 * x)
        return point

    rig.episode.back_project = inclined
    candidates = plan(rig)
    assert len(candidates) == 2
    for c in candidates:
        rotation = Rotation.from_quat(c["quaternion_xyzw"])
        jaw = rotation.apply([0, 1, 0])
        assert jaw[2] / jaw[0] == pytest.approx(0.5)
        assert rotation.apply([1, 0, 0])[2] < -0.7


@pytest.mark.parametrize(
    "target, edges, check",
    [
        (20, (19, 21), "opposing_edges_must_span_4_to_76_mm"),
        (55, (10, 30), "target_far_from_edge_midpoint"),
    ],
)
def test_rejected_edges_explain_the_failed_measurement_to_the_planner(rig, target, edges, check):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    request = ToolRequest(
        call_id="geometry",
        tool_id="grasp_plan",
        arguments={
            "arm": "right",
            "target_ref": {
                "camera": "fixed_camera",
                "episode_steps_used": 0,
                "pixel": {"x": target, "y": 10},
            },
            "edge_pixels": [{"x": x, "y": 10} for x in edges],
        },
    )
    reply = rig.execute(request, ExecutionContext(session_id="fixture"))
    result = agent_tool_response_payload(reply, request=request)["result"]
    assert result["stop_reason"] == "edge_geometry_outside_grasp_range"
    assert result["edge_check"] == check and result["candidates"] == []
    assert result["target_to_edge_midpoint_m"] == pytest.approx(abs(target - sum(edges) / 2) / 1000)
    assert rig.episode.step == 0


def test_execute_current_target_under_one_shared_budget(rig):
    result = call(rig, "execute_grasp", {"target": target(0), "other_gripper_closed": False}, 17)
    assert result["simulator_steps_executed"] == rig.episode.step == 17
    assert result["attempts"] == 2 and result["stop_reason"] == "step_limit"
    assert result["stages"][4]["grasp_evidence"] == "empty_close"


def test_execute_target_rejects_stale_or_ambiguous_selection_before_motion(rig):
    candidate = plan(rig)[0]["candidate_id"]
    both = {"candidate_id": candidate, "target": target(0), "other_gripper_closed": False}
    assert "exactly one" in call(rig, "execute_grasp", both)["error"]
    assert "exactly one" in call(rig, "execute_grasp", {"other_gripper_closed": False})["error"]
    rig.episode.step = 1
    del both["candidate_id"]
    assert "current step" in call(rig, "execute_grasp", both)["error"]
    assert not rig.motion.calls


def test_rejected_direct_target_explains_geometry_without_moving(rig):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    surface = target(0)
    surface["edge_pixels"][0]["x"] = 29
    req = ToolRequest(
        call_id="narrow",
        tool_id="execute_grasp",
        arguments={"target": surface, "other_gripper_closed": False},
    )
    response = rig.execute(req, ExecutionContext(session_id="fixture"))
    public = agent_tool_response_payload(response, request=req)["result"]
    assert public["attempts"] == 0 and public["simulator_steps_executed"] == 0
    assert public["edge_check"] == "opposing_edges_must_span_4_to_76_mm"
    assert public["measured_span_m"] == pytest.approx(0.001)
    assert not rig.motion.calls


def test_changed_profile_invalidates_candidate_without_motion(rig):
    from dataclasses import replace

    candidates = plan(rig)
    rig.episode.geometry = replace(rig.episode.geometry, test_lift_m=0.06)
    assert "geometry changed" in execute(rig, candidates)["error"]
    assert not rig.motion.calls


@pytest.mark.parametrize(
    "holds",
    [
        {},
        {"other_grippers_closed": {"unknown": False}},
        {"other_gripper_closed": False, "other_grippers_closed": {"left": False}},
    ],
)
def test_missing_or_ambiguous_other_gripper_commands_refuse_before_motion(rig, holds):
    c = plan(rig)[0]
    result = call(rig, "execute_grasp", {"candidate_id": c["candidate_id"], **holds})
    assert "error" in result
    assert not rig.motion.calls


def test_single_arbitrary_arm_camera_and_rotated_tool_axes(rig):
    from dataclasses import replace

    from scipy.spatial.transform import Rotation

    rig.episode.geometry = replace(
        rig.episode.geometry,
        arm_names=("tool",),
        camera="overhead",
        approach_axis_local=(0, 0, 1),
        jaw_axis_local=(1, 0, 0),
        tool_point_local_m=(0, 0, 0.12),
        test_lift_m=0.03,
    )
    t = target(0, rigid=False)
    t["arm"] = "tool"
    t["target_ref"]["camera"] = "overhead"
    result = call(rig, "execute_grasp", {"target": t, "other_grippers_closed": {}})
    assert result["attempts"] == 1
    assert result["simulator_steps_executed"] == 15
    assert all(
        c.arguments["arm"] == "tool" and c.arguments["other_grippers_closed"] == {}
        for c in rig.motion.calls
    )
    descend, lift = rig.motion.calls[2], rig.motion.calls[4]
    assert descend.arguments["tool_point_local_m"] == [0, 0, 0.12]
    assert lift.arguments["z"] - descend.arguments["z"] == pytest.approx(0.03)
    q = Rotation.from_quat(descend.arguments["quaternion_xyzw"])
    assert q.apply([0, 0, 1])[2] < -0.7


def test_model_schema_uses_qualified_arm_and_camera(rig):
    from dataclasses import replace

    from alphaapollo.domains.robotics.tools.grasp import GRASP_SPECS, grasp_spec

    g = replace(rig.episode.geometry, arm_names=("tool",), camera="overhead")
    specs = [grasp_spec(s, g) for s in GRASP_SPECS]
    for s in specs:
        p = s.parameters if s.tool_id == "grasp_plan" else s.parameters["properties"]["target"]
        assert tuple(p["properties"]["arm"]["enum"]) == ("tool",)
        assert tuple(p["properties"]["target_ref"]["properties"]["camera"]["enum"]) == ("overhead",)
    assert "other_gripper_closed" not in specs[1].parameters["properties"]
    assert "enum" not in GRASP_SPECS[0].parameters["properties"]["arm"]


@pytest.mark.parametrize(
    "arm_names, overrides, accepted",
    [
        (("left", "right"), {}, False),
        (("left", "right"), {"other_gripper_closed": False}, True),
        (("left", "right"), {"other_grippers_closed": {"left": False}}, False),
        (("left", "right"), {"other_grippers_closed": {}}, False),
        (
            ("left", "right"),
            {"other_gripper_closed": False, "other_grippers_closed": {"left": False}},
            False,
        ),
        (("left", "right"), {"other_grippers_closed": {"left": "false"}}, False),
        (("a", "b", "c"), {}, False),
        (("a", "b", "c"), {"other_gripper_closed": False}, False),
        (("a", "b", "c"), {"other_grippers_closed": {"b": False, "c": True}}, True),
        (("tool",), {}, True),
        (("tool",), {"other_grippers_closed": {}}, True),
        (("tool",), {"other_gripper_closed": False}, False),
    ],
)
def test_reset_qualified_execute_schema_requires_explicit_other_arm_gripper_commands(
    rig, arm_names, overrides, accepted
):
    from dataclasses import replace

    from alphaapollo.domains.robotics.tools.grasp import EXECUTE_GRASP, grasp_spec
    from alphaapollo.tool_execution.tools.base import ToolError
    from alphaapollo.tool_execution.tools.registry import ToolCatalog

    geometry = replace(rig.episode.geometry, arm_names=arm_names)
    spec = grasp_spec(EXECUTE_GRASP, geometry)
    from alphaapollo.domains.robotics.tools._shared import thaw_json

    assert spec.to_openai_tool()["function"]["parameters"] == thaw_json(spec.parameters)
    if len(arm_names) == 2:
        scalar = spec.parameters["properties"]["other_gripper_closed"]
        assert "Legacy" not in scalar["description"]
        assert "False commands its gripper open" in scalar["description"]
    selected = {"candidate_id": "current-candidate", **overrides}
    response = ToolCatalog((spec,)).resolve(
        ToolRequest(call_id="contract", tool_id="execute_grasp", arguments=selected)
    )
    assert (not isinstance(response, ToolError)) is accepted
    assert "oneOf" not in EXECUTE_GRASP.parameters
    assert not rig.motion.calls
    assert rig.episode.step == 0


def test_handler_keeps_both_gripper_override_forms_but_dual_arm_catalog_exposes_scalar(rig):
    from alphaapollo.domains.robotics.tools.grasp import EXECUTE_GRASP, grasp_spec
    from alphaapollo.tool_execution.tools.base import ToolError
    from alphaapollo.tool_execution.tools.registry import ToolCatalog

    spec = grasp_spec(EXECUTE_GRASP, rig.episode.geometry)
    public = spec.to_openai_tool()["function"]["parameters"]
    from alphaapollo.domains.robotics.tools._shared import thaw_json

    assert public == thaw_json(spec.parameters)
    for overrides in ({"other_gripper_closed": False}, {"other_grippers_closed": {"left": False}}):
        args = {"target": target(rig.episode.step, rigid=False), **overrides}
        request = ToolRequest(call_id="corrected", tool_id="execute_grasp", arguments=args)
        resolved = ToolCatalog((spec,)).resolve(request)
        assert isinstance(resolved, ToolError) is ("other_grippers_closed" in overrides)
        # The underlying handler retains its existing transport compatibility.
        result = call(rig, "execute_grasp", args)
        assert result["simulator_steps_executed"] == 15
        assert all(
            c.arguments["other_grippers_closed"] == {"left": False} for c in rig.motion.calls
        )


@pytest.mark.parametrize(
    "condition, hint",
    [
        ("missing", "Supply either a fresh target or a current candidate_id"),
        ("both", "Remove one and retry"),
        ("unknown", "Choose an ID from the latest grasp plan"),
        ("stale", "Measure a fresh target"),
    ],
)
def test_selection_failure_gives_public_recovery_before_motion(rig, condition, hint):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    candidate = plan(rig)[0]["candidate_id"]
    args = {"other_gripper_closed": False}
    if condition != "missing":
        args["candidate_id"] = "private-unknown-id" if condition == "unknown" else candidate
    if condition == "both":
        args["target"] = target(rig.episode.step)
    if condition == "stale":
        rig.episode.step += 1
    request = ToolRequest(call_id="selection", tool_id="execute_grasp", arguments=args)
    reply = rig.execute(request, ExecutionContext(session_id="selection"))
    public = agent_tool_response_payload(reply, request=request)
    assert public["isError"] and public["simulator_steps_executed"] == 0
    assert hint in public["error"]
    assert "private-unknown-id" not in json.dumps(public)
    assert not rig.motion.calls
    # The proposed recovery also works when grasp_plan is not granted.
    repaired = call(
        rig, "execute_grasp", {"target": target(rig.episode.step), "other_gripper_closed": False}
    )
    assert repaired["simulator_steps_executed"] > 0


@pytest.mark.parametrize("code", ["private-error", {"private": "text"}])
def test_unknown_selection_errors_remain_private(code):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    response = ToolResponse(
        call_id="private",
        tool_id="execute_grasp",
        exit_code=1,
        stdout=json.dumps({"selection_error": code, "error": "private details"}),
    )
    assert agent_tool_response_payload(response)["error"] == "robotics tool failed"


def test_stage_receipt_separates_command_measurement_and_outcome(rig):
    rig.episode.report_pose = False
    result = execute(rig, plan(rig))
    assert result["attempts"] == 1 and rig.episode.step == 15
    assert result["stop_reason"] == "retention_unverified"
    assert result["execution_status"] == "completed"
    assert result["grasp_outcome"]["state"] == "uncertain"
    assert result["grasp_outcome"]["held_evidence_available"] is False
    assert result["grasp_outcome"]["closure_obstructed"] is None
    close = result["stages"][3]
    assert close["requested_gripper_closed"] is True
    assert close["measured_after"]["jaw_opening_m"] == 0.0
    assert close["measured_after"]["episode_steps_used"] == 12
    assert result["stages"][4]["measured_lift_m"] is None


def test_measured_lift_uses_rotated_control_point_not_requested_target(rig):
    original = rig.episode.observe

    def observe():
        observation = original()
        for arm in observation.arms.values():
            arm.end_effector_position_m = (0.0, 0.0, rig.episode.step * 0.001)
            arm.end_effector_quaternion_xyzw = (0, 0, 0, 1)
        return observation

    rig.episode.observe = observe
    result = execute(rig, plan(rig))
    lift = result["stages"][4]
    assert result["attempts"] == 1 and rig.episode.step == 15
    assert result["stop_reason"] == lift["grasp_evidence"] == "retention_unverified"
    assert not lift["verification_lift_satisfied"]
    assert rig.motion.calls[-1].arguments["hold_gripper_closed"]
    assert lift["measured_lift_m"] == pytest.approx(0.003)
    assert lift["requested_lift_m"] == rig.episode.geometry.test_lift_m
    assert result["grasp_outcome"]["state"] == "uncertain"


def test_cancel_before_verification_lift_spends_no_extra_steps(rig):
    candidates = plan(rig)
    rig.cancelled = lambda: rig.episode.step >= 12
    result = execute(rig, candidates)
    assert result["stop_reason"] == "cancelled"
    assert result["execution_status"] == "interrupted"
    assert result["grasp_outcome"]["state"] == "uncertain"
    assert result["simulator_steps_executed"] == 12
    assert [s["stage"] for s in result["stages"]] == ["open", "approach", "descend", "close"]


def test_partial_retry_does_not_reuse_empty_outcome(rig):
    result = execute(rig, plan(rig), cap=17)
    assert result["stop_reason"] == "step_limit"
    assert result["grasp_outcome"]["state"] == "uncertain"


def test_public_grasp_projection_keeps_stage_measurements(rig):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    candidates = plan(rig, rigid=False)
    request = ToolRequest(
        call_id="public",
        tool_id="execute_grasp",
        arguments={
            "candidate_id": candidates[0]["candidate_id"],
            "other_gripper_closed": False,
        },
    )
    reply = rig.execute(request, ExecutionContext(session_id="public", max_steps=15))
    public = agent_tool_response_payload(reply, request=request)["result"]
    assert isinstance(public, dict)
    assert public["grasp_outcome"]["state"] == "uncertain"
    assert public["stages"][3]["requested_gripper_closed"] is True
    assert public["stages"][3]["measured_after"]["jaw_opening_m"] == 0.0


def test_expired_shared_deadline_cannot_start_lift(rig, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("alphaapollo.domains.robotics.tools.grasp.time.monotonic", lambda: clock[0])
    original = rig.motion.execute

    def execute(request, context, **options):
        response = original(request, context, **options)
        if rig.episode.step >= 12:
            clock[0] = 2.0
        return response

    rig.motion.execute = execute
    response = rig.execute(
        ToolRequest(
            call_id="timeout",
            tool_id="execute_grasp",
            arguments={
                "target": target(0),
                "other_gripper_closed": False,
            },
        ),
        ExecutionContext(session_id="timeout", max_steps=100, timeout_s=1.0),
    )
    result = json.loads(response.stdout)
    assert result["stop_reason"] == "timeout"
    assert result["simulator_steps_executed"] == 12
    assert len(rig.motion.calls) == 4


@pytest.mark.parametrize("gap", [float("nan"), float("inf"), -0.1, True])
def test_nonmetric_or_nonfinite_aperture_cannot_prove_empty(rig, gap):
    rig.episode.jaw_openings_m = lambda: {"right": gap}
    result = execute(rig, plan(rig))
    assert result["grasp_outcome"]["state"] == "uncertain"
    assert result["attempts"] == 1


def test_changed_depth_observation_during_empty_check_stays_uncertain(rig):
    original = rig.episode.back_project

    def stale(**kwargs):
        point = original(**kwargs)
        if rig.episode.step:
            point.observation_timestamp = "previous-observation"
        return point

    rig.episode.back_project = stale
    result = execute(rig, plan(rig))
    assert result["grasp_outcome"]["state"] == "uncertain"
    assert result["attempts"] == 1


def test_empty_state_requires_acknowledged_measured_verification_lift(rig):
    original = rig.episode.observe

    def observe():
        observation = original()
        for arm in observation.arms.values():
            arm.end_effector_position_m = (
                0.0,
                0.0,
                0.8 + (rig.episode.geometry.test_lift_m if rig.episode.step >= 15 else 0.0),
            )
            arm.end_effector_quaternion_xyzw = (0, 0, 0, 1)
        return observation

    rig.episode.observe = observe
    candidates = plan(rig)
    result = call(
        rig,
        "execute_grasp",
        {
            "candidate_id": candidates[0]["candidate_id"],
            "other_gripper_closed": False,
            "retry_empty": False,
        },
        cap=15,
    )
    assert result["grasp_outcome"]["state"] == "empty"
    assert result["stages"][-1]["verification_lift_satisfied"] is True
