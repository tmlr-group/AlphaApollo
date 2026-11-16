"""Real Env/tool/adapter with labelled fake RPC; no native physics qualification."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.backends.robodojo.motion_policy import (
    capture_reset_reference,
    reset_return_checks,
    reset_return_routes,
)
from alphaapollo.domains.robotics.runtime.motion_intent import MotionIntentError
from alphaapollo.domains.robotics.runtime.pose import rotation_error
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools.act import ACT_SPEC
from alphaapollo.domains.robotics.tools.primitives import PrimitiveTools
from alphaapollo.tool_execution.environments.base import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ExecutionContext, ToolCatalog, ToolRequest
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_robotics_act_typed_grippers import NumericRPC


class PublicGeometryRPC(NumericRPC):
    def request(self, op, **arguments):
        reply = super().request(op, **arguments)
        if op == "teacher_observation":
            reply["camera_calibration"] = {"fixed_camera": {}}
            reply["metric_depth_cameras"] = ["fixed_camera"]
        return reply


def create(tmp_path, *, native_cap=40):
    rpc = PublicGeometryRPC()
    store = ArtifactStore(tmp_path / "artifacts")
    backend = RoboDojoBackend(client=rpc, artifact_store=store)
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("CPU-fake", 3, 7)
    )
    tools = RoboticsToolExecutor(
        build_robotics_tool_executors(episode=episode, tool_ids=("act",), act_motion_policies=True),
        enforce_action_capabilities=True,
    )
    env = RobotEnvironment(
        episode=episode,
        instruction=task().instruction,
        task_id=task().task_id,
        benchmark=task().benchmark,
        tool_bridge=ExecutorToolBridge(tools, allowed_tool_ids=("act",), max_tool_calls=30),
        catalog=ToolCatalog((ACT_SPEC,)),
        finish_tool_id=None,
        max_turns=30,
        max_episode_steps=native_cap,
        act_motion_policies=True,
        load_artifact=store.get,
    )
    env.init(
        EnvironmentContext(
            session_id="CPU-fake",
            actor="CPU-operator",
            task_id=task().task_id,
            user_prompt=task().instruction,
            seed=7,
        )
    )
    return SimpleNamespace(rpc=rpc, backend=backend, episode=episode, env=env)


def invoke(fixture, **arguments):
    args = dict(
        arm="left",
        frame="environment_origin",
        control_point="eef_link",
        max_steps=12,
        profile="precise",
    )
    if "recover" not in arguments:
        args.update(
            waypoints=[{"mode": "relative", "offset_m": [0, 0, 0]}],
            gripper_commands={
                "left": {"mode": "opening_fraction", "opening_fraction": 0.99867},
                "right": {"mode": "opening_fraction", "opening_fraction": 1.0},
            },
        )
    args.update(arguments)
    before = fixture.episode.status().episode_steps_used
    transition = fixture.env.step(
        {
            "tool_calls": [
                {
                    "id": "CPU-fake",
                    "type": "function",
                    "function": {"name": "act", "arguments": json.dumps(args)},
                }
            ]
        },
        allowed_tool_ids=frozenset({"act"}),
    )
    result = json.loads(transition.observation)["tool"]["result"]
    delta = fixture.episode.status().episode_steps_used - before
    assert result.get("simulator_steps_executed") == delta
    assert "must not leak" not in json.dumps(result)
    return result, delta, transition


def move(fixture, arm="left", offset=0.01, **arguments):
    return invoke(
        fixture,
        arm=arm,
        waypoints=[{"mode": "relative", "offset_m": [offset, 0, 0]}],
        **arguments,
    )


@pytest.mark.parametrize("policy", [False, True])
@pytest.mark.parametrize("budget", [8, 8.0, 8.5], ids=["integer", "integral-float", "fractional"])
def test_act_step_budget_accepts_integral_values_only(tmp_path, policy, budget):
    f = create(tmp_path)
    try:
        tool = build_robotics_tool_executors(
            episode=f.episode, tool_ids=("act",), act_motion_policies=policy
        )["act"]
        args = dict(
            arm="left",
            frame="environment_origin",
            control_point="eef_link",
            gripper_commands={
                arm: {"mode": "opening_fraction", "opening_fraction": 1.0}
                for arm in ("left", "right")
            },
            waypoints=[{"mode": "relative", "offset_m": [0.03, 0, 0]}],
            max_steps=budget,
        )
        if policy:
            args["profile"] = "precise"
        before = f.episode.status().episode_steps_used
        response = tool.execute(
            ToolRequest(call_id="budget", tool_id="act", arguments=args),
            ExecutionContext(session_id="budget"),
        )
        result = json.loads(response.stdout)
        steps = f.episode.status().episode_steps_used - before
        if budget == 8.5:
            assert response.exit_code and steps == 0
            assert result["stop_reason"] == "invalid_arguments"
        else:
            assert response.exit_code == 0, result
            assert result["reached"] and steps == result["simulator_steps_executed"]
            assert steps == (3 if policy else 1)
    finally:
        f.env.close()


def test_backend_captures_only_reset_zero_public_pose_and_exposes_real_schema(tmp_path):
    f = create(tmp_path)
    try:
        declaration = f.episode.motion_declaration()
        spec = next(s for s in f.env._catalog.list_specs() if s.tool_id == "act")
        properties = spec.parameters["properties"]
        assert set(properties["profile"]["enum"]) == {"free", "approach", "precise"}
        assert set(properties["until"]["enum"]) == {"reached", "max_steps"}
        assert "home" in properties["recover"]["enum"]
        assert "not a configured or globally safe home" in properties["recover"]["description"]
        assert set(declaration.contract.profiles) == {"free", "approach", "precise"}
        assert declaration.contract.until_kinds == {"reached", "max_steps"}
        assert declaration.contract.homes == {}
        assert len(declaration.scoped_home_routes) == 2
        assert {next(iter(r.waypoints[0])) for r in declaration.scoped_home_routes} == {
            "left",
            "right",
        }
        for route in declaration.scoped_home_routes:
            assert route.frame == "environment_origin" and route.control_point == "eef_link"
            assert (
                "reset" in route.semantics
                and "not a configured or globally safe home" in route.semantics
            )
        reference = f.backend._motion_reset_reference
        move(f)
        assert f.backend._motion_reset_reference is reference
        assert f.episode.motion_declaration().scoped_home_routes == declaration.scoped_home_routes
        with pytest.raises(TypeError):
            reference.poses["left"] = reference.poses["right"]
    finally:
        f.env.close()


@pytest.mark.parametrize(
    "profile,legacy", [("free", "standard"), ("approach", "precision"), ("precise", "precision")]
)
def test_declared_target_caps_equal_actual_existing_primitive_caps(tmp_path, profile, legacy):
    f = create(tmp_path / "legacy")
    g = create(tmp_path / "policy")
    try:
        initial = np.asarray(f.episode.observe().arms["left"].end_effector_position_m)
        q = [0, 0, math.sin(0.4), math.cos(0.4)]
        response = PrimitiveTools(f.episode, grounded=True).execute(
            ToolRequest(
                call_id="legacy",
                tool_id="move_to",
                arguments={
                    "arm": "left",
                    "mode": "relative",
                    "x": 0.2,
                    "y": 0,
                    "z": 0,
                    "profile": legacy,
                    "max_steps": 1,
                    "quaternion_xyzw": q,
                    "hold_gripper_closed": False,
                    "other_gripper_closed": False,
                },
            ),
            ExecutionContext(session_id="CPU-legacy"),
        )
        assert response.exit_code == 0
        result, delta, _ = invoke(
            g,
            profile=profile,
            max_steps=1,
            waypoints=[
                {
                    "mode": "relative",
                    "offset_m": [0.2, 0, 0],
                    "quaternion_xyzw": q,
                }
            ],
        )
        assert delta == 1 and not result["reached"]
        old = next(
            value["targets"]["left"] for op, value in f.rpc.calls if op == "eef_joint_target"
        )
        new = next(
            value["targets"]["left"]
            for op, value in g.rpc.calls
            if op == "eef_joint_target_numeric"
        )
        limits = g.episode.motion_declaration().contract.profiles[profile]
        assert np.asarray(old["position"]) - initial == pytest.approx(
            np.asarray(new["position"]) - initial
        )
        assert np.linalg.norm(np.asarray(new["position"]) - initial) == pytest.approx(
            limits.translation_step_m
        )
        assert old["quaternion_wxyz"] == pytest.approx(new["quaternion_wxyz"])
        assert np.linalg.norm(
            rotation_error([0, 0, 0, 1], np.asarray(new["quaternion_wxyz"])[[1, 2, 3, 0]].tolist())
        ) == pytest.approx(limits.rotation_step_rad)
    finally:
        f.env.close()
        g.env.close()


def test_max_steps_consumes_original_environment_remaining_grant_even_if_reached(tmp_path):
    f = create(tmp_path, native_cap=5)
    try:
        _, first, _ = invoke(f)
        assert first == 1
        result, delta, transition = invoke(f, profile="free", until="max_steps", max_steps=20)
        assert delta == 4 and transition.done
        assert result["reached"] and result["criterion_satisfied"]
        assert result["stop_reason"] == "step_limit" and f.episode.status().episode_steps_used == 5
    finally:
        f.env.close()


@pytest.mark.parametrize("arm", ["left", "right"])
def test_scoped_home_returns_selected_arm_to_reset_pose_holding_current_raw(tmp_path, arm):
    f = create(tmp_path)
    try:
        initial = f.episode.observe().arms[arm].end_effector_position_m
        result, delta, _ = invoke(f, recover="home", arm=arm)
        assert delta == 0 and result["code"] == "gripper_command_unknown"
        move(f, arm=arm)
        result, delta, _ = invoke(f, recover="home", arm=arm)
        assert delta == 1 and result["reached"] and result["criterion_satisfied"]
        assert f.episode.observe().arms[arm].end_effector_position_m == pytest.approx(initial)
        assert f.episode.native_gripper_commands() == {"left": 0.99867, "right": 1.0}
        assert "reset" in result["motion_policy"]["recovery_semantics"]
        assert set(result["motion_policy"]["verified_recovery_checks"]) == {
            "same_reset_generation",
            "bounded_reset_return",
            "other_effectors_at_reset",
        }
        result, delta, _ = invoke(f, recover="home", arm=arm)
        assert delta == 0 and result["reached"]
    finally:
        f.env.close()


def test_outside_reset_home_domain_refuses_zero_but_does_not_gate_previous(tmp_path):
    f = create(tmp_path)
    try:
        initial = f.episode.observe().arms["left"].end_effector_position_m
        move(f, offset=0.06, profile="free")
        result, delta, _ = invoke(f, recover="home")
        assert delta == 0 and result["code"] == "recovery_check_failed"
        result, delta, _ = invoke(f, recover="previous", profile="free")
        assert delta > 0 and result["reached"]
        assert f.episode.observe().arms["left"].end_effector_position_m == pytest.approx(initial)
    finally:
        f.env.close()


def test_other_arm_displaced_and_undeclared_control_point_home_refuse_zero(tmp_path):
    f = create(tmp_path)
    try:
        move(f, arm="right")
        result, delta, _ = invoke(f, recover="home", arm="left")
        assert delta == 0 and result["code"] == "recovery_check_failed"
        result, delta, _ = invoke(
            f, recover="home", arm="right", control_point="grasp_control_point"
        )
        assert delta == 0 and result["code"] == "unsupported_home"
        before = f.episode.status().episode_steps_used
        calls_before = len(f.rpc.calls)
        args = {
            "arm": "left",
            "frame": "environment_origin",
            "control_point": "eef_link",
            "profile": "free",
            "until": "gripper_done",
            "max_steps": 1,
            "waypoints": [{"mode": "relative", "offset_m": [0, 0, 0]}],
        }
        transition = f.env.step(
            {
                "tool_calls": [
                    {
                        "id": "unsupported",
                        "type": "function",
                        "function": {"name": "act", "arguments": json.dumps(args)},
                    }
                ]
            },
            allowed_tool_ids=frozenset({"act"}),
        )
        tool = json.loads(transition.observation)["tool"]
        assert tool["isError"] and "bad arguments" in tool["error"]
        assert "result" not in tool
        assert f.episode.status().episode_steps_used == before and len(f.rpc.calls) == calls_before
    finally:
        f.env.close()


def test_reset_scope_unknown_measurement_and_declaration_bindings_fail_honestly(tmp_path):
    f = create(tmp_path)
    try:
        reference = f.backend._motion_reset_reference
        route = reset_return_routes(reference)[0]
        observation = f.episode.observe()
        unavailable = SimpleNamespace(arms={})
        evidence = reset_return_checks(
            reference,
            generation=reference.generation,
            route=route,
            observation=unavailable,
            native_step=0,
        )
        assert evidence.checks["bounded_reset_return"] is None
        assert evidence.checks["other_effectors_at_reset"] is None
        stale = reset_return_checks(
            reference, generation="new-reset", route=route, observation=observation, native_step=0
        )
        assert stale.checks["same_reset_generation"] is False
        declaration = f.episode.motion_declaration()
        with pytest.raises(MotionIntentError):
            replace(declaration, scoped_home_routes=(route, route))
        with pytest.raises(MotionIntentError):
            replace(declaration, scoped_home_routes=(replace(route, frame="world"),))
        assert (
            capture_reset_reference(
                f.backend.observe(),
                generation="new",
                geometry=f.backend.grasp_geometry(),
                native_step=1,
            )
            is None
        )
    finally:
        f.env.close()
