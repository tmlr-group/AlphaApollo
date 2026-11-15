"""Actual Environment/bridge/controller CPU path; no physical qualification."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotTask,
)
from alphaapollo.domains.robotics.runtime.backends.robodojo.control import Control
from alphaapollo.domains.robotics.runtime.backends.robodojo.grasp_geometry import X5_GRASP_GEOMETRY
from alphaapollo.domains.robotics.runtime.motion_declaration import MotionDeclaration
from alphaapollo.domains.robotics.runtime.motion_intent import (
    ControlPointContract,
    MotionContract,
    SemanticAxes,
)
from alphaapollo.domains.robotics.runtime.pose import local_to_world
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools._shared import thaw_json
from alphaapollo.domains.robotics.tools.act import ACT_SPEC, ActTools
from alphaapollo.domains.robotics.tools.motion_act import MotionIntentActTools, motion_act_spec
from alphaapollo.tool_execution.environments.base import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ToolCatalog
from tests.unit.common.execution.tools.test_robotics_act import call
from tests.unit.common.execution.tools.test_robotics_primitive_control import NativeServo
from tests.unit.common.execution.tools.test_robotics_semantic import _episode


class DeclaredServo(NativeServo):
    def motion_declaration(self):
        geometry = replace(X5_GRASP_GEOMETRY, arm_names=("primary",))
        axes = SemanticAxes((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 0))
        return MotionDeclaration(
            MotionContract("test.motion.v1", ("primary",), {}, frozenset({"reached"})),
            {"eef_link": ControlPointContract("world", "eef_link", (0, 0, 0), axes)},
            "generation-1",
            "test.robot",
            "test.geometry",
            geometry.orientation,
        )


def args(**overrides):
    return {
        "frame": "world",
        "control_point": "eef_link",
        "max_steps": 20,
        "hold_gripper_closed": False,
        "waypoints": [
            {
                "mode": "relative",
                "offset_m": [0.03, 0, 0],
                "orientation": {"kind": "delta_yaw", "delta_yaw_deg": 30},
            }
        ],
        **overrides,
    }


def env_for(backend, *, enabled=True, max_turns=4, cancelled=None):
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask("task", "fake", "move", "test"),
        reset_context=EpisodeResetContext("semantic", 0, 0),
    )
    handlers = build_robotics_tool_executors(
        episode=episode,
        tool_ids=("act",),
        act_motion_intent=enabled,
        act_cancelled=cancelled,
    )
    executor = RoboticsToolExecutor(handlers, enforce_action_capabilities=True)
    environment = RobotEnvironment(
        episode=episode,
        instruction="move",
        task_id="task",
        benchmark="fake",
        tool_bridge=ExecutorToolBridge(executor, allowed_tool_ids=("act",)),
        catalog=ToolCatalog((ACT_SPEC,)),
        finish_tool_id=None,
        max_turns=max_turns,
        max_episode_steps=20,
        act_motion_intent=enabled,
    )
    environment.init(
        EnvironmentContext(session_id="semantic", actor="operator", user_prompt="move")
    )
    return environment


def packet(arguments, identity="semantic-1"):
    return {
        "tool_calls": [
            {
                "id": identity,
                "type": "function",
                "function": {"name": "act", "arguments": json.dumps(arguments)},
            }
        ]
    }


def test_real_environment_bridge_handler_consumes_semantic_orientation():
    backend = DeclaredServo()
    environment = env_for(backend)
    try:
        waypoint = environment.tool_specs()[0].parameters["properties"]["waypoints"]["items"]
        assert "orientation" in waypoint["properties"]
        transition = environment.step(packet(args()))
        receipt = json.loads(transition.observation)["tool"]["result"]
        assert receipt["reached"] and receipt["stop_reason"] == "target_reached"
        assert receipt["motion_intent"]["declaration_id"] == "test.motion.v1"
        assert receipt["simulator_steps_executed"] == len(backend.calls) > 0
        assert environment.execution_evidence["turns"][-1]["structured_turns_after"] == 1
        assert backend.yaw == pytest.approx(0.5235988, abs=0.02)
    finally:
        environment.close()


def test_approach_yaw_check_only_maps_actual_declared_basis_without_actions():
    backend = DeclaredServo()
    response, receipt = call(
        MotionIntentActTools(_episode(backend)),
        **args(
            check_only=True,
            waypoints=[
                {
                    "mode": "relative",
                    "offset_m": [0, 0, 0],
                    "orientation": {"kind": "approach_yaw", "approach": [0, 0, -1], "yaw_deg": 0},
                }
            ],
        ),
    )
    assert response.exit_code == 0 and receipt["stop_reason"] == "check_only"
    q = receipt["requested"][0]["quaternion_xyzw"]
    assert local_to_world((1, 0, 0), q) == pytest.approx((0, 0, -1))
    assert local_to_world((0, 1, 0), q) == pytest.approx((0, 1, 0))
    assert backend.calls == [] and receipt["reachability"] == "unknown"


def test_legacy_default_schema_and_regular_receipt_unchanged():
    backend = DeclaredServo()
    ordinary = env_for(backend, enabled=False)
    try:
        assert (
            "orientation"
            not in ordinary.tool_specs()[0].parameters["properties"]["waypoints"]["items"][
                "properties"
            ]
        )
    finally:
        ordinary.close()
    old = NativeServo()
    new = NativeServo()
    assert call(ActTools(_episode(old)))[1] == call(MotionIntentActTools(_episode(new)))[1]


def test_undeclared_backend_does_not_advertise_or_execute_semantic_input():
    backend = NativeServo()
    episode = _episode(backend)
    assert thaw_json(motion_act_spec(ACT_SPEC, episode).parameters) == thaw_json(
        ACT_SPEC.parameters
    )
    response, receipt = call(MotionIntentActTools(episode), **args())
    assert response.exit_code and receipt["code"] == "invalid_arguments" and backend.calls == []


@pytest.mark.parametrize(
    "field,value", [("profile", "precise"), ("until", "gripper_done"), ("recover", "home")]
)
def test_unwired_policy_is_explicitly_refused_without_action(field, value):
    backend = DeclaredServo()
    response, receipt = call(MotionIntentActTools(_episode(backend)), **args(**{field: value}))
    assert response.exit_code and receipt["code"] == "unsupported_" + field
    assert backend.calls == []


def test_semantic_and_quaternion_conflict_is_refused_before_dispatch():
    backend = DeclaredServo()
    arguments = args()
    arguments["waypoints"][0]["quaternion_xyzw"] = [0, 0, 0, 1]
    response, receipt = call(MotionIntentActTools(_episode(backend)), **arguments)
    assert (
        response.exit_code and receipt["code"] == "conflicting_orientation" and backend.calls == []
    )


def test_semantic_waypoints_resolve_refs_once_using_one_admission_snapshot():
    backend = DeclaredServo()
    snapshots = []

    def resolve(ref, observation):
        assert not backend.calls
        snapshots.append(observation)
        return {"point_m": [0.03, 0, 0.8], "frame": "world"}

    arguments = args()
    arguments["waypoints"] *= 2
    arguments["waypoints"] = [
        {**target, "mode": "reference", "ref_id": str(i)}
        for i, target in enumerate(arguments["waypoints"])
    ]
    response, receipt = call(
        MotionIntentActTools(_episode(backend), ref_resolver=resolve), **arguments
    )
    assert response.exit_code == 0 and receipt["reached"]
    assert len(snapshots) == 2 and snapshots[0] is snapshots[1]


def test_original_deadline_and_preaction_cancel_do_not_dispatch():
    for options in (
        {"episode_deadline_monotonic": 1, "clock": lambda: 2},
        {"cancelled": lambda: True},
    ):
        backend = DeclaredServo()
        response, receipt = call(MotionIntentActTools(_episode(backend), **options), **args())
        assert response.exit_code and receipt["stop_reason"] in {"timeout", "cancelled"}
        assert backend.calls == []


def test_native_grant_and_turn_limit_remain_authoritative():
    backend = DeclaredServo()
    environment = env_for(backend, max_turns=1)
    try:
        denied = environment.step(packet(args()), allowed_tool_ids=frozenset())
        assert backend.calls == [] and denied.metadata["turns_used"] == 1
        environment.step(packet(args(), "after-turn-budget"))
        assert backend.calls == []
    finally:
        environment.close()


def test_actual_backend_provider_declares_target_limits_without_dispatching_motion():
    class Backend(Control):
        _episode_id = "native-episode"

        def observe(self):
            return SimpleNamespace(
                backend_metadata={
                    "environment": {"cameras": {"fixed_camera": {}}},
                    "metric_depth_cameras": ("fixed_camera",),
                }
            )

        def gripper_command_specs(self):
            return ()

        def execute(self, action):
            pytest.fail("declaration must not dispatch motion")

    backend = Backend()
    before = backend.action_capabilities().to_dict()
    declaration = backend.motion_declaration()
    assert declaration.control_points["grasp_control_point"].tool_point_local_m == (
        X5_GRASP_GEOMETRY.tool_point_local_m
    )
    assert set(declaration.contract.profiles) == {"free", "approach", "precise"}
    assert declaration.contract.homes == {} and declaration.scoped_home_routes == ()
    assert declaration.contract.until_kinds == frozenset({"reached", "max_steps"})
    assert backend.action_capabilities().to_dict() == before


def test_declared_control_point_mismatch_is_not_silently_ignored():
    class Mismatch(DeclaredServo):
        def motion_declaration(self):
            declaration = super().motion_declaration()
            point = replace(declaration.control_points["eef_link"], tool_point_local_m=(0.1, 0, 0))
            return replace(declaration, control_points={"eef_link": point})

    backend = Mismatch()
    response, receipt = call(MotionIntentActTools(_episode(backend)), **args())
    assert response.exit_code and receipt["code"] == "unsupported_control_point"
    assert backend.calls == []
