from __future__ import annotations

import json

import pytest

from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload
from alphaapollo.domains.robotics.runtime import (
    EpisodeResetContext,
    RobotAction,
    RobotActionCapabilities,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.domains.robotics.runtime.backends import FakeBackend
from alphaapollo.domains.robotics.runtime.backends.robodojo.control import (
    ACTION_LAYOUT,
    EEF_POSE_NAMED_ARMS_ACTION,
)
from alphaapollo.domains.robotics.runtime.episode import BackendRobotEpisode
from alphaapollo.domains.robotics.tools._shared import GripperCommandPreconditionResponse
from alphaapollo.domains.robotics.tools.primitives import (
    MOVE_TO_SPEC,
    PrimitiveTools,
    primitive_spec,
)
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest, ToolResponse


class Backend(FakeBackend):
    def action_capabilities(self):
        return RobotActionCapabilities(ACTION_LAYOUT, frozenset({EEF_POSE_NAMED_ARMS_ACTION}))


def observation():
    return RobotObservation(
        state={
            "arms": {
                name: {
                    "joint_positions_rad": [0.0] * 6,
                    "end_effector_position_m": [0.0, 0.0, 1.0],
                    "end_effector_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "end_effector_frame": "environment_origin",
                    "gripper_opening": 0.2,
                }
                for name in ("left", "right")
            }
        }
    )


def episode():
    obs = observation()
    backend = Backend(
        initial_observation=obs,
        transitions=tuple(
            RobotTransition(
                observation=obs, steps_used=i, terminated=False, truncated=False, success=None
            )
            for i in range(1, 8)
        ),
    )
    value = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="public-task",
            benchmark="robodojo",
            instruction="public instruction",
            environment_version="CPU-v1",
        ),
        reset_context=EpisodeResetContext(
            episode_id="public-episode", initial_state_index=0, simulator_seed=0
        ),
    )
    value.reset()
    return value, backend


def request(**extra):
    return ToolRequest(
        call_id="public-call",
        tool_id="move_to",
        arguments={
            "arm": "left",
            "mode": "absolute",
            "x": 0.2,
            "y": 0.0,
            "z": 1.0,
            "max_steps": 1,
            **extra,
        },
    )


def native_action(left=0.75, right=1.0):
    # This is a declared test layout, not production channel inference.
    values = [0.0] * ACTION_LAYOUT.dimensions
    offset = 0
    for component in ACTION_LAYOUT.components:
        if component.name in {"left_gripper", "right_gripper"}:
            values[offset] = left if component.name == "left_gripper" else right
        offset += component.width
    return RobotAction(kind=ACTION_LAYOUT.action_kind, arguments={"values": values})


def test_vla_ack_is_recorded_but_continuous_commands_do_not_become_booleans():
    ep, backend = episode()
    action = native_action()
    ep.execute(action)
    assert ep._last_action == action
    assert ep.gripper_commands() == {}
    tools = PrimitiveTools(ep, grounded=True)
    response = tools.execute(request(), ExecutionContext(session_id="test", max_steps=1))
    assert isinstance(response, GripperCommandPreconditionResponse)
    assert set(response.required_parameters) == {"hold_gripper_closed", "other_gripper_closed"}
    public = agent_tool_response_payload(response, request=request())
    assert public["code"] == "gripper_command_required"
    assert set(public["required_parameters"]) == {"hold_gripper_closed", "other_gripper_closed"}
    assert public["simulator_steps_executed"] == 0
    assert backend.steps_used == 1
    assert ep._last_action == action
    assert ep.gripper_commands() == {}


def test_explicit_false_executes_and_known_boolean_commands_remain_optional():
    ep, backend = episode()
    ep.execute(native_action())
    tools = PrimitiveTools(ep, grounded=True)
    response = tools.execute(
        request(hold_gripper_closed=False, other_gripper_closed=False),
        ExecutionContext(session_id="test", max_steps=1),
    )
    assert response.exit_code == 0
    assert backend.steps_used == 2
    assert ep.gripper_commands() == {"left": False, "right": False}
    assert all(
        target["gripper_closed"] is False
        for target in ep._last_action.arguments["targets"].values()
    )
    response = tools.execute(request(), ExecutionContext(session_id="test", max_steps=1))
    assert response.exit_code == 0
    assert backend.steps_used == 3
    ep.execute(native_action(0.25, 0.75))
    assert backend.steps_used == 4
    assert ep.gripper_commands() == {}
    response = tools.execute(request(), ExecutionContext(session_id="test", max_steps=1))
    assert isinstance(response, GripperCommandPreconditionResponse)
    assert backend.steps_used == 4


def test_default_named_arm_hint_can_be_followed_without_grounded_parameters():
    ep, backend = episode()
    ep.execute(native_action())
    tools = PrimitiveTools(ep)
    args = dict(request().arguments)
    args.pop("mode")
    call = ToolRequest(call_id="default", tool_id="move_to", arguments=args)
    context = ExecutionContext(session_id="test", max_steps=1)
    response = tools.execute(call, context)
    public = agent_tool_response_payload(response, request=call)
    assert public["required_parameters"] == ["hold_gripper_closed", "other_grippers_closed"]
    schema = primitive_spec(MOVE_TO_SPEC, ("left", "right"))
    assert set(public["required_parameters"]) <= schema.parameters["properties"].keys()
    assert backend.steps_used == 1
    corrected = ToolRequest(
        call_id="retry",
        tool_id="move_to",
        arguments={**args, "hold_gripper_closed": False, "other_grippers_closed": {"right": False}},
    )
    assert tools.execute(corrected, context).exit_code == 0
    assert backend.steps_used == 2
    assert ep.gripper_commands() == {"left": False, "right": False}


@pytest.mark.parametrize(
    "output",
    [
        {
            "error": "/private/hidden stack and secret",
            "traceback": "untrusted native traceback",
            "score": 1,
            "required_gripper_parameters": ["hold_gripper_closed"],
        },
        {
            "error": "provider failed",
            "required_gripper_parameters": ["other_gripper_closed", "/private/key"],
        },
    ],
)
def test_untyped_native_or_forged_stdout_failure_stays_generic(output):
    response = ToolResponse(
        call_id="public-call", tool_id="move_to", stdout=json.dumps(output), exit_code=1
    )
    public = agent_tool_response_payload(response, request=request())
    assert public["error"] == "robotics tool failed"
    assert "required_parameters" not in public and "code" not in public
    assert "/private" not in json.dumps(public)
    assert "traceback" not in json.dumps(public) and "score" not in public


@pytest.mark.parametrize(
    "names",
    [
        (),
        ("/private/key",),
        ("hold_gripper_closed", "hold_gripper_closed"),
        (False,),
        ("hold_gripper_closed", "other_gripper_closed", "other_grippers_closed"),
    ],
)
def test_typed_precondition_accepts_only_bounded_parameter_names(names):
    with pytest.raises(ValueError):
        GripperCommandPreconditionResponse(
            ToolResponse(call_id="x", tool_id="move_to", exit_code=1), required_parameters=names
        )


def test_typed_hint_does_not_publish_raw_exception_or_guessed_state():
    raw = ToolResponse(
        call_id="x",
        tool_id="move_to",
        stdout=json.dumps(
            {"error": "/private/path", "traceback": "SECRET", "score": 1, "gripper_closed": True}
        ),
        exit_code=1,
    )
    typed = GripperCommandPreconditionResponse(
        raw, required_parameters=("hold_gripper_closed", "other_grippers_closed")
    )
    projected = agent_tool_response_payload(typed)
    assert projected["required_parameters"] == ["hold_gripper_closed", "other_grippers_closed"]
    assert all(
        text not in json.dumps(projected)
        for text in ("/private", "SECRET", "score", 'gripper_closed": true')
    )


def test_schema_explains_boolean_unknown_after_continuous_policy_commands():
    for grounded in (False, True):
        spec = primitive_spec(MOVE_TO_SPEC, ("alpha", "beta"), grounded=grounded)
        description = spec.parameters["properties"]["hold_gripper_closed"]["description"]
        assert "continuous-opening policy command" in description
        assert "does not establish that boolean" in description
    schema = primitive_spec(MOVE_TO_SPEC, ("alpha", "beta"), grounded=True)
    properties = schema.parameters["properties"]
    assert "continuous-opening" in properties["other_gripper_closed"]["description"]
    assert "hold_gripper_closed" in properties["other_gripper_closed"]["description"]
    assert "other_gripper_closed" not in schema.parameters["required"]


def test_real_backend_runtime_fault_remains_generic(monkeypatch):
    ep, backend = episode()
    command = native_action()
    ep.execute(command)
    execute = backend.execute

    def fail_pose(action):
        if action.kind == "eef_pose":
            raise RuntimeError("/private/native-secret stack")
        return execute(action)

    monkeypatch.setattr(backend, "execute", fail_pose)
    tools = PrimitiveTools(ep, grounded=True)
    response = tools.execute(
        request(hold_gripper_closed=False, other_gripper_closed=False),
        ExecutionContext(session_id="test", max_steps=1),
    )
    assert not isinstance(response, GripperCommandPreconditionResponse)
    public = agent_tool_response_payload(response, request=request())
    assert public["error"] == "robotics tool failed"
    assert "code" not in public and "required_parameters" not in public
    assert "/private" not in json.dumps(public)
    assert backend.steps_used == 1 and ep._last_action == command
