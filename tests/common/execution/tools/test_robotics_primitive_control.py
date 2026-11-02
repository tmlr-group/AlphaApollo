"""Closed-loop manipulation contracts, including policy/primitive handoffs."""

import json
import math
from dataclasses import replace

import pytest

from alphaapollo.common.execution.robotics import RobotAction
from alphaapollo.common.execution.robotics.schemas import RobotActionCapabilities
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics import (
    PRIMITIVE_ACTION_LAYOUT,
    PrimitiveTools,
    RoboticsToolExecutor,
    build_robotics_tool_executors,
)
from alphaapollo.common.execution.tools.robotics.control_arm import EEF_POSE_WORLD_ACTION
from tests.common.execution.tools.test_robotics_semantic import _episode, _ServoBackend


class NativeServo(_ServoBackend):
    def action_capabilities(self):
        return RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT)


def invoke(tool, name, **arguments):
    response = tool.execute(
        ToolRequest(call_id="test", tool_id=name, arguments=arguments),
        ExecutionContext(session_id="test"),
    )
    return response, json.loads(response.stdout)


@pytest.mark.parametrize(
    "name,args",
    [
        ("move_to", {"x": 0.1, "y": 0, "z": 0.8}),
        ("retreat", {}),
        ("rotate_wrist", {"delta_yaw_rad": 0.6}),
    ],
)
def test_motion_preserves_policy_gripper_command(name, args):
    backend = NativeServo()
    episode = _episode(backend)
    tool = PrimitiveTools(episode)
    # A policy step bypasses PrimitiveTools, but still belongs to this episode.
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [1]}))
    response, payload = invoke(tool, name, **args)
    assert response.exit_code == 0
    assert payload["reached"]
    assert payload["stop_reason"] == "target_reached"
    assert all(action[-1] == 1 for action in backend.calls)
    assert payload["episode_steps_used"] == len(backend.calls)


def test_unknown_gripper_is_not_inferred_from_measured_width():
    backend = NativeServo(gripper_closed=True)
    tool = PrimitiveTools(_episode(backend))
    response, payload = invoke(tool, "retreat")
    assert response.exit_code != 0
    assert "gripper command is unknown" in payload["error"]
    assert backend.calls == []
    invoke(tool, "set_gripper", open=False, steps=1)
    response, payload = invoke(tool, "retreat")
    assert response.exit_code == 0 and payload["reached"]
    assert backend.gripper_closed


def test_unknown_action_invalidates_old_gripper_command():
    episode = _episode(NativeServo())
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [1]}))
    assert episode.gripper_command() is True
    episode.execute(RobotAction(kind="other", arguments={"values": [0] * 6 + [-1]}))
    assert episode.gripper_command() is None


def test_stalled_move_stops_before_spending_the_full_budget():
    class Blocked(NativeServo):
        def execute(self, action):
            transition = super().execute(action)
            self.pos[:] = [0, 0, 0.8]
            return transition

    backend = Blocked()
    response, payload = invoke(
        PrimitiveTools(_episode(backend)),
        "move_to",
        x=0.2,
        y=0,
        z=0.8,
        hold_gripper_closed=True,
        max_steps=100,
    )
    assert response.exit_code == 0
    assert not payload["reached"]
    assert payload["stop_reason"] == "stalled"
    assert payload["simulator_steps_executed"] == 20


def test_rotation_corrects_position_drift_and_reports_hold_error():
    class Drifting(NativeServo):
        def execute(self, action):
            transition = super().execute(action)
            if abs(action.arguments["values"][5]) > 0.01:
                self.pos[0] += 0.015
            return transition

    backend = Drifting()
    response, payload = invoke(
        PrimitiveTools(_episode(backend)),
        "rotate_wrist",
        delta_yaw_rad=0.6,
        hold_gripper_closed=True,
    )
    assert response.exit_code == 0 and payload["reached"]
    assert any(action[0] < 0 for action in backend.calls)
    # The final position recovered, but the transient hold violation must stay visible.
    assert not payload["position_hold_satisfied"]
    assert payload["max_position_drift_m"] >= 0.015
    assert payload["position_error_m"] <= 0.01
    assert payload["orientation_error_rad"] <= 0.02


def test_translation_corrects_orientation_drift():
    class Drifting(NativeServo):
        def execute(self, action):
            transition = super().execute(action)
            if abs(action.arguments["values"][0]) > 0.01:
                self.yaw += 0.04
            return transition

    backend = Drifting()
    response, payload = invoke(
        PrimitiveTools(_episode(backend)), "move_to", x=0.12, y=0, z=0.8, hold_gripper_closed=True
    )
    assert response.exit_code == 0 and payload["reached"]
    assert any(action[5] < 0 for action in backend.calls)
    assert abs(backend.yaw) <= 0.02


class SemanticServo(NativeServo):
    def action_capabilities(self):
        return RobotActionCapabilities(semantic_actions=frozenset({EEF_POSE_WORLD_ACTION}))

    def execute(self, action):
        assert action.kind == "eef_pose"
        args = action.arguments
        delta = [args["position"][i] - self.pos[i] for i in range(3)]
        assert math.sqrt(sum(d * d for d in delta)) <= 0.03 + 1e-9
        yaw = 2 * math.atan2(args["quaternion_xyzw"][2], args["quaternion_xyzw"][3])
        assert abs(yaw - self.yaw) <= 0.125 + 1e-9
        return super().execute(
            RobotAction(
                kind="continuous",
                arguments={
                    "values": [d / 0.05 for d in delta]
                    + [0, 0, (yaw - self.yaw) / 0.5, 1 if args["gripper_closed"] else -1]
                },
            )
        )


@pytest.mark.parametrize("backend_cls", [NativeServo, SemanticServo])
@pytest.mark.parametrize("prior_closed", [True, False, None])
def test_at_target_move_confirms_explicit_grip_before_reporting_it(backend_cls, prior_closed):
    backend = backend_cls()
    episode = _episode(backend)
    tool = PrimitiveTools(episode)
    if prior_closed is not None:
        invoke(tool, "set_gripper", open=not prior_closed, steps=1)
    before = len(backend.calls)
    x, y, z = backend.pos
    response, result = invoke(tool, "move_to", x=x, y=y, z=z, hold_gripper_closed=False)
    assert response.exit_code == 0 and result["reached"]
    assert result["gripper"] == "open"
    expected_steps = 0 if prior_closed is False else 1
    assert result["simulator_steps_executed"] == len(backend.calls) - before == expected_steps
    assert episode.gripper_command() is False
    response, result = invoke(tool, "retreat", distance_m=0.06)
    assert response.exit_code == 0 and result["reached"]
    assert backend.calls[-1][-1] == -1


def test_semantic_backend_uses_bounded_targets_and_passes_capability_gate():
    backend = SemanticServo()
    episode = _episode(backend)
    tool = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode, tool_ids=("set_gripper", "move_to", "rotate_wrist")
        ),
        enforce_action_capabilities=True,
    )
    response, payload = invoke(tool, "set_gripper", open=False, steps=2)
    assert response.exit_code == 0
    assert payload["stop_reason"] == "command_completed"
    for name, args in [
        ("move_to", {"x": 0.12, "y": 0.1, "z": 0.9}),
        ("rotate_wrist", {"delta_yaw_rad": 0.6}),
    ]:
        response, payload = invoke(tool, name, **args)
        assert response.exit_code == 0 and payload["reached"]
    assert backend.gripper_closed


def test_step_limit_is_not_reported_as_reached():
    _, payload = invoke(
        PrimitiveTools(_episode(NativeServo())),
        "move_to",
        x=1,
        y=0,
        z=0.8,
        hold_gripper_closed=False,
        max_steps=2,
    )
    assert payload["stop_reason"] == "step_limit"
    assert not payload["reached"]
    assert payload["simulator_steps_executed"] == 2


def test_primitive_feedback_survives_model_projection():
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    response, payload = invoke(
        PrimitiveTools(_episode(NativeServo())),
        "rotate_wrist",
        delta_yaw_rad=0.6,
        hold_gripper_closed=False,
    )
    assert agent_tool_response_payload(response)["result"] == payload


@pytest.mark.parametrize(
    "name,args",
    [
        ("move_to", {"x": 0.1, "y": 0, "z": 0.8, "tolerance_m": 0}),
        ("set_gripper", {"open": "false"}),
        ("retreat", {"distance_m": -0.1}),
        ("rotate_wrist", {"delta_yaw_rad": 1, "max_steps": 1000}),
    ],
)
def test_invalid_arguments_fail_before_any_native_action(name, args):
    backend = NativeServo()
    response, payload = invoke(PrimitiveTools(_episode(backend)), name, **args)
    assert response.exit_code != 0
    assert payload["simulator_steps_executed"] == 0
    assert not backend.calls


def test_terminal_transition_stops_without_spending_remaining_budget():
    class Terminal(NativeServo):
        def status(self):
            return replace(
                super().status(),
                terminated=bool(self.calls),
                success=False if self.calls else None,
                termination_reason="fixture_stop" if self.calls else None,
            )

        def execute(self, action):
            return replace(
                super().execute(action),
                terminated=True,
                success=False,
                termination_reason="fixture_stop",
            )

    backend = Terminal()
    response, payload = invoke(
        PrimitiveTools(_episode(backend)), "move_to", x=1, y=0, z=0.8, hold_gripper_closed=True
    )
    assert response.exit_code == 0
    assert payload["stop_reason"] == "episode_terminal"
    assert payload["simulator_steps_executed"] == len(backend.calls) == 1
    assert not payload["reached"]


@pytest.mark.parametrize("value,expected", [(0, False), (0.5, True), (1, True)])
def test_mobile_policy_gripper_threshold_is_not_the_libero_threshold(value, expected):
    components = list(PRIMITIVE_ACTION_LAYOUT.components)
    components[-1] = replace(
        components[-1], representation="binary_close_01", unit="binary", value_range=(0, 1)
    )

    class MobileGrip(NativeServo):
        def action_capabilities(self):
            return RobotActionCapabilities(
                native_layout=replace(PRIMITIVE_ACTION_LAYOUT, components=tuple(components))
            )

    episode = _episode(MobileGrip())
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [value]}))
    assert episode.gripper_command() is expected


@pytest.mark.parametrize(
    "name,commands,expected",
    [
        ("open_to_closed", [-1, 1, -1], 2),
        ("closed_to_open", [1, -1, 1], 2),
        ("open_to_closed", [1, 1, 1], 3),
        ("open_to_closed", [-1, 0, 1], 3),
    ],
)
def test_vla_handoff_uses_confirmed_command_edges(name, commands, expected):
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload
    from alphaapollo.common.execution.tools.robotics import VLAResult

    class Policy:
        action_layout = PRIMITIVE_ACTION_LAYOUT

        def predict(self, request):
            assert request.instruction == "lift the bowl"
            return VLAResult(
                actions=tuple(
                    RobotAction(kind="continuous", arguments={"values": [0] * 6 + [g]})
                    for g in commands
                ),
                provider="fixture",
                model="fixture",
            )

        def close(self):
            pass

    backend = NativeServo()
    tool = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=_episode(backend), tool_ids=["vla_act"], vla_provider=Policy()
        ),
        enforce_action_capabilities=True,
    )
    response, result = invoke(
        tool, "vla_act", instruction="lift the bowl", max_actions=3, stop_on_gripper_change=name
    )
    assert response.exit_code == 0
    assert [a[-1] for a in backend.calls] == commands[:expected]
    assert result["actions_executed"] == result["simulator_steps_executed"] == expected
    reason = name if expected < 3 else "action_limit"
    assert (
        result["stop_reason"]
        == agent_tool_response_payload(response)["result"]["stop_reason"]
        == reason
    )
