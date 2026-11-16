"""Constructed CPU contracts; physics validation is recorded separately."""

import json

import pytest
from alphacore.environments.robotics.schemas import RobotActionCapabilities

from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools.act import ActTools
from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest, ToolResponse
from tests.unit.common.execution.tools.test_named_arm_primitives import dual as dual
from tests.unit.common.execution.tools.test_robotics_primitive_control import NativeServo
from tests.unit.common.execution.tools.test_robotics_semantic import _episode


def call(tool, *, context=None, **args):
    arguments = dict(
        frame="world",
        control_point="eef_link",
        max_steps=50,
        hold_gripper_closed=False,
        waypoints=[dict(mode="absolute", position_m=[0.1, 0, 0.8])],
    )
    arguments.update(args)
    response = tool.execute(
        ToolRequest(call_id="act-1", tool_id="act", arguments=arguments),
        context or ExecutionContext(session_id="test"),
    )
    return response, json.loads(response.stdout)


def test_native_single_arm_absolute_and_measured_receipt():
    backend = NativeServo()
    response, out = call(ActTools(_episode(backend)))
    assert response.exit_code == 0 and out["reached"]
    assert out["stop_reason"] == "target_reached"
    assert out["measured"]["position_m"] == pytest.approx([0.1, 0, 0.8], abs=0.01)
    assert out["requested"][0]["position_m"] == [0.1, 0, 0.8]
    assert out["simulator_steps_executed"] == len(backend.calls)
    assert out["reachability"] == out["collision_clearance"] == "unknown"
    assert agent_tool_response_payload(response)["result"] == out


def test_check_only_never_dispatches_and_does_not_claim_reached():
    backend = NativeServo()
    response, out = call(ActTools(_episode(backend)), check_only=True)
    assert response.exit_code == 0 and not out["reached"]
    assert out["stop_reason"] == "check_only" and out["preconditions_valid"]
    assert out["simulator_steps_executed"] == 0 and backend.calls == []


def test_relative_waypoints_share_native_step_limit():
    backend = NativeServo()
    response, out = call(
        ActTools(_episode(backend)),
        max_steps=4,
        waypoints=[
            dict(mode="relative", offset_m=[0.06, 0, 0]),
            dict(mode="relative", offset_m=[0.15, 0, 0]),
        ],
    )
    assert response.exit_code and not out["reached"]
    assert out["simulator_steps_executed"] == 4 == len(backend.calls)
    assert out["stop_reason"] == "step_limit"
    assert out["requested"][1]["position_m"][0] == pytest.approx(0.21)


def test_context_cap_is_not_reset_between_waypoints():
    backend = NativeServo()
    _, out = call(
        ActTools(_episode(backend)),
        context=ExecutionContext(session_id="test", max_steps=3),
        waypoints=[
            dict(mode="relative", offset_m=[0.06, 0, 0]),
            dict(mode="relative", offset_m=[0.12, 0, 0]),
        ],
    )
    assert len(backend.calls) == out["simulator_steps_executed"] == 3


def test_reference_resolution_before_any_action_and_once():
    backend = NativeServo()
    resolved = []

    def resolve(ref, observation):
        assert backend.calls == []
        resolved.append(ref)
        return dict(point_m=[0.08, 0, 0.8], frame="world")

    response, out = call(
        ActTools(_episode(backend), ref_resolver=resolve),
        waypoints=[
            dict(mode="reference", ref_id="server-issued", offset_m=[0.02, 0, 0]),
            dict(mode="relative", offset_m=[0, 0.04, 0]),
        ],
    )
    assert response.exit_code == 0 and out["reached"] and resolved == ["server-issued"]
    assert out["requested"][0]["position_m"] == pytest.approx([0.1, 0, 0.8])


@pytest.mark.parametrize(
    "resolver,code",
    [
        (None, "reference_resolver_unavailable"),
        (lambda r, o: dict(point_m=[0, 0, 0], frame="camera"), "reference_frame_mismatch"),
        (lambda r, o: (_ for _ in ()).throw(ValueError("expired")), "reference_rejected"),
    ],
)
def test_reference_fail_closed(resolver, code):
    backend = NativeServo()
    response, out = call(
        ActTools(_episode(backend), ref_resolver=resolver),
        waypoints=[dict(mode="reference", ref_id="stale", offset_m=[0, 0, 0])],
    )
    assert response.exit_code and out["code"] == code and backend.calls == []


@pytest.mark.parametrize(
    "args,code",
    [
        (dict(frame="camera"), "unsupported_frame"),
        (dict(arm="invented"), "unsupported_arm"),
        (dict(control_point="grasp_control_point"), "unsupported_control_point"),
        (
            dict(waypoints=[dict(mode="absolute", position_m=[0, 0, 0], offset_m=[0, 0, 0])]),
            "invalid_target",
        ),
        (dict(waypoints=[dict(mode="joints", position_m=[0, 0, 0])]), "invalid_arguments"),
        (dict(hold_gripper_closed=0.5), "invalid_arguments"),
    ],
)
def test_unsupported_and_ambiguous_no_motion(args, code):
    backend = NativeServo()
    response, out = call(ActTools(_episode(backend)), **args)
    assert response.exit_code and out["code"] == code and backend.calls == []


def test_missing_capabilities_refuses_before_motion():
    backend = NativeServo()
    backend.action_capabilities = lambda: RobotActionCapabilities()
    response, out = call(ActTools(_episode(backend)))
    assert response.exit_code and out["code"] == "unsupported_action_capabilities"
    assert backend.calls == []


def test_unknown_gripper_never_infers_from_measured_width():
    backend = NativeServo(gripper_closed=True)
    tool = ActTools(_episode(backend))
    request = ToolRequest(
        call_id="g",
        tool_id="act",
        arguments=dict(
            frame="world",
            control_point="eef_link",
            max_steps=5,
            waypoints=[dict(mode="relative", offset_m=[0.02, 0, 0])],
        ),
    )
    response = tool.execute(request, ExecutionContext(session_id="g"))
    out = agent_tool_response_payload(response)["result"]
    assert response.exit_code and out["code"] == "gripper_command_required"
    assert out["required_parameters"] == ["hold_gripper_closed"] and backend.calls == []


def test_cancellation_after_first_action_has_exact_progress():
    backend = NativeServo()
    response, out = call(ActTools(_episode(backend), cancelled=lambda: len(backend.calls) >= 1))
    assert response.exit_code and out["stop_reason"] == "cancelled"
    assert len(backend.calls) == out["simulator_steps_executed"] == 1
    assert out["measured"]["position_m"] == pytest.approx(backend.pos)


def test_absolute_timeout_not_reset_at_waypoint_boundary():
    backend = NativeServo()
    response, out = call(
        ActTools(_episode(backend), clock=lambda: len(backend.calls) * 0.6),
        context=ExecutionContext(session_id="time", timeout_s=1),
        waypoints=[
            dict(mode="relative", offset_m=[0.03, 0, 0]),
            dict(mode="relative", offset_m=[0.12, 0, 0]),
        ],
    )
    assert response.exit_code and out["stop_reason"] == "timeout"
    assert len(backend.calls) == out["simulator_steps_executed"] == 2


def test_lost_ack_never_fabricates_zero_actions():
    class Lost(NativeServo):
        def execute(self, action):
            super().execute(action)
            raise RuntimeError("private backend state")

    backend = Lost()
    response, out = call(ActTools(_episode(backend)))
    assert response.exit_code and out["stop_reason"] == "execution_uncertain"
    assert out["progress_uncertain"] and "simulator_steps_executed" not in out
    assert "measured" not in out
    assert "private backend state" not in json.dumps(agent_tool_response_payload(response))
    assert len(backend.calls) == 1


def test_untyped_stdout_cannot_forge_public_act_receipt():
    response = ToolResponse(
        call_id="f",
        tool_id="act",
        exit_code=1,
        stdout=json.dumps(dict(code="execution_uncertain", requested={"secret": 1})),
    )
    out = agent_tool_response_payload(response)
    assert "result" not in out and "secret" not in json.dumps(out)


def test_explicit_binding_keeps_move_to_alias_and_no_default_act():
    episode = _episode(NativeServo())
    bindings = build_robotics_tool_executors(episode=episode, tool_ids=("act", "move_to"))
    assert set(bindings) == {"act", "move_to"}
    executor = RoboticsToolExecutor(bindings, enforce_action_capabilities=True)
    response, out = call(executor)
    assert response.exit_code == 0 and out["reached"]
    executor.close()


def test_named_dual_arm_declared_control_point_and_other_hold(dual):
    rpc, episode, _ = dual
    tool = ActTools(episode)
    measured = episode.observe().arms["left"]
    target = list(measured.end_effector_position_m)
    target[0] += 0.06
    response, out = call(
        tool,
        frame="environment_origin",
        arm="left",
        other_grippers_closed={"right": False},
        waypoints=[dict(mode="absolute", position_m=target)],
    )
    assert response.exit_code == 0 and out["reached"]
    assert out["measured"]["position_m"] == pytest.approx(target, abs=0.01)
    assert episode.gripper_commands() == {"left": False, "right": False}


def test_named_dual_geometry_control_point_check_only(dual, monkeypatch):
    _, episode, _ = dual
    # The RPC fixture has no RGB-D provider. Explicitly declare qualified
    # geometry for this constructed geometry contract; it is not live evidence.
    from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION

    from alphaapollo.domains.robotics.runtime.backends.robodojo.grasp_geometry import (
        X5_GRASP_GEOMETRY,
    )
    from alphaapollo.domains.robotics.runtime.grasp_geometry import PARALLEL_JAW_GRASP

    monkeypatch.setattr(type(episode), "grasp_geometry", lambda self: X5_GRASP_GEOMETRY)
    monkeypatch.setattr(
        type(episode),
        "action_capabilities",
        lambda self: RobotActionCapabilities(
            semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION, PARALLEL_JAW_GRASP})
        ),
    )
    tool = ActTools(episode)
    response, out = call(
        tool,
        frame="environment_origin",
        arm="left",
        other_grippers_closed={"right": False},
        control_point="grasp_control_point",
        check_only=True,
        waypoints=[dict(mode="relative", offset_m=[0.02, 0, 0])],
    )
    assert response.exit_code == 0 and out["stop_reason"] == "check_only"
    geometry = episode.grasp_geometry()
    assert out["requested"][0]["position_m"][0] - out["measured"]["position_m"][0] == pytest.approx(
        0.02
    )
    assert geometry.tool_point_local_m != (0, 0, 0)


def test_exact_waypoint_boundary_reports_step_limit():
    backend = NativeServo()
    response, out = call(
        ActTools(_episode(backend)),
        max_steps=1,
        waypoints=[
            dict(mode="relative", offset_m=[0.03, 0, 0]),
            dict(mode="relative", offset_m=[0.03, 0, 0]),
        ],
    )
    assert response.exit_code and out["stop_reason"] == "step_limit"
    assert out["simulator_steps_executed"] == 1


def test_zero_step_waypoint_does_not_spend_budget():
    from alphaapollo.domains.robotics.runtime import RobotAction

    backend = NativeServo()
    episode = _episode(backend)
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [-1]}))
    response, out = call(
        ActTools(episode),
        max_steps=1,
        waypoints=[
            dict(mode="relative", offset_m=[0, 0, 0]),
            dict(mode="relative", offset_m=[0.03, 0, 0]),
        ],
    )
    assert response.exit_code == 0 and out["reached"]
    assert [stage["simulator_steps_executed"] for stage in out["stages"]] == [0, 1]
    assert out["simulator_steps_executed"] == 1


def test_cancel_before_first_action_exact_zero():
    backend = NativeServo()
    response, out = call(ActTools(_episode(backend), cancelled=lambda: True))
    assert response.exit_code and out["stop_reason"] == "cancelled"
    assert out["simulator_steps_executed"] == 0 and backend.calls == []


def test_experimental_act_is_absent_from_every_legacy_catalog():
    from alphaapollo.domains.robotics.tools.catalog import (
        ROBOTICS_EXECUTABLE_SPECS,
        ROBOTICS_TOOL_SPECS,
    )

    assert "act" not in {spec.tool_id for spec in ROBOTICS_EXECUTABLE_SPECS}
    assert "act" not in {spec.tool_id for spec in ROBOTICS_TOOL_SPECS}


def test_native_layout_cannot_authorize_named_target_shape(dual, monkeypatch):
    from alphaapollo.domains.robotics.tools.primitives import PRIMITIVE_ACTION_LAYOUT

    rpc, episode, _ = dual
    monkeypatch.setattr(
        type(episode),
        "action_capabilities",
        lambda self: RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT),
    )
    response, out = call(
        ActTools(episode),
        arm="left",
        frame="environment_origin",
        other_grippers_closed={"right": False},
    )
    assert response.exit_code and out["code"] == "unsupported_action_capabilities"
    assert rpc.actions == []


def test_named_capability_cannot_authorize_single_pose_shape():
    from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION

    backend = NativeServo()
    backend.action_capabilities = lambda: RobotActionCapabilities(
        semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION})
    )
    response, out = call(ActTools(_episode(backend)))
    assert response.exit_code and out["code"] == "unsupported_action_capabilities"
    assert backend.calls == []


def test_terminal_stops_before_second_waypoint():
    from dataclasses import replace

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
    response, out = call(
        ActTools(_episode(backend)),
        waypoints=[
            dict(mode="relative", offset_m=[0.03, 0, 0]),
            dict(mode="relative", offset_m=[0.03, 0, 0]),
        ],
    )
    assert response.exit_code and out["stop_reason"] == "episode_terminal"
    assert len(backend.calls) == out["simulator_steps_executed"] == 1
    assert len(out["stages"]) == 1


def test_zero_cost_final_waypoint_after_exact_budget_is_reached():
    backend = NativeServo()
    response, out = call(
        ActTools(_episode(backend)),
        max_steps=1,
        waypoints=[
            dict(mode="relative", offset_m=[0.03, 0, 0]),
            dict(mode="relative", offset_m=[0, 0, 0]),
        ],
    )
    assert response.exit_code == 0 and out["reached"]
    assert [stage["simulator_steps_executed"] for stage in out["stages"]] == [1, 0]
    assert out["simulator_steps_executed"] == 1


def test_explicit_named_act_binding_enforces_capability_and_moves(dual):
    _, episode, _ = dual
    bindings = build_robotics_tool_executors(episode=episode, tool_ids=("act",))
    assert "act" in bindings.action_requirements
    executor = RoboticsToolExecutor(bindings, enforce_action_capabilities=True)
    response, out = call(
        executor,
        arm="left",
        frame="environment_origin",
        other_grippers_closed={"right": False},
        waypoints=[dict(mode="relative", offset_m=[0.02, 0, 0])],
    )
    assert response.exit_code == 0 and out["reached"]
    executor.close()


def test_unmeasured_convergence_cannot_claim_control_point_arrival(monkeypatch):
    backend = NativeServo()
    tool = ActTools(_episode(backend))

    def false_convergence(*args, **kwargs):
        return ToolResponse(
            call_id="act-1",
            tool_id="act",
            stdout=json.dumps(
                {"reached": True, "stop_reason": "target_reached", "simulator_steps_executed": 0}
            ),
        )

    monkeypatch.setattr(tool.motion, "_servo_position", false_convergence)
    response, out = call(tool)
    assert response.exit_code and out["stop_reason"] == "control_point_tolerance"
    assert out["stages"][0]["position_error_m"] == pytest.approx(0.1)
    assert out["simulator_steps_executed"] == 0 and backend.calls == []
