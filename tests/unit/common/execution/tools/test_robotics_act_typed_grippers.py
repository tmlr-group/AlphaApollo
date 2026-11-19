"""Opt-in numeric act contracts; fake kinematics are not physical evidence."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload
from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotActionCapabilities,
    RobotTask,
    RobotTransition,
)
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.gripper_commands import (
    NUMERIC_GRIPPER_COMMAND_ACTION,
    NUMERIC_GRIPPER_PROTOCOL,
    GripperCommandSpec,
)
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools._shared import thaw_json
from alphaapollo.domains.robotics.tools.act import ACT_SPEC, ActTools
from alphaapollo.domains.robotics.tools.primitives import PRIMITIVE_ACTION_LAYOUT
from alphaapollo.tool_execution.environments.base import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ExecutionContext, ToolCatalog, ToolRequest
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_named_arm_primitives import ServoRPC
from tests.unit.common.execution.tools.test_robotics_primitive_control import NativeServo
from tests.unit.common.execution.tools.test_robotics_semantic import _episode


class NumericOSC(NativeServo):
    def __init__(self, *, reordered=False, width=True, supported=True):
        super().__init__()
        self.raw = 0.4
        self.supported = supported
        grip = replace(
            PRIMITIVE_ACTION_LAYOUT.components[-1],
            representation="continuous_opening",
            value_range=(0.0, 1.0),
        )
        pose = PRIMITIVE_ACTION_LAYOUT.components[:-1]
        self.layout = replace(
            PRIMITIVE_ACTION_LAYOUT, components=(grip, *pose) if reordered else (*pose, grip)
        )
        self.specs = (
            GripperCommandSpec(
                "primary", "gripper", 0.0, 1.0, True, (0.0, 0.08) if width else None
            ),
        )

    def action_capabilities(self):
        return RobotActionCapabilities(
            self.layout,
            frozenset({NUMERIC_GRIPPER_COMMAND_ACTION}) if self.supported else frozenset(),
        )

    def gripper_command_specs(self):
        return self.specs

    def observe(self):
        observation = super().observe()
        # A metric reading remains independent of the commanded scalar.
        return replace(
            observation,
            state=thaw_json(observation.state),
            backend_metadata={
                **thaw_json(observation.backend_metadata),
                "jaw_openings_m": {"primary": 0.023},
            },
        )

    def execute(self, action):
        assert action.kind == self.layout.action_kind
        values = list(action.arguments["values"])
        parts = {}
        offset = 0
        for component in self.layout.components:
            parts[component.name] = values[offset : offset + component.width]
            offset += component.width
        assert len(values) == self.layout.dimensions
        self.calls.append(values)
        self.raw = parts["gripper"][0]
        self.pos = [p + 0.05 * v for p, v in zip(self.pos, parts["position"], strict=True)]
        self.yaw += 0.5 * parts["rotation"][2]
        return RobotTransition(self.observe(), len(self.calls), False, False, None, None)


class NumericRPC(ServoRPC):
    def request(self, op, **kwargs):
        if op == "metadata":
            return {
                **super().request(op, **kwargs),
                "gripper_command_protocol": NUMERIC_GRIPPER_PROTOCOL,
            }
        if op == "eef_joint_target_numeric":
            self.calls.append((op, kwargs))
            self.pending = deepcopy(kwargs["targets"])
            values = []
            for arm in ("left", "right"):
                values += [0.0] * 6 + [self.pending[arm]["gripper_command"]]
            return dict(physical_steps=0, action=values)
        return super().request(op, **kwargs)


def dual(tmp_path, *, metric_depth=False):
    rpc = NumericRPC(metric_depth=metric_depth)
    store = ArtifactStore(tmp_path / "artifacts")
    backend = RoboDojoBackend(client=rpc, artifact_store=store)
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    return rpc, episode


def call(tool, *, context=None, legacy=False, **arguments):
    args = dict(
        frame="world",
        control_point="eef_link",
        max_steps=12,
        waypoints=[dict(mode="relative", offset_m=[0.06, 0, 0])],
    )
    if not legacy:
        args["gripper_commands"] = {
            "primary": {"mode": "opening_fraction", "opening_fraction": 0.75}
        }
    args.update(arguments)
    response = tool.execute(
        ToolRequest(call_id="typed-act", tool_id="act", arguments=args),
        context or ExecutionContext(session_id="typed"),
    )
    return response, agent_tool_response_payload(response)["result"]


def holds():
    return {a: {"mode": "hold_command"} for a in ("left", "right")}


@pytest.mark.parametrize("metric_depth", [False, True])
def test_named_waypoints_preserve_both_fractional_commands_without_boolean_rpc(
    tmp_path, metric_depth
):
    rpc, episode = dual(tmp_path, metric_depth=metric_depth)
    values = [0.0] * 14
    values[6] = 0.99867
    values[13] = 1.0
    episode.execute(RobotAction(kind="joint_position", arguments={"values": values}))
    before = episode.status().episode_steps_used
    other = episode.observe().arms["right"]
    _, out = call(
        ActTools(episode),
        frame="environment_origin",
        arm="left",
        gripper_commands=holds(),
        tolerance_m=0.0001,
        waypoints=[
            dict(mode="relative", offset_m=[0.03, 0, 0]),
            dict(mode="relative", offset_m=[0, 0.03, 0]),
        ],
    )
    assert (
        out["reached"]
        and out["simulator_steps_executed"] == episode.status().episode_steps_used - before
    )
    emitted = [x for op, x in rpc.calls if op == "eef_joint_target_numeric"]
    assert len(emitted) == 2 and not any(op == "eef_joint_target" for op, _ in rpc.calls)
    for item in emitted:
        assert item["targets"]["left"]["gripper_command"] == 0.99867
        assert item["targets"]["right"]["gripper_command"] == 1.0
        assert item["targets"]["right"]["position"] == list(other.end_effector_position_m)
        assert "gripper_closed" not in json.dumps(item)
    assert out["commanded_grippers"]["left"]["raw_command"] == 0.99867
    if metric_depth:
        assert out["measured_jaw_openings_m"]["left"] == pytest.approx(0.021807)
    else:
        # Even an older peer that sends the internal slider extension cannot expose it in RGB.
        assert episode.grasp_geometry() is None and episode.motion_declaration() is None
        assert out["measured_jaw_openings_m"] == {"left": None, "right": None}
    assert not any(op == "depth_sample" for op, _ in rpc.calls)


@pytest.mark.parametrize("reordered", [False, True])
def test_single_osc_uses_declared_channels_and_meter_calibration(reordered):
    backend = NumericOSC(reordered=reordered)
    episode = _episode(backend)
    response, out = call(
        ActTools(episode), gripper_commands={"primary": {"mode": "width_m", "width_m": 0.02}}
    )
    assert response.exit_code == 0 and out["reached"] and backend.raw == 0.25
    channel = 0 if reordered else 6
    assert all(row[channel] == 0.25 for row in backend.calls)
    assert out["commanded_grippers"]["primary"]["raw_command"] == 0.25
    assert out["measured_jaw_openings_m"] == {"primary": 0.023}


def test_pose_noop_dispatches_explicit_changed_command_once_then_known_hold_zero():
    backend = NumericOSC()
    episode = _episode(backend)
    tools = ActTools(episode)
    _, first = call(tools, waypoints=[dict(mode="relative", offset_m=[0, 0, 0])])
    assert first["simulator_steps_executed"] == 1 and backend.raw == 0.75
    _, second = call(
        tools, gripper_commands={}, waypoints=[dict(mode="relative", offset_m=[0, 0, 0])]
    )
    assert second["simulator_steps_executed"] == 0 and len(backend.calls) == 1
    assert second["commanded_grippers"]["primary"]["matches_last_acknowledged_command"] is True


def test_binary_false_maps_to_declared_open_endpoint_without_default_sign_guess():
    backend = NumericOSC()
    _, out = call(
        ActTools(_episode(backend)),
        gripper_commands={"primary": {"mode": "binary_closed", "binary_closed": False}},
    )
    assert out["reached"] and backend.raw == 1.0


def test_unknown_initial_hold_does_not_infer_from_physical_jaw():
    backend = NumericOSC()
    response, out = call(ActTools(_episode(backend)), gripper_commands={})
    assert response.exit_code and out["code"] == "gripper_command_unknown"
    assert out["simulator_steps_executed"] == 0 and backend.calls == []


@pytest.mark.parametrize(
    "command",
    [
        {"mode": "opening_fraction", "opening_fraction": 1.01},
        {"mode": "opening_fraction", "opening_fraction": True},
        {"mode": "binary_closed", "binary_closed": 0.5},
        {"mode": "hold_command", "value": 0.4},
    ],
)
def test_invalid_tagged_numeric_input_never_dispatches(command):
    backend = NumericOSC()
    response, out = call(ActTools(_episode(backend)), gripper_commands={"primary": command})
    assert response.exit_code and out["simulator_steps_executed"] == 0 and backend.calls == []


def test_width_without_calibration_is_unsupported_even_with_measured_gap():
    backend = NumericOSC(width=False)
    response, out = call(
        ActTools(_episode(backend)),
        gripper_commands={"primary": {"mode": "width_m", "width_m": 0.023}},
    )
    assert (
        response.exit_code
        and out["code"] == "gripper_width_mapping_unsupported"
        and backend.calls == []
    )


@pytest.mark.parametrize("legacy", [{"hold_gripper_closed": False}, {"other_grippers_closed": {}}])
def test_numeric_and_legacy_command_forms_are_mutually_exclusive(legacy):
    backend = NumericOSC()
    response, out = call(ActTools(_episode(backend)), **legacy)
    assert (
        response.exit_code and out["code"] == "conflicting_gripper_commands" and backend.calls == []
    )


def test_check_only_reports_requested_not_acknowledged_numeric_command():
    backend = NumericOSC()
    response, out = call(ActTools(_episode(backend)), check_only=True)
    command = out["commanded_grippers"]["primary"]
    assert response.exit_code == 0 and out["simulator_steps_executed"] == 0
    assert command["raw_command"] is None and command["requested_raw_command"] == 0.75
    assert command["matches_last_acknowledged_command"] is None and backend.calls == []


def test_numeric_cancel_before_second_dispatch_has_exact_progress():
    backend = NumericOSC()
    response, out = call(ActTools(_episode(backend), cancelled=lambda: len(backend.calls) >= 1))
    assert response.exit_code and out["code"] == "cancelled"
    assert out["simulator_steps_executed"] == 1 == len(backend.calls)
    assert out["commanded_grippers"]["primary"]["raw_command"] == 0.75


def test_numeric_shared_budget_and_absolute_timeout_do_not_reset_per_waypoint():
    backend = NumericOSC()
    response, out = call(
        ActTools(_episode(backend)),
        context=ExecutionContext(session_id="cap", max_steps=2),
        waypoints=[
            dict(mode="relative", offset_m=[0.03, 0, 0]),
            dict(mode="relative", offset_m=[0.3, 0, 0]),
        ],
    )
    assert (
        response.exit_code
        and out["stop_reason"] == "step_limit"
        and len(backend.calls) == out["simulator_steps_executed"] == 2
    )
    timed = NumericOSC()
    response, out = call(
        ActTools(_episode(timed), clock=lambda: len(timed.calls) * 0.6),
        context=ExecutionContext(session_id="time", timeout_s=1),
        waypoints=[
            dict(mode="relative", offset_m=[0.03, 0, 0]),
            dict(mode="relative", offset_m=[0.3, 0, 0]),
        ],
    )
    assert response.exit_code and out["stop_reason"] == "timeout" and len(timed.calls) == 2


def test_lost_numeric_ack_has_no_fabricated_command_or_zero_step_receipt():
    class Lost(NumericOSC):
        def execute(self, action):
            super().execute(action)
            raise RuntimeError("private-transport-label")

    backend = Lost()
    response, out = call(ActTools(_episode(backend)))
    assert response.exit_code and out["code"] == "execution_uncertain" and len(backend.calls) == 1
    assert (
        "simulator_steps_executed" not in out
        and "commanded_grippers" not in out
        and "measured_jaw_openings_m" not in out
    )
    assert "private-transport-label" not in json.dumps(out)


def test_outer_capability_gate_accepts_only_explicit_numeric_adapter():
    backend = NumericOSC()
    episode = _episode(backend)
    executor = RoboticsToolExecutor(
        build_robotics_tool_executors(episode=episode, tool_ids=("act",)),
        enforce_action_capabilities=True,
    )
    response, out = call(executor)
    assert response.exit_code == 0 and out["reached"]
    old = NativeServo()
    response, out = call(ActTools(_episode(old)))
    assert response.exit_code and old.calls == []


def test_legacy_call_after_fractional_policy_does_not_reuse_numeric_tool_state(tmp_path):
    rpc, episode = dual(tmp_path)
    tool = ActTools(episode)
    _, out = call(
        tool,
        frame="environment_origin",
        arm="left",
        gripper_commands={
            a: {"mode": "opening_fraction", "opening_fraction": 0.75} for a in ("left", "right")
        },
    )
    before = episode.status().episode_steps_used
    response, out = call(tool, legacy=True, frame="environment_origin", arm="left")
    assert response.exit_code and out["code"] == "gripper_command_required"
    assert episode.status().episode_steps_used == before


def test_model_schema_is_reset_qualified_and_same_catalog_validates_request():
    def environment(backend):
        task = RobotTask("task", "fake", "move", "test")
        episode = BackendRobotEpisode(
            backend=backend, task=task, reset_context=EpisodeResetContext("qualified", 0, 0)
        )
        executor = RoboticsToolExecutor(
            build_robotics_tool_executors(episode=episode, tool_ids=("act",)),
            enforce_action_capabilities=True,
        )
        return RobotEnvironment(
            episode=episode,
            instruction="move",
            task_id="task",
            benchmark="fake",
            tool_bridge=ExecutorToolBridge(executor, allowed_tool_ids=("act",)),
            catalog=ToolCatalog((ACT_SPEC,)),
            finish_tool_id=None,
            max_episode_steps=20,
        )

    typed = environment(NumericOSC())
    typed.init(EnvironmentContext(session_id="typed", actor="operator", user_prompt="move"))
    old = environment(NativeServo())
    old.init(EnvironmentContext(session_id="legacy", actor="operator", user_prompt="move"))
    assert "gripper_commands" in typed.tool_specs()[0].parameters["properties"]
    assert "gripper_commands" not in old.tool_specs()[0].parameters["properties"]
    assert "gripper_commands" not in ACT_SPEC.parameters["properties"]
    typed.step(
        {
            "tool_calls": [
                {
                    "id": "through-bridge",
                    "type": "function",
                    "function": {
                        "name": "act",
                        "arguments": json.dumps(
                            {
                                "frame": "world",
                                "control_point": "eef_link",
                                "max_steps": 5,
                                "waypoints": [{"mode": "relative", "offset_m": [0.06, 0, 0]}],
                                "gripper_commands": {
                                    "primary": {
                                        "mode": "opening_fraction",
                                        "opening_fraction": 0.75,
                                    }
                                },
                            }
                        ),
                    },
                }
            ]
        }
    )
    assert typed._episode.native_gripper_commands() == {"primary": 0.75}
    assert typed._episode.status().episode_steps_used == 2
    typed.close()
    old.close()


def test_unqualified_single_metric_metadata_is_not_silently_published():
    episode = _episode(NumericOSC(supported=False))
    assert episode.jaw_openings_m() == {}
