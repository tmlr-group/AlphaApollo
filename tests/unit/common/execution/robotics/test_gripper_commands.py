"""Typed command preservation and unit conversion, without robot/model dependencies."""

from dataclasses import replace

import pytest

from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotActionCapabilities,
    RobotActionComponent,
    RobotActionLayout,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.domains.robotics.runtime.backends import FakeBackend
from alphaapollo.domains.robotics.runtime.gripper_commands import (
    NUMERIC_GRIPPER_EEF_ACTION,
    NUMERIC_GRIPPER_EEF_KIND,
    GripperCommandResolver,
    GripperCommandSpec,
    GripperCommandUnavailable,
    gripper_channels,
    gripper_command_receipt,
)


def layout(dual=True, *, representation="continuous_opening"):
    if dual:
        components = tuple(
            c
            for arm in ("left", "right")
            for c in (
                RobotActionComponent(
                    arm + "_joints", 6, "absolute_joint_position", "rad", "robot_joint"
                ),
                RobotActionComponent(
                    arm + "_gripper", 1, representation, "normalized", "gripper", (0.0, 1.0)
                ),
            )
        )
        return RobotActionLayout(
            "fake_named14",
            "joint_position",
            "fake",
            "absolute_joint_position",
            components,
            ("left", "right"),
            ("left", "right"),
        )
    return RobotActionLayout(
        "fake_osc7",
        "continuous",
        "OSC_POSE",
        "delta",
        (
            RobotActionComponent("position", 3, "delta_xyz", "normalized", "world", (-1.0, 1.0)),
            RobotActionComponent(
                "rotation", 3, "axis_angle_delta", "normalized", "world", (-1.0, 1.0)
            ),
            RobotActionComponent(
                "gripper", 1, representation, "normalized", "gripper", (-1.0, 1.0)
            ),
        ),
        ("primary",),
        ("primary",),
    )


class CommandBackend(FakeBackend):
    def __init__(self, action_layout, specs, *, support=True):
        names = action_layout.end_effector_ids
        observation = RobotObservation(
            state={
                "arms": {
                    arm: {
                        "joint_positions_rad": [0.0] * 6,
                        "end_effector_position_m": [0.0, 0.0, 1.0],
                        "end_effector_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "gripper_opening": 0.99,
                        "end_effector_frame": "environment_origin",
                    }
                    for arm in names
                }
            },
            backend_metadata={"jaw_openings_m": {name: 0.02 for name in names}},
        )
        super().__init__(
            initial_observation=observation,
            transitions=tuple(
                RobotTransition(observation, i, False, False, None, None) for i in range(1, 9)
            ),
        )
        self.layout, self.specs, self.support = action_layout, specs, support

    def action_capabilities(self):
        return RobotActionCapabilities(
            self.layout, frozenset({NUMERIC_GRIPPER_EEF_ACTION}) if self.support else frozenset()
        )

    def gripper_command_specs(self):
        return self.specs


def episode(dual=True, *, specs=None, support=True, action_layout=None):
    action_layout = action_layout or layout(dual)
    specs = specs or (
        (
            GripperCommandSpec("left", "left_gripper", 0.0, 1.0, True),
            GripperCommandSpec("right", "right_gripper", 0.0, 1.0, True),
        )
        if dual
        else (GripperCommandSpec("primary", "gripper", 1.0, -1.0, False),)
    )
    backend = CommandBackend(action_layout, specs, support=support)
    e = BackendRobotEpisode(
        backend=backend,
        task=RobotTask("task", "fake", "do task", "test"),
        reset_context=EpisodeResetContext("ep", 0, 0),
    )
    e.reset()
    return e, backend


def raw(e, backend, values):
    e.execute(RobotAction(kind=backend.layout.action_kind, arguments={"values": values}))


def test_dual_vla_fraction_hold_is_exact_and_legacy_bool_stays_unknown():
    e, b = episode()
    values = [0.0] * 14
    values[6] = 0.99867
    values[13] = 1.0
    raw(e, b, values)
    assert e.native_gripper_commands() == {"left": 0.99867, "right": 1.0}
    result = GripperCommandResolver(e).resolve({"left": {"mode": "hold_command"}})
    assert dict(result.raw_commands) == {"left": 0.99867, "right": 1.0}
    assert e.gripper_commands() == {} and e.gripper_command() is None
    assert b.steps_used == 1


def test_unknown_after_reset_is_not_inferred_from_measured_gap_or_opening():
    e, b = episode()
    assert e.jaw_openings_m() == {"left": 0.02, "right": 0.02}
    with pytest.raises(GripperCommandUnavailable, match="gripper_command_unknown"):
        GripperCommandResolver(e).resolve({})
    assert b.steps_used == 0


def test_explicit_initial_commands_do_not_claim_ack_until_executed():
    e, b = episode()
    r = GripperCommandResolver(e).resolve(
        {arm: {"mode": "binary_closed", "value": False} for arm in ("left", "right")}
    )
    assert dict(r.raw_commands) == {"left": 1.0, "right": 1.0}
    receipt = gripper_command_receipt(e, r)
    assert receipt["commanded_grippers"]["left"]["raw_command"] is None
    assert receipt["commanded_grippers"]["left"]["requested_raw_command"] == 1.0
    assert receipt["measured_jaw_openings_m"]["left"] == 0.02
    assert b.steps_used == 0


def test_fraction_binary_and_declared_width_units_single_osc7():
    spec = GripperCommandSpec("primary", "gripper", 1.0, -1.0, True, (0.0, 0.08))
    e, b = episode(
        False, specs=(spec,), action_layout=layout(False, representation="custom_native_scalar")
    )
    resolver = GripperCommandResolver(e)
    assert (
        resolver.resolve({"primary": {"mode": "width_m", "value": 0.02}}).raw_commands["primary"]
        == 0.5
    )
    assert (
        resolver.resolve({"primary": {"mode": "opening_fraction", "value": 0.75}}).raw_commands[
            "primary"
        ]
        == -0.5
    )
    assert (
        resolver.resolve({"primary": {"mode": "binary_closed", "value": False}}).raw_commands[
            "primary"
        ]
        == -1.0
    )
    assert b.steps_used == 0


def test_binary_hardware_does_not_claim_fractional_realization():
    e, b = episode(False, action_layout=layout(False, representation="binary_close_positive"))
    assert (
        GripperCommandResolver(e)
        .resolve({"primary": {"mode": "binary_closed", "value": True}})
        .raw_commands["primary"]
        == 1.0
    )
    with pytest.raises(GripperCommandUnavailable, match="gripper_fraction_unsupported"):
        GripperCommandResolver(e).resolve({"primary": {"mode": "opening_fraction", "value": 0.5}})
    raw(e, b, [0.0] * 6 + [0.25])
    assert GripperCommandResolver(e).resolve({}).raw_commands["primary"] == 0.25


def test_width_mapping_is_never_inferred_from_jaw_geometry_or_sensor():
    e, b = episode()
    with pytest.raises(GripperCommandUnavailable, match="gripper_width_mapping_unsupported"):
        GripperCommandResolver(e).resolve(
            {arm: {"mode": "width_m", "value": 0.02} for arm in ("left", "right")}
        )
    assert b.steps_used == 0


@pytest.mark.parametrize(
    "command",
    [
        {"mode": "opening_fraction", "value": True},
        {"mode": "binary_closed", "value": 1},
        {"mode": "opening_fraction", "value": float("nan")},
        {"mode": "opening_fraction", "value": 1.0001},
        {"mode": "hold_command", "value": 0.5},
    ],
)
def test_bad_commands_refused_before_native_step(command):
    e, b = episode()
    with pytest.raises(ValueError):
        GripperCommandResolver(e).resolve(
            {"left": command, "right": {"mode": "binary_closed", "value": False}}
        )
    assert b.steps_used == 0


def test_native_channel_offsets_are_resolved_by_name_not_last_dimension():
    original = layout(False, representation="custom_native_scalar")
    reordered = replace(original, components=(original.components[-1], *original.components[:-1]))
    e, b = episode(
        False,
        action_layout=reordered,
        specs=(GripperCommandSpec("primary", "gripper", -1.0, 1.0, True),),
    )
    raw(e, b, [0.123] + [0.0] * 6)
    assert GripperCommandResolver(e).resolve({}).raw_commands["primary"] == 0.123


def test_unsupported_capability_or_missing_declared_channel_is_honest():
    e, b = episode(support=False)
    with pytest.raises(GripperCommandUnavailable, match="gripper_command_unsupported"):
        GripperCommandResolver(e).resolve({})
    with pytest.raises(GripperCommandUnavailable, match="gripper_channel_mapping_unsupported"):
        gripper_channels(
            layout(False), (GripperCommandSpec("primary", "not_a_channel", -1.0, 1.0, True),)
        )
    assert b.steps_used == 0


def test_new_numeric_eef_history_does_not_change_legacy_boolean_reader():
    e, b = episode()
    targets = {
        arm: {
            "position": [0.0, 0.0, 1.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "gripper_command": v,
        }
        for arm, v in (("left", 0.99867), ("right", 1.0))
    }
    e.execute(RobotAction(kind=NUMERIC_GRIPPER_EEF_KIND, arguments={"targets": targets}))
    assert dict(GripperCommandResolver(e).resolve({}).raw_commands) == {
        "left": 0.99867,
        "right": 1.0,
    }
    assert e.gripper_commands() == {}


def test_uncertain_native_dispatch_poison_cannot_reuse_stale_command():
    e, b = episode()
    raw(e, b, [0.0] * 6 + [0.9] + [0.0] * 6 + [0.8])
    original = b.execute

    def lost_ack(action):
        original(action)
        raise TimeoutError("CPU lost native ACK")

    b.execute = lost_ack
    with pytest.raises(TimeoutError):
        raw(e, b, [0.0] * 14)
    with pytest.raises(RuntimeError, match="poisoned"):
        e.native_gripper_commands()
