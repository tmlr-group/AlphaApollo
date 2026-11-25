"""Constructed contracts plus actual existing geometry/OSC consumer code, no simulator."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.runtime.motion_intent import (
    ControlPointContract,
    GripperCompletionEvidence,
    HomeRoute,
    MotionBudget,
    MotionContract,
    MotionIntentError,
    PoseSnapshot,
    RecoveryBinding,
    RecoveryState,
    SemanticAxes,
    ServoLimits,
    ToolOrientation,
    admit_until,
    evaluate_until,
    resolve_orientation,
    resolve_profile,
)
from tests.unit.common.execution.robotics.test_robocasa_direct_pose import (
    mobile_episode as mobile_episode,
)

# IDs correspond to the reviewed design catalogue; these are executable checks,
# not a claim that profiles or native geometry have been qualified on hardware.
CONTRACT_CASE_BINDINGS = {
    "semantic_vertical_heading": [
        "test_alternate_local_axes_and_non_z_up_resolve_heading",
        "test_actual_geometry_consumer_maps_semantic_axes_without_new_quaternion_converter",
    ],
    "semantic_tilted_heading": [
        "test_tilted_approach_preserves_direction_and_reports_projected_reference"
    ],
    "semantic_singular": ["test_degenerate_reference_refuses_instead_of_selecting_hidden_axis"],
    "semantic_ambiguous": ["test_orientation_forms_are_exclusive"],
    "semantic_nonfinite": [
        "test_bad_approach_refuses",
        "test_bad_angle_refuses",
        "test_declared_axes_are_validated",
    ],
    "semantic_delta": ["test_keep_and_delta_yaw_use_measured_axes"],
    "profiles_absent": ["test_missing_geometry_and_profiles_never_infer_backend_defaults"],
    "profiles_units": [
        "test_profiles_are_immutable_and_bound_metric_steps_without_controller_scales",
        "test_actual_libero_osc_consumer_uses_declared_bound_and_live_scale",
    ],
    "profiles_invalid": ["test_invalid_declared_profile_limits_refuse"],
    "until_zero_cost": ["test_until_zero_action_completion_requires_validated_unchanged_command"],
    "until_new_command": ["test_until_zero_action_completion_requires_validated_unchanged_command"],
    "until_hold": ["test_until_max_steps_holds_after_pose_arrival_and_keeps_original_deadline"],
    "until_metric_missing": ["test_gripper_ack_is_not_a_physical_completion_provider"],
    "until_sample_budget": [
        "test_physical_sampling_never_gets_fresh_budget_or_bypasses_cancellation",
        "test_completion_binds_absolute_episode_step_not_plan_consumption",
    ],
    "until_lost_ack": ["test_unknown_ack_does_not_require_or_invent_final_measurements"],
    "recover_previous": [
        "test_previous_is_first_acknowledged_admission_not_latest_microstep",
        "test_recovery_dispatch_does_not_flip_previous_bookmark",
    ],
    "recover_no_motion": [
        "test_zero_dispatch_rejection_check_only_and_pre_first_cancel_do_not_replace_previous"
    ],
    "recover_binding": [
        "test_cross_episode_frame_geometry_and_effector_bookmarks_refuse",
        "test_reset_close_and_unknown_ack_clear_all_published_and_pending_state",
        "test_unknown_ack_needs_explicit_backend_resynchronization_before_new_admission",
    ],
    "recover_unknown_gripper": ["test_recovery_never_reconstructs_unknown_or_old_gripper_opening"],
    "recover_home": ["test_declared_home_for_three_effectors_shares_grant_and_required_checks"],
    "recover_terminal": ["test_unqualified_home_domain_or_terminal_never_resets_episode"],
    "mobile_arm_only": ["test_actual_mobile_composite_consumer_keeps_base_and_torso_still"],
    "single_arm": ["test_actual_libero_osc_consumer_uses_declared_bound_and_live_scale"],
    "until_coincident_stop": ["test_stop_precedence_retains_independent_pose_arrival"],
}
AXES = SemanticAxes((0, 0, 1), (1, 0, 0), (0, 0, 1), (1, 0, 0))
MEASURED = ToolOrientation((0, 0, -1), (1, 0, 0))
POINT = ControlPointContract("fixture_world", "tool_centre", (0, 0, 0.12), AXES)
LIMITS = ServoLimits(0.004, 0.03, 0.001, 0.01, 7)
POSE = PoseSnapshot((0.1, 0.2, 0.3), MEASURED)
BUDGET = MotionBudget(6, 100)


def capability(
    *,
    names=("tool",),
    profiles=None,
    until=frozenset({"reached", "max_steps"}),
    completion=None,
    homes=None,
):
    return MotionContract(
        "constructed_test.v1",
        names,
        {"free": LIMITS} if profiles is None else profiles,
        until,
        completion,
        homes,
    )


def binding(**changes):
    return replace(
        RecoveryBinding(
            "episode-generation1",
            "robot-model",
            "geometry-sha",
            "fixture_world",
            "tool_centre",
            ("tool",),
        ),
        **changes,
    )


def assert_code(code, operation):
    with pytest.raises(MotionIntentError) as e:
        operation()
    assert e.value.code == code


def stop(*, kind="reached", contract=None, **changes):
    contract = capability() if contract is None else contract
    args = dict(
        budget=BUDGET,
        native_steps=0,
        now=10,
        limits=LIMITS,
        position_error_m=0,
        orientation_error_rad=0,
        command_acknowledged=True,
    )
    args.update(changes)
    args.setdefault("episode_step", 100 + args["native_steps"])
    return evaluate_until(admit_until(kind, contract=contract), **args)


def acknowledged_previous(state=None, pose=POSE):
    state = RecoveryState(binding()) if state is None else state
    admission = state.begin(binding(), {"tool": pose})
    state.acknowledge(admission, native_steps_executed=1)
    state.finish(admission)
    return state


def previous(state, **changes):
    args = dict(
        binding=binding(),
        contract=capability(),
        current_gripper_commands={"tool": 0.99867},
        budget=BUDGET,
    )
    args.update(changes)
    return state.resolve("previous", **args)


def test_alternate_local_axes_and_non_z_up_resolve_heading():
    axes = SemanticAxes((1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0))
    point = replace(POINT, semantic_axes=axes)
    resolved = resolve_orientation(
        {"kind": "approach_yaw", "approach": [0, -2, 0], "yaw_deg": 90},
        measured=MEASURED,
        contract=point,
    )
    assert resolved.orientation.approach_frame == pytest.approx((0, -1, 0))
    assert resolved.orientation.lateral_frame == pytest.approx((0, 0, -1))
    assert resolved.local_axes.approach_local == (1, 0, 0)
    assert resolved.frame == "fixture_world"


def test_tilted_approach_preserves_direction_and_reports_projected_reference():
    r = resolve_orientation(
        {"kind": "approach_yaw", "approach": [1, 0, -1], "yaw_deg": 0},
        measured=MEASURED,
        contract=POINT,
    )
    s = math.sqrt(0.5)
    assert r.orientation.approach_frame == pytest.approx((s, 0, -s))
    assert r.orientation.lateral_frame == pytest.approx((s, 0, s))
    assert r.planar_heading_frame == (1, 0, 0)
    assert r.orientation.lateral_frame != r.planar_heading_frame


def test_degenerate_reference_refuses_instead_of_selecting_hidden_axis():
    assert_code(
        "orientation_reference_degenerate",
        lambda: resolve_orientation(
            {"kind": "approach_yaw", "approach": [1, 0, 0], "yaw_deg": 0},
            measured=MEASURED,
            contract=POINT,
        ),
    )


@pytest.mark.parametrize(
    "args",
    [
        {"kind": "keep", "quaternion_xyzw": [0, 0, 0, 1]},
        {"kind": "delta_yaw", "delta_yaw_deg": 2, "approach": [0, 0, -1]},
        {"kind": "approach_yaw", "approach": [0, 0, -1]},
        {"kind": "unknown"},
    ],
)
def test_orientation_forms_are_exclusive(args):
    assert_code(
        "invalid_orientation", lambda: resolve_orientation(args, measured=MEASURED, contract=POINT)
    )


@pytest.mark.parametrize("vector", [[0, 0, 0], [True, 0, 1], [math.nan, 0, 1], [math.inf, 0, 1]])
def test_bad_approach_refuses(vector):
    with pytest.raises(MotionIntentError):
        resolve_orientation(
            {"kind": "approach_yaw", "approach": vector, "yaw_deg": 0},
            measured=MEASURED,
            contract=POINT,
        )


@pytest.mark.parametrize("angle", [True, math.nan, math.inf])
def test_bad_angle_refuses(angle):
    with pytest.raises(MotionIntentError):
        resolve_orientation(
            {"kind": "delta_yaw", "delta_yaw_deg": angle}, measured=MEASURED, contract=POINT
        )


def test_keep_and_delta_yaw_use_measured_axes():
    measured = ToolOrientation((1, 0, 0), (0, 1, 0))
    kept = resolve_orientation({"kind": "keep"}, measured=measured, contract=POINT)
    assert kept.orientation is measured
    rotated = resolve_orientation(
        {"kind": "delta_yaw", "delta_yaw_deg": 90}, measured=measured, contract=POINT
    )
    assert rotated.orientation.approach_frame == pytest.approx((0, 1, 0))
    assert rotated.orientation.lateral_frame == pytest.approx((-1, 0, 0))


def test_missing_geometry_and_profiles_never_infer_backend_defaults():
    for contract in (None, replace(POINT, semantic_axes=None)):
        assert_code(
            "unsupported_orientation",
            lambda contract=contract: resolve_orientation(
                {"kind": "keep"}, measured=MEASURED, contract=contract
            ),
        )
    assert_code("unsupported_profile", lambda: resolve_profile("free", contract=None))
    assert_code("unsupported_profile", lambda: resolve_profile("precise", contract=capability()))
    assert_code("unsupported_until", lambda: admit_until("gripper_done", contract=capability()))


@pytest.mark.parametrize("value", [0, -1, True, math.nan, math.inf])
def test_invalid_declared_profile_limits_refuse(value):
    with pytest.raises(MotionIntentError):
        replace(LIMITS, translation_step_m=value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"approach_local": (2, 0, 0)},
        {"lateral_local": (0, 0, 1)},
        {"heading_zero_frame": (0, 0, 1)},
        {"up_frame": (True, 0, 0)},
    ],
)
def test_declared_axes_are_validated(kwargs):
    with pytest.raises(MotionIntentError):
        replace(AXES, **kwargs)


def test_profiles_are_immutable_and_bound_metric_steps_without_controller_scales():
    profiles = {"free": LIMITS, "precise": replace(LIMITS, translation_step_m=0.0007)}
    c = capability(profiles=profiles)
    profiles.clear()
    p = resolve_profile("free", contract=c)
    assert p.next_position((0, 0, 0), (0.003, 0.004, 0)) == pytest.approx((0.0024, 0.0032, 0))
    assert p.next_position((0, 0, 0), (0.0001, 0, 0)) == (0.0001, 0, 0)
    assert p.bounded_rotation((0, 0, 0.3)) == pytest.approx((0, 0, 0.03))
    assert p.next_position((1, 2, 3), (1, 2, 3)) == (1, 2, 3)
    with pytest.raises(TypeError):
        c.profiles["approach"] = LIMITS


def test_until_zero_action_completion_requires_validated_unchanged_command():
    assert stop().reason == "target_reached"
    assert stop().exact_native_steps == 0
    assert stop(command_acknowledged=False) is None
    assert stop(command_acknowledged=True, native_steps=1).criterion_satisfied


def test_until_max_steps_holds_after_pose_arrival_and_keeps_original_deadline():
    assert stop(kind="max_steps", native_steps=2) is None
    finished = stop(kind="max_steps", native_steps=6, position_error_m=0.4)
    assert (
        finished.reason == "step_limit"
        and finished.criterion_satisfied
        and not finished.pose_reached
    )
    assert BUDGET.absolute_deadline == 100
    assert BUDGET.remaining(3, now=99) == (3, False)
    assert BUDGET.remaining(3, now=100) == (3, True)
    assert stop(kind="max_steps", native_steps=3, now=100).reason == "timeout"


def test_gripper_ack_is_not_a_physical_completion_provider():
    with pytest.raises(MotionIntentError):
        capability(until=frozenset({"gripper_done"}))
    assert_code("unsupported_until", lambda: admit_until("gripper_done", contract=capability()))
    c = capability(until=frozenset({"gripper_done"}), completion="measured_aperture_settled.v1")
    assert stop(kind="gripper_done", contract=c).reason == "gripper_measurement_unavailable"
    evidence = GripperCompletionEvidence("measured_aperture_settled.v1", True, 102)
    good = stop(kind="gripper_done", contract=c, native_steps=2, gripper_evidence=evidence)
    assert good.reason == "gripper_done" and good.criterion_satisfied
    assert (
        stop(
            kind="gripper_done",
            contract=c,
            native_steps=2,
            gripper_evidence=replace(evidence, native_step=101),
        ).reason
        == "stale_gripper_evidence"
    )
    assert (
        stop(
            kind="gripper_done",
            contract=c,
            native_steps=2,
            gripper_evidence=evidence,
            command_acknowledged=False,
        )
        is None
    )


def test_physical_sampling_never_gets_fresh_budget_or_bypasses_cancellation():
    c = capability(until=frozenset({"gripper_done"}), completion="aperture.v1")
    evidence = GripperCompletionEvidence("aperture.v1", False, 106)
    exhausted = stop(kind="gripper_done", contract=c, native_steps=6, gripper_evidence=evidence)
    assert exhausted.reason == "step_limit" and not exhausted.criterion_satisfied
    assert (
        stop(
            kind="gripper_done",
            contract=c,
            native_steps=6,
            gripper_evidence=evidence,
            cancelled=True,
        ).reason
        == "cancelled"
    )


@pytest.mark.parametrize(
    "fields,reason",
    [
        (
            {"progress_uncertain": True, "cancelled": True, "backend_terminal": True},
            "execution_uncertain",
        ),
        ({"backend_terminal": True, "cancelled": True}, "episode_terminal"),
        ({"cancelled": True, "now": 100}, "cancelled"),
        ({"now": 100}, "timeout"),
    ],
)
def test_stop_precedence_retains_independent_pose_arrival(fields, reason):
    r = stop(native_steps=1, **fields)
    assert r.reason == reason and not r.criterion_satisfied
    if fields.get("progress_uncertain"):
        assert r.pose_reached is None and r.exact_native_steps is None
        assert r.criterion_satisfied is None
    else:
        assert r.pose_reached and r.exact_native_steps == 1


def test_unknown_ack_does_not_require_or_invent_final_measurements():
    r = stop(progress_uncertain=True, position_error_m=None, orientation_error_rad=None)
    assert (
        r.reason == "execution_uncertain"
        and r.pose_reached is None
        and r.exact_native_steps is None
    )
    assert r.criterion_satisfied is None
    unknown_pose = stop(position_error_m=None)
    assert (
        unknown_pose.reason == "measured_pose_unavailable"
        and unknown_pose.criterion_satisfied is None
    )
    violation = stop(native_steps=7)
    assert violation.reason == "native_step_grant_violation" and violation.exact_native_steps == 7


def test_previous_is_first_acknowledged_admission_not_latest_microstep():
    original = {"tool": POSE}
    state = RecoveryState(binding())
    a = state.begin(binding(), original)
    original["tool"] = replace(POSE, position_m=(9, 9, 9))
    assert_code("motion_admission_in_progress", lambda: previous(state))
    state.acknowledge(a, native_steps_executed=1)
    state.acknowledge(a, native_steps_executed=2)
    state.finish(a)
    recovered = previous(state)
    assert recovered.waypoints[0]["tool"] == POSE
    assert recovered.current_gripper_commands["tool"] == 0.99867
    assert recovered.budget is BUDGET
    with pytest.raises(TypeError):
        recovered.current_gripper_commands["tool"] = 0
    with pytest.raises(TypeError):
        recovered.waypoints[0]["tool"] = POSE


def test_zero_dispatch_rejection_check_only_and_pre_first_cancel_do_not_replace_previous():
    state = acknowledged_previous()
    for _event in [
        "rejected_after_admission",
        "check_only",
        "already_arrived",
        "cancel_before_dispatch",
    ]:
        a = state.begin(binding(), {"tool": replace(POSE, position_m=(4, 4, 4))})
        state.finish(a)
        assert previous(state).waypoints[0]["tool"] == POSE


def test_recovery_dispatch_does_not_flip_previous_bookmark():
    state = acknowledged_previous()
    a = state.begin(binding(), {"tool": replace(POSE, position_m=(4, 4, 4))}, recovery=True)
    state.acknowledge(a, native_steps_executed=1)
    state.finish(a)
    assert previous(state).waypoints[0]["tool"] == POSE


@pytest.mark.parametrize(
    "changes",
    [
        {"episode_generation": "next"},
        {"robot_identity": "other"},
        {"geometry_identity": "changed"},
        {"frame": "other_frame"},
        {"control_point": "other_point"},
        {"effector_ids": ("other",)},
    ],
)
def test_cross_episode_frame_geometry_and_effector_bookmarks_refuse(changes):
    state = acknowledged_previous()
    assert_code("stale_recovery_binding", lambda: previous(state, binding=binding(**changes)))


def test_reset_close_and_unknown_ack_clear_all_published_and_pending_state():
    for operation in ["reset", "close", "unknown"]:
        state = acknowledged_previous()
        old = state.begin(binding(), {"tool": POSE})
        if operation == "reset":
            state.reset(binding())
        elif operation == "close":
            state.close()
        else:
            state.clear_unknown()
        assert_code(
            "stale_motion_admission",
            lambda state=state, old=old: state.acknowledge(old, native_steps_executed=1),
        )
        expected = {
            "close": "episode_closed",
            "reset": "previous_pose_unavailable",
            "unknown": "execution_uncertain",
        }[operation]
        assert_code(expected, lambda state=state: previous(state))
        assert state.finish(old) is False


def test_recovery_never_reconstructs_unknown_or_old_gripper_opening():
    state = acknowledged_previous()
    for raw in ({}, {"tool": None}):
        assert_code(
            "gripper_command_unknown", lambda raw=raw: previous(state, current_gripper_commands=raw)
        )
    with pytest.raises(MotionIntentError):
        previous(state, current_gripper_commands={"tool": True})
    assert (
        previous(state, current_gripper_commands={"tool": 0.37}).current_gripper_commands["tool"]
        == 0.37
    )


def test_declared_home_for_three_effectors_shares_grant_and_required_checks():
    names = ("finger_tool", "vacuum_tool", "auxiliary_tool")
    b = binding(effector_ids=names)
    poses = {n: replace(POSE, position_m=(i * 0.1, 0, 0.2)) for i, n in enumerate(names)}
    home = HomeRoute(
        "eef_pose",
        "constructed_home_qualification.v1",
        b.frame,
        b.control_point,
        b.geometry_identity,
        (poses,),
        frozenset({"native_ik"}),
    )
    c = capability(names=names, homes={"eef_pose": home})
    state = RecoveryState(b)
    args = dict(
        binding=b, contract=c, current_gripper_commands={n: 0.6 for n in names}, budget=BUDGET
    )
    assert_code("recovery_checks_unavailable", lambda: state.resolve("home", **args))
    plan = state.resolve("home", verified_checks=frozenset({"native_ik"}), **args)
    assert set(plan.waypoints[0]) == set(names) and plan.budget is BUDGET
    assert plan.checked_requirements == frozenset({"native_ik"})
    assert plan.qualification_id == "constructed_home_qualification.v1"
    wrong_home = replace(home, frame="different_frame")
    assert_code(
        "stale_home_geometry",
        lambda: state.resolve(
            "home",
            verified_checks=frozenset({"native_ik"}),
            **{**args, "contract": capability(names=names, homes={"eef_pose": wrong_home})},
        ),
    )


def test_unqualified_home_domain_or_terminal_never_resets_episode():
    state = acknowledged_previous()
    assert_code(
        "unsupported_home",
        lambda: state.resolve(
            "home",
            binding=binding(),
            contract=capability(),
            current_gripper_commands={"tool": 0.8},
            budget=BUDGET,
        ),
    )
    assert_code("unsupported_recovery", lambda: previous(state, contract=None))
    assert_code("episode_terminal", lambda: previous(state, backend_terminal=True))
    mobile = RecoveryState(binding(domain="mobile_base"))
    assert_code(
        "unsupported_recovery",
        lambda: mobile.resolve(
            "home",
            binding=binding(domain="mobile_base"),
            contract=capability(),
            current_gripper_commands={"tool": 0.8},
            budget=BUDGET,
        ),
    )


def test_actual_geometry_consumer_maps_semantic_axes_without_new_quaternion_converter():
    from scipy.spatial.transform import Rotation

    from alphaapollo.domains.robotics.runtime.backends.robodojo.grasp_geometry import (
        X5_GRASP_GEOMETRY,
    )

    geometry = replace(
        X5_GRASP_GEOMETRY,
        profile_id="alternate_single_tool.v1",
        arm_names=("tool",),
        approach_axis_local=(0, 0, 1),
        jaw_axis_local=(1, 0, 0),
        tool_point_local_m=(0, 0, 0.12),
    )
    axes = SemanticAxes(
        geometry.approach_axis_local,
        geometry.jaw_axis_local,
        geometry.up_world,
        geometry.preferred_forward_world,
    )
    r = resolve_orientation(
        {"kind": "approach_yaw", "approach": [0.3, 0.2, -1], "yaw_deg": 37},
        measured=MEASURED,
        contract=replace(POINT, semantic_axes=axes),
    )
    q = geometry.orientation(r.orientation.approach_frame, r.orientation.lateral_frame)
    rot = Rotation.from_quat(q)
    assert rot.apply(axes.approach_local) == pytest.approx(r.orientation.approach_frame)
    assert rot.apply(axes.lateral_local) == pytest.approx(r.orientation.lateral_frame)


def test_actual_libero_osc_consumer_uses_declared_bound_and_live_scale():
    from alphaapollo.domains.robotics.runtime import RobotAction
    from alphaapollo.domains.robotics.runtime.backends.libero import control
    from tests.unit.common.execution.tools.test_robotics_semantic import _ServoBackend

    controller = SimpleNamespace(
        name="OSC_POSE",
        use_delta=True,
        control_dim=6,
        output_max=[0.02] * 3 + [0.4] * 3,
        output_min=[-0.02] * 3 + [-0.4] * 3,
        input_min=-1,
        input_max=1,
    )
    env = SimpleNamespace(
        action_dim=7,
        robots=[SimpleNamespace(controller=controller, gripper=SimpleNamespace(dof=1))],
    )
    capabilities = control.action_capabilities(env)
    assert sum(c.width for c in capabilities.native_layout.components) == 7
    backend = _ServoBackend()
    current = tuple(backend.pos)
    p = resolve_profile("free", contract=capability())
    target = p.next_position(current, (0.1, 0, 0.8))
    action = RobotAction(
        kind="eef_pose",
        arguments={
            "position": list(target),
            "quaternion_xyzw": [0, 0, 0, 1],
            "gripper_closed": True,
        },
    )
    raw = control.pose_action_values(action, environment=env, observation=backend.observe())
    assert raw[:3] == pytest.approx((0.2, 0, 0)) and raw[-1] == 1


def test_actual_mobile_composite_consumer_keeps_base_and_torso_still(mobile_episode):
    from alphaapollo.domains.robotics.tools.control_arm import DirectPoseTool
    from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest

    env, _, episode = mobile_episode
    obs = episode.observe().proprioception
    current = tuple(obs.end_effector_position_m)
    target = resolve_profile("free", contract=capability()).next_position(
        current, (current[0] + 0.04, current[1], current[2])
    )
    response = DirectPoseTool(episode).execute(
        ToolRequest(
            call_id="semantic-contract",
            tool_id="control_arm",
            arguments={
                "position": list(target),
                "quaternion_xyzw": list(obs.end_effector_quaternion_xyzw),
                "gripper_closed": True,
                "steps": 1,
                "episode_steps_used": episode.status().episode_steps_used,
                "reason": "constructed profile consumer",
            },
        ),
        ExecutionContext(session_id="contract"),
    )
    assert response.exit_code == 0 and len(env.actions) == 1
    assert all(x == 0 for x in env.actions[0][:4])
    assert env.composite.part_controllers["right"]._goal_update_mode == "achieved"


def test_unknown_ack_needs_explicit_backend_resynchronization_before_new_admission():
    state = acknowledged_previous()
    state.clear_unknown()
    assert_code("execution_uncertain", lambda: state.begin(binding(), {"tool": POSE}))
    assert_code(
        "stale_recovery_binding", lambda: state.resynchronize(binding(robot_identity="other"))
    )
    state.resynchronize(binding())
    assert_code("previous_pose_unavailable", lambda: previous(state))
    acknowledged_previous(state)
    assert previous(state).waypoints[0]["tool"] == POSE


def test_reviewed_contract_catalogue_has_executable_bindings():
    assert len(CONTRACT_CASE_BINDINGS) == 24
    for names in CONTRACT_CASE_BINDINGS.values():
        assert names and all(callable(globals().get(name)) for name in names)


@pytest.mark.parametrize(
    "current,target", [((-1e308, 0, 0), (1e308, 0, 0)), ((0, 0, 0), (1.7e308, 1.7e308, 1.7e308))]
)
def test_metric_step_overflow_refuses_instead_of_returning_nan(current, target):
    with pytest.raises(MotionIntentError):
        LIMITS.next_position(current, target)


def test_completion_binds_absolute_episode_step_not_plan_consumption():
    c = capability(until=frozenset({"gripper_done"}), completion="sensor.v1")
    correct = GripperCompletionEvidence("sensor.v1", True, 102)
    assert stop(
        kind="gripper_done", contract=c, native_steps=2, episode_step=102, gripper_evidence=correct
    ).criterion_satisfied
    wrong = replace(correct, native_step=2)
    assert (
        stop(
            kind="gripper_done",
            contract=c,
            native_steps=2,
            episode_step=102,
            gripper_evidence=wrong,
        ).reason
        == "stale_gripper_evidence"
    )
    assert (
        stop(
            kind="gripper_done",
            contract=c,
            native_steps=2,
            episode_step=None,
            gripper_evidence=correct,
        ).reason
        == "gripper_measurement_unavailable"
    )
