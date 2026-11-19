"""Actual Environment/handler/backend CPU contracts, not physical qualification."""

import json
from dataclasses import replace

import pytest

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotTask,
)
from alphaapollo.domains.robotics.runtime.backends.robodojo.grasp_geometry import X5_GRASP_GEOMETRY
from alphaapollo.domains.robotics.runtime.motion_declaration import (
    MotionDeclaration,
    RecoveryCheckEvidence,
)
from alphaapollo.domains.robotics.runtime.motion_intent import (
    ControlPointContract,
    GripperCompletionEvidence,
    HomeRoute,
    MotionContract,
    PoseSnapshot,
    SemanticAxes,
    ServoLimits,
    ToolOrientation,
)
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools.act import ACT_SPEC
from alphaapollo.domains.robotics.tools.motion_policy import MotionPolicyActTools, policy_act_spec
from alphaapollo.tool_execution.environments.base import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ExecutionContext, ToolCatalog, ToolRequest
from tests.unit.common.execution.tools.test_motion_act_consumer import packet
from tests.unit.common.execution.tools.test_robotics_act_typed_grippers import NumericOSC
from tests.unit.common.execution.tools.test_robotics_semantic import _episode


class PolicyServo(NumericOSC):
    def __init__(self, *, home=False, checks=frozenset(), completion="sensor"):
        super().__init__()
        self.generation = "episode1"
        self.home = home
        self.checks = checks
        self.completion = completion
        self.sensor_gap_m = 0.04
        self.sensor_schedule = []

    def execute(self, action):
        result = super().execute(action)
        if self.sensor_schedule:
            self.sensor_gap_m = self.sensor_schedule.pop(0)
        return result

    def completion_evidence(self, observation, step):
        measured = None if self.sensor_gap_m is None else self.sensor_gap_m < 0.002
        if self.completion == "stale":
            step += 1
        return GripperCompletionEvidence("test.jaw.measurement.v1", measured, step)

    def motion_declaration(self):
        axes = SemanticAxes((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 0))
        profiles = {
            "free": ServoLimits(0.02, 0.1, 0.002, 0.01, 3),
            "approach": ServoLimits(0.01, 0.05, 0.002, 0.01, 3),
            "precise": ServoLimits(0.005, 0.02, 0.002, 0.01, 3),
        }
        homes = {}
        if self.home:
            homes["eef_pose"] = HomeRoute(
                "eef_pose",
                "constructed.cpu.home.v1",
                "world",
                "eef_link",
                "test.geometry",
                tuple(
                    {"primary": PoseSnapshot((x, 0, 0.8), ToolOrientation((1, 0, 0), (0, 1, 0)))}
                    for x in (0.02, 0.04)
                ),
                required_checks=self.checks,
            )
        geometry = replace(X5_GRASP_GEOMETRY, arm_names=("primary",))
        return MotionDeclaration(
            MotionContract(
                "test.policy.v1",
                ("primary",),
                profiles,
                frozenset({"reached", "max_steps", "gripper_done"}),
                gripper_completion_id="test.jaw.measurement.v1",
                homes=homes,
            ),
            {"eef_link": ControlPointContract("world", "eef_link", (0, 0, 0), axes)},
            self.generation,
            "test.robot",
            "test.geometry",
            geometry.orientation,
            completion_reader=self.completion_evidence,
        )


def arguments(**updates):
    return {
        "frame": "world",
        "control_point": "eef_link",
        "max_steps": 20,
        "waypoints": [{"mode": "relative", "offset_m": [0.02, 0, 0]}],
        "gripper_commands": {"primary": {"mode": "opening_fraction", "opening_fraction": 0.75}},
        "profile": "precise",
        "until": "reached",
        **updates,
    }


def invoke(tool, args=None, *, context=None):
    response = tool.execute(
        ToolRequest("policy", "act", args or arguments()),
        context or ExecutionContext(session_id="test"),
    )
    return response, json.loads(response.stdout)


def recovery(target="previous", **updates):
    return {
        "frame": "world",
        "control_point": "eef_link",
        "max_steps": 20,
        "profile": "precise",
        "recover": target,
        **updates,
    }


def environment(backend, *, enabled=True, max_steps=50):
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask("task", "fake", "move", "test"),
        reset_context=EpisodeResetContext("policy", 0, 0),
    )
    handlers = build_robotics_tool_executors(
        episode=episode, tool_ids=("act",), act_motion_policies=enabled
    )
    executor = RoboticsToolExecutor(handlers, enforce_action_capabilities=True)
    env = RobotEnvironment(
        episode=episode,
        instruction="move",
        task_id="task",
        benchmark="fake",
        tool_bridge=ExecutorToolBridge(executor, allowed_tool_ids=("act",)),
        catalog=ToolCatalog((ACT_SPEC,)),
        finish_tool_id=None,
        max_episode_steps=max_steps,
        act_motion_policies=enabled,
    )
    env.init(EnvironmentContext(session_id="policy", actor="operator", user_prompt="move"))
    return env, handlers["act"]


@pytest.mark.parametrize(
    "profile,bound,count", [("free", 0.02, 1), ("approach", 0.01, 2), ("precise", 0.005, 4)]
)
def test_declared_profiles_actual_environment_path_and_ack_count(profile, bound, count):
    backend = PolicyServo()
    env, _ = environment(backend)
    try:
        assert set(env.tool_specs()[0].parameters["properties"]["profile"]["enum"]) == {
            "free",
            "approach",
            "precise",
        }
        result = json.loads(env.step(packet(arguments(profile=profile))).observation)["tool"][
            "result"
        ]
        assert result["reached"] and result["criterion_satisfied"]
        assert result["simulator_steps_executed"] == len(backend.calls) == count
        assert all(abs(row[0] * 0.05) <= bound + 1e-12 for row in backend.calls)
        assert all(row[-1] == 0.75 for row in backend.calls)
        assert env.execution_evidence["turns"][-1]["structured_turns_after"] == 1
    finally:
        env.close()


def test_max_steps_holds_after_arrival_without_stall_or_task_success_claim():
    backend = PolicyServo()
    tool = MotionPolicyActTools(_episode(backend))
    response, result = invoke(
        tool,
        arguments(
            until="max_steps", max_steps=5, waypoints=[{"mode": "relative", "offset_m": [0, 0, 0]}]
        ),
    )
    assert response.exit_code == 0 and result["criterion_satisfied"] is True
    assert result["stop_reason"] == "step_limit" and result["reached"]
    assert len(backend.calls) == result["simulator_steps_executed"] == 5
    assert result["motion_policy"]["task_success"] == "unknown"


def test_step_criterion_can_be_satisfied_while_pose_is_not_reached():
    backend = PolicyServo()
    response, result = invoke(
        MotionPolicyActTools(_episode(backend)),
        arguments(
            until="max_steps",
            max_steps=2,
            waypoints=[{"mode": "relative", "offset_m": [0.2, 0, 0]}],
        ),
    )
    assert response.exit_code == 0 and result["criterion_satisfied"] is True
    assert result["reached"] is False and result["simulator_steps_executed"] == 2


def test_gripper_done_consumes_provider_measurement_not_command_ack_alone():
    backend = PolicyServo()
    backend.sensor_schedule = [0.02, 0.001]
    response, result = invoke(
        MotionPolicyActTools(_episode(backend)),
        arguments(
            until="gripper_done",
            max_steps=5,
            waypoints=[{"mode": "relative", "offset_m": [0, 0, 0]}],
        ),
    )
    assert response.exit_code == 0 and result["criterion_satisfied"] is True
    assert result["stop_reason"] == "gripper_done" and len(backend.calls) == 2
    backend = PolicyServo()
    _, result = invoke(
        MotionPolicyActTools(_episode(backend)),
        arguments(
            until="gripper_done",
            max_steps=2,
            waypoints=[{"mode": "relative", "offset_m": [0, 0, 0]}],
        ),
    )
    assert result["criterion_satisfied"] is False and result["simulator_steps_executed"] == 2


@pytest.mark.parametrize(
    "kind,code",
    [("unknown", "gripper_measurement_unavailable"), ("stale", "stale_gripper_evidence")],
)
def test_missing_or_stale_completion_is_unknown_and_dispatches_zero(kind, code):
    backend = PolicyServo(completion=kind)
    if kind == "unknown":
        backend.sensor_gap_m = None
    response, result = invoke(
        MotionPolicyActTools(_episode(backend)), arguments(until="gripper_done")
    )
    assert response.exit_code and result["criterion_satisfied"] is None
    assert result["stop_reason"] == code and backend.calls == []


def test_recovery_requires_first_non_recovery_ack_then_preserves_current_raw_command():
    backend = PolicyServo()
    episode = _episode(backend)
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [0.4]}))
    tool = MotionPolicyActTools(episode)
    before = len(backend.calls)
    _, result = invoke(tool, recovery())
    assert result["code"] == "previous_pose_unavailable" and len(backend.calls) == before
    _, checked = invoke(tool, arguments(check_only=True))
    assert checked["check_only"] and len(backend.calls) == before
    _, result = invoke(tool, recovery())
    assert result["code"] == "previous_pose_unavailable"
    _, first = invoke(tool)
    assert first["reached"] and backend.pos[0] > 0.015
    _, back = invoke(tool, recovery())
    assert back["reached"] and backend.pos[0] == pytest.approx(0, abs=0.002)
    assert episode.native_gripper_commands() == {"primary": 0.75}
    assert all(row[-1] == 0.75 for row in backend.calls[before:])
    _, again = invoke(tool, recovery())
    assert again["reached"] and again["simulator_steps_executed"] == 0


def test_external_ack_invalidates_previous_bookmark():
    backend = PolicyServo()
    episode = _episode(backend)
    tool = MotionPolicyActTools(episode)
    invoke(tool)
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [0.4]}))
    before = len(backend.calls)
    _, result = invoke(tool, recovery())
    assert result["code"] == "previous_pose_unavailable" and len(backend.calls) == before


def test_zero_native_noop_does_not_replace_pre_tool_bookmark():
    backend = PolicyServo()
    tool = MotionPolicyActTools(_episode(backend))
    invoke(tool)
    _, noop = invoke(tool, arguments(waypoints=[{"mode": "relative", "offset_m": [0, 0, 0]}]))
    assert noop["simulator_steps_executed"] == 0
    _, result = invoke(tool, recovery())
    assert result["reached"] and backend.pos[0] == pytest.approx(0, abs=0.002)


def test_mid_second_waypoint_cancel_is_not_masked_by_first_satisfied_stage():
    backend = PolicyServo()
    tool = MotionPolicyActTools(_episode(backend), cancelled=lambda: len(backend.calls) >= 2)
    response, result = invoke(
        tool,
        arguments(
            waypoints=[
                {"mode": "relative", "offset_m": [0.005, 0, 0]},
                {"mode": "relative", "offset_m": [0.05, 0, 0]},
            ]
        ),
    )
    assert response.exit_code and result["stop_reason"] == "cancelled"
    assert result["criterion_satisfied"] is False and result["simulator_steps_executed"] == 2


def test_unknown_ack_has_three_valued_outcome_and_clears_recovery():
    class Lost(PolicyServo):
        def execute(self, action):
            super().execute(action)
            raise RuntimeError("private transport loss")

    backend = Lost()
    tool = MotionPolicyActTools(_episode(backend))
    response, result = invoke(tool)
    assert response.exit_code and result["progress_uncertain"]
    assert result["reached"] is None and result["criterion_satisfied"] is None
    assert "simulator_steps_executed" not in result and len(backend.calls) == 1
    _, second = invoke(tool, recovery())
    assert second["criterion_satisfied"] is None and len(backend.calls) == 1


def test_declared_home_route_shares_one_native_budget_and_current_raw_command():
    backend = PolicyServo(home=True)
    episode = _episode(backend)
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [0.4]}))
    tool = MotionPolicyActTools(episode)
    before = len(backend.calls)
    response, result = invoke(tool, recovery("home", profile="free", max_steps=1))
    assert response.exit_code and result["stop_reason"] == "step_limit"
    assert result["simulator_steps_executed"] == len(backend.calls) - before == 1
    assert episode.native_gripper_commands() == {"primary": 0.4}


def test_unverified_home_check_and_undeclared_home_are_zero_native_refusals():
    for backend, expected in [
        (PolicyServo(home=True, checks=frozenset({"joint_margin"})), "recovery_checks_unavailable"),
        (PolicyServo(), "unsupported_home"),
    ]:
        episode = _episode(backend)
        episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [0.4]}))
        before = len(backend.calls)
        response, result = invoke(MotionPolicyActTools(episode), recovery("home"))
        assert response.exit_code and result["code"] == expected and len(backend.calls) == before


def test_deadline_includes_policy_preparation_and_is_not_reset_at_waypoints():
    backend = PolicyServo()
    tool = MotionPolicyActTools(_episode(backend), clock=lambda: len(backend.calls) * 0.6)
    response, result = invoke(
        tool,
        arguments(
            waypoints=[
                {"mode": "relative", "offset_m": [0.005, 0, 0]},
                {"mode": "relative", "offset_m": [0.05, 0, 0]},
            ]
        ),
        context=ExecutionContext(session_id="deadline", timeout_s=1),
    )
    assert response.exit_code and result["stop_reason"] == "timeout"
    assert result["simulator_steps_executed"] == len(backend.calls) == 2


def test_new_generation_and_close_cannot_reuse_previous():
    backend = PolicyServo()
    tool = MotionPolicyActTools(_episode(backend))
    invoke(tool)
    backend.generation = "episode2"
    _, result = invoke(tool, recovery())
    assert result["code"] == "previous_pose_unavailable"
    before = len(backend.calls)
    tool.close()
    _, result = invoke(tool, recovery())
    assert result["code"] == "episode_closed" and len(backend.calls) == before


def test_profiles_do_not_require_semantic_axes_or_advertise_unavailable_recovery():
    class NoAxes(PolicyServo):
        def motion_declaration(self):
            declaration = super().motion_declaration()
            point = replace(declaration.control_points["eef_link"], semantic_axes=None)
            return replace(declaration, control_points={"eef_link": point})

    backend = NoAxes()
    env, _ = environment(backend)
    try:
        properties = env.tool_specs()[0].parameters["properties"]
        assert "profile" in properties and "recover" not in properties
        result = json.loads(env.step(packet(arguments())).observation)["tool"]["result"]
        assert result["reached"] and result["criterion_satisfied"]
    finally:
        env.close()


def test_tolerance_override_cannot_loosen_declared_profile():
    backend = PolicyServo()
    _, result = invoke(MotionPolicyActTools(_episode(backend)), arguments(tolerance_m=0.05))
    assert result["reached"] and len(backend.calls) == 4


def test_unqualified_profiles_until_and_missing_required_profile_refuse_zero_steps():
    from tests.unit.common.execution.tools.test_motion_act_consumer import DeclaredServo

    for update, code in [
        ({"profile": "precise"}, "unsupported_profile"),
        ({"until": "gripper_done"}, "unsupported_until"),
    ]:
        backend = DeclaredServo()
        args = arguments(**update)
        if "profile" not in update:
            args.pop("profile")
        response, result = invoke(MotionPolicyActTools(_episode(backend)), args)
        assert response.exit_code and result["code"] == code and backend.calls == []
    backend = PolicyServo()
    args = arguments(until="max_steps")
    args.pop("profile")
    _, result = invoke(MotionPolicyActTools(_episode(backend)), args)
    assert result["code"] == "profile_required" and backend.calls == []


@pytest.mark.parametrize("raise_after_step", [False, True])
def test_unexpected_native_progress_in_declaration_is_counted_and_aborts_admission(
    raise_after_step,
):
    class Advancing(PolicyServo):
        def motion_declaration(self):
            declaration = super().motion_declaration()
            self.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [0.4]}))
            if raise_after_step:
                raise RuntimeError("trusted provider failed after an unexpected step")
            return declaration

    backend = Advancing()
    response, result = invoke(MotionPolicyActTools(_episode(backend)))
    assert response.exit_code and result["code"] == "unexpected_native_progress"
    assert result["simulator_steps_executed"] == len(backend.calls) > 0
    assert result["criterion_satisfied"] is None


def test_backend_multiple_steps_are_rejected_before_public_ack_and_never_retried():
    class Burst(PolicyServo):
        def execute(self, action):
            super().execute(action)
            return super().execute(action)

    backend = Burst()
    tool = MotionPolicyActTools(_episode(backend))
    response, result = invoke(tool, arguments(max_steps=1))
    assert response.exit_code and result["stop_reason"] == "execution_uncertain"
    assert result["criterion_satisfied"] is None and result["progress_uncertain"]
    assert "simulator_steps_executed" not in result and len(backend.calls) == 2
    _, second = invoke(tool, recovery())
    assert second["criterion_satisfied"] is None and len(backend.calls) == 2


def test_terminal_stop_preempts_pose_completion_without_profile():
    class Terminal(PolicyServo):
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
    args = arguments()
    args.pop("profile")
    response, result = invoke(MotionPolicyActTools(_episode(backend)), args)
    assert response.exit_code and result["stop_reason"] == "episode_terminal"
    assert result["reached"] is True and result["criterion_satisfied"] is False
    assert len(backend.calls) == 1


@pytest.mark.parametrize("until,steps", [("max_steps", 3), ("gripper_done", 2)])
def test_until_actual_environment_path_preserves_native_budget_and_public_receipt(until, steps):
    backend = PolicyServo()
    backend.sensor_schedule = [0.02, 0.001]
    env, _ = environment(backend)
    try:
        transition = env.step(
            packet(
                arguments(
                    until=until,
                    max_steps=3,
                    waypoints=[{"mode": "relative", "offset_m": [0, 0, 0]}],
                )
            )
        )
        receipt = json.loads(transition.observation)["tool"]["result"]
        assert receipt["criterion_satisfied"] is True
        assert receipt["simulator_steps_executed"] == len(backend.calls) == steps
        assert env.execution_evidence["turns"][-1]["episode_steps_after"] == steps
    finally:
        env.close()


def test_previous_actual_environment_path_reuses_bookmark_and_current_gripper_command():
    backend = PolicyServo()
    env, _ = environment(backend)
    try:
        env.step(packet(arguments(), "first-motion"))
        before = len(backend.calls)
        transition = env.step(packet(recovery(), "return-previous"))
        receipt = json.loads(transition.observation)["tool"]["result"]
        assert receipt["reached"] and receipt["criterion_satisfied"]
        assert receipt["simulator_steps_executed"] == len(backend.calls) - before
        assert backend.pos[0] == pytest.approx(0, abs=0.002)
        assert env._episode.native_gripper_commands() == {"primary": 0.75}
        assert env.execution_evidence["turns"][-1]["structured_turns_after"] == 2
    finally:
        env.close()


def test_named_numeric_backend_profile_and_previous_hold_other_effector(tmp_path):
    from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
    from alphaapollo.tool_execution.workspace import ArtifactStore
    from tests.unit.common.execution.robotics.test_robodojo_backend import task
    from tests.unit.common.execution.tools.test_robotics_act_typed_grippers import NumericRPC

    class DeclaredNamed(RoboDojoBackend):
        def motion_declaration(self):
            axes = SemanticAxes((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 0))
            return MotionDeclaration(
                MotionContract(
                    "constructed.named.policy",
                    ("left", "right"),
                    {"free": ServoLimits(0.02, 0.1, 0.001, 0.01)},
                    frozenset({"reached"}),
                ),
                {
                    "eef_link": ControlPointContract(
                        "environment_origin", "eef_link", (0, 0, 0), axes
                    )
                },
                self._episode_id,
                "constructed.named",
                "constructed.geometry",
                X5_GRASP_GEOMETRY.orientation,
            )

    rpc = NumericRPC()
    store = ArtifactStore(tmp_path / "artifacts")
    backend = DeclaredNamed(client=rpc, artifact_store=store)
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("named", 3, 7)
    )
    handlers = build_robotics_tool_executors(
        episode=episode, tool_ids=("act",), act_motion_policies=True
    )
    env = RobotEnvironment(
        episode=episode,
        instruction="build the tower",
        task_id="tower-3",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(handlers, enforce_action_capabilities=True),
            allowed_tool_ids=("act",),
        ),
        catalog=ToolCatalog((ACT_SPEC,)),
        finish_tool_id=None,
        load_artifact=store.get,
        max_episode_steps=20,
        act_motion_policies=True,
    )
    env.init(
        EnvironmentContext(session_id="named", actor="operator", user_prompt="build the tower")
    )
    initial = episode.observe()
    try:
        args = arguments(
            frame="environment_origin",
            arm="left",
            profile="free",
            waypoints=[{"mode": "relative", "offset_m": [0.04, 0, 0]}],
            gripper_commands={
                "left": {"mode": "opening_fraction", "opening_fraction": 0.4},
                "right": {"mode": "opening_fraction", "opening_fraction": 0.75},
            },
        )
        first = json.loads(env.step(packet(args, "named-move")).observation)["tool"]["result"]
        assert first["reached"] and first["simulator_steps_executed"] == 2
        restored = env.step(
            packet(
                recovery(frame="environment_origin", arm="left", profile="free"), "named-previous"
            )
        )
        result = json.loads(restored.observation)["tool"]["result"]
        assert result["reached"] and result["simulator_steps_executed"] == 2
        final = episode.observe()
        assert final.arms["left"].end_effector_position_m == pytest.approx(
            initial.arms["left"].end_effector_position_m
        )
        assert (
            final.arms["right"].end_effector_position_m
            == initial.arms["right"].end_effector_position_m
        )
        assert episode.native_gripper_commands() == {"left": 0.4, "right": 0.75}
        assert all(op != "eef_joint_target" for op, _ in rpc.calls)
    finally:
        env.close()


def test_concurrent_request_cannot_mutate_active_admission_or_native_budget():
    import threading

    entered, released = threading.Event(), threading.Event()

    class Blocking(PolicyServo):
        def execute(self, action):
            if not self.calls:
                entered.set()
                assert released.wait(5)
            return super().execute(action)

    backend = Blocking()
    tool = MotionPolicyActTools(_episode(backend))
    results = []
    thread = threading.Thread(target=lambda: results.append(invoke(tool)))
    thread.start()
    try:
        assert entered.wait(5)
        response, rejected = invoke(tool, recovery())
        assert response.exit_code and rejected["code"] == "motion_admission_in_progress"
        assert rejected["simulator_steps_executed"] == 0 and backend.calls == []
        with pytest.raises(ValueError, match="motion_admission_in_progress"):
            tool.resynchronize_recovery()
    finally:
        released.set()
        thread.join(5)
    assert not thread.is_alive() and results[0][1]["reached"]
    _, restored = invoke(tool, recovery())
    assert restored["reached"] and backend.pos[0] == pytest.approx(0, abs=0.002)


@pytest.mark.parametrize(
    "evidence_kind,expected",
    [
        ("positive", None),
        ("negative", "recovery_check_failed"),
        ("unknown", "recovery_checks_unavailable"),
        ("stale", "recovery_checks_unavailable"),
        ("untyped-negative-map", "recovery_checks_unavailable"),
    ],
)
def test_home_online_checks_require_typed_bound_positive_evidence(evidence_kind, expected):
    class Checked(PolicyServo):
        def motion_declaration(self):
            declaration = super().motion_declaration()

            def checked(home, observation):
                if evidence_kind == "untyped-negative-map":
                    return {"joint_margin": False}
                value = {"positive": True, "negative": False, "unknown": None, "stale": True}[
                    evidence_kind
                ]
                return RecoveryCheckEvidence(
                    home.qualification_id,
                    declaration.geometry_identity,
                    "world",
                    "eef_link",
                    len(self.calls) + (1 if evidence_kind == "stale" else 0),
                    {"joint_margin": value},
                )

            return replace(declaration, recovery_check_reader=checked)

    backend = Checked(home=True, checks=frozenset({"joint_margin"}))
    episode = _episode(backend)
    episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [0.4]}))
    before = len(backend.calls)
    response, result = invoke(MotionPolicyActTools(episode), recovery("home", profile="free"))
    if expected is None:
        assert response.exit_code == 0 and result["criterion_satisfied"]
        assert result["motion_policy"]["recovery_qualification_id"] == "constructed.cpu.home.v1"
        assert result["motion_policy"]["verified_recovery_checks"] == ["joint_margin"]
        assert len(backend.calls) - before == 2
    else:
        assert response.exit_code and result["code"] == expected
        assert len(backend.calls) == before


def test_declared_rotation_increment_and_previous_orientation_use_existing_native_mapping():
    import math

    backend = PolicyServo()
    tool = MotionPolicyActTools(_episode(backend))
    args = arguments(
        waypoints=[
            {
                "mode": "relative",
                "offset_m": [0, 0, 0],
                "quaternion_xyzw": [0, 0, math.sin(0.05), math.cos(0.05)],
            }
        ]
    )
    _, result = invoke(tool, args)
    assert result["reached"] and result["criterion_satisfied"]
    assert len(backend.calls) == 5 and backend.yaw == pytest.approx(0.1)
    assert all(abs(row[5] * 0.5) <= 0.02 + 1e-12 for row in backend.calls)
    _, restored = invoke(tool, recovery())
    assert restored["reached"] and backend.yaw == pytest.approx(0, abs=0.01)
    assert all(row[-1] == 0.75 for row in backend.calls)


def test_policy_bookmark_never_uses_a_control_point_different_from_native_executor():
    class Mismatch(PolicyServo):
        def motion_declaration(self):
            declaration = super().motion_declaration()
            point = replace(declaration.control_points["eef_link"], tool_point_local_m=(0.1, 0, 0))
            return replace(declaration, control_points={"eef_link": point})

    backend = Mismatch()
    response, result = invoke(MotionPolicyActTools(_episode(backend)))
    assert response.exit_code and result["code"] == "unsupported_control_point"
    assert backend.calls == [] and result["simulator_steps_executed"] == 0


def test_reference_provider_cannot_hide_native_progress_behind_a_refusal():
    backend = PolicyServo()
    episode = _episode(backend)

    def resolve(ref_id, observation):
        episode.execute(RobotAction(kind="continuous", arguments={"values": [0] * 6 + [0.4]}))
        raise ValueError("trusted resolver failed")

    tool = MotionPolicyActTools(episode, ref_resolver=resolve)
    args = arguments(
        waypoints=[{"mode": "reference", "ref_id": "server-owned", "offset_m": [0, 0, 0]}]
    )
    response, result = invoke(tool, args)
    assert response.exit_code and result["code"] == "unexpected_native_progress"
    assert result["simulator_steps_executed"] == len(backend.calls) == 1
    assert result["criterion_satisfied"] is None


@pytest.mark.parametrize(
    "mode,expected", [("neither", "invalid_arguments"), ("both", "conflicting_recovery_arguments")]
)
def test_compound_target_schema_has_explicit_zero_native_handler_refusal(mode, expected):
    backend = PolicyServo()
    env, _ = environment(backend)
    try:
        args = arguments()
        if mode == "neither":
            args.pop("waypoints")
        else:
            args["recover"] = "previous"
        transition = env.step(packet(args))
        result = json.loads(transition.observation)["tool"]["result"]
        assert result["code"] == expected and result["simulator_steps_executed"] == 0
        assert backend.calls == [] and transition.metadata["turns_used"] == 1
    finally:
        env.close()


def test_policy_schema_refuses_undeclared_backend_instead_of_advertising_a_dead_tool():
    from tests.unit.common.execution.tools.test_robotics_primitive_control import NativeServo

    backend = NativeServo()
    episode = _episode(backend)
    with pytest.raises(ValueError, match="backend declaration is absent"):
        policy_act_spec(ACT_SPEC, episode)
    assert backend.calls == []
