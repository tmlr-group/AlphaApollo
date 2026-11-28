"""Unit and integration tests for capability-level closed-loop workflow orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.workflow_control import (
    PROFILE_OPENING_VLA,
    PROFILE_PRECISION_CONTACT_HYBRID,
    PROFILE_RIGID_SEVERE_FALLBACK,
    PROFILE_SYMBOLIC_P1_ONLY,
    WORKFLOW_CLOSED_LOOP_PROTOCOL,
    WORKFLOW_HINTS_PROTOCOL,
    ClosedLoopWorkflowEnvironment,
    WorkflowControlConfig,
    WorkflowTelemetryController,
    classify_task_capability,
    parse_workflow_control_config,
)
from alphaapollo.domains.robotics.runtime import RobotAction
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ToolCatalog, ToolResponse
from tests.unit.common.execution.tools.test_default_toolset import _png, _scripted

_DETAIL_DESCRIPTIONS_PATH = (
    Path(__file__).resolve().parents[4]
    / "alphaapollo/domains/robotics/robodojo_detail_descriptions.json"
)
_OFFICIAL_DESCRIPTIONS: dict[str, str] = json.loads(
    _DETAIL_DESCRIPTIONS_PATH.read_text(encoding="utf-8")
)


# ---------------------------------------------------------------------------
# 1. Two-axis capability classification (all 42 RoboDojo tasks + OOD)
# ---------------------------------------------------------------------------


def test_capability_profile_partitions_all_42_official_tasks_without_task_names() -> None:
    assert len(_OFFICIAL_DESCRIPTIONS) == 42

    expected_opening_vla = {
        "align_blocks",
        "fold_clothes",
        "pour_balls_into_vase",
        "pour_liquid_into_cup",
        "push_T",
        "sweep_blocks",
    }
    expected_precision = {
        "build_tower",
        "deposit_coin",
        "fasten_screws",
        "hang_mugs",
        "insert_key",
        "insert_tubes",
        "make_toast",
        "plug_in_charger",
        "stack_blocks",
        "stack_bowls",
    }
    expected_symbolic = {
        "arrange_largest_number",
        "classify_objects",
        "classify_objects_by_language",
        "cover_blocks",
        "general_pickup",
        "imitate_sorting_sequence",
        "make_kong",
        "match_and_pick_from_conveyor",
        "pick_from_conveyor_by_image",
        "play_stacking_toy",
        "play_tic_tac_toe",
        "pour_by_language",
        "press_by_number",
        "solve_equation",
        "sort_nesting_dolls_by_size",
        "stack_blocks_by_language",
        "swap_T",
        "swap_blocks",
    }
    expected_rigid_fallback = {
        "fill_egg_holder",
        "fill_pen_holder",
        "organize_table",
        "pack_objects_into_box",
        "play_Xylophone",
        "put_bottles_into_dustbin",
        "store_laptop_and_headphones",
        "store_tools_in_toolbox",
    }

    for task_id, desc in _OFFICIAL_DESCRIPTIONS.items():
        cap = classify_task_capability(desc)
        if task_id in expected_opening_vla:
            assert cap.profile == PROFILE_OPENING_VLA, task_id
            assert cap.escalation_eligible is True
        elif task_id in expected_precision:
            assert cap.profile == PROFILE_PRECISION_CONTACT_HYBRID, task_id
            assert cap.escalation_eligible is True
        elif task_id in expected_symbolic:
            assert cap.profile == PROFILE_SYMBOLIC_P1_ONLY, task_id
            assert cap.escalation_eligible is False
        elif task_id in expected_rigid_fallback:
            assert cap.profile == PROFILE_RIGID_SEVERE_FALLBACK, task_id
            assert cap.escalation_eligible is True
        else:
            pytest.fail(f"Unexpected task_id {task_id}")


@pytest.mark.parametrize(
    ("instruction", "expected_profile", "expected_eligible"),
    [
        # Unseen OOD continuous surface contact -> opening_vla
        (
            "Wipe all crumbs off the glass counter using the sponge without lifting the mat.",
            PROFILE_OPENING_VLA,
            True,
        ),
        # Unseen OOD precision mating -> precision_contact_hybrid
        (
            "Insert the brass peg into the narrow socket until fully seated.",
            PROFILE_PRECISION_CONTACT_HYBRID,
            True,
        ),
        # Unseen OOD precision stacking -> precision_contact_hybrid
        (
            "Stack all wooden cylinders into one stable vertical tower, "
            "centering each upper piece.",
            PROFILE_PRECISION_CONTACT_HYBRID,
            True,
        ),
        # Unseen OOD symbolic + stacking -> symbolic_p1_only (must NOT blindly hand off!)
        (
            "Read the equation card on the desk and stack the matching blocks in descending order.",
            PROFILE_SYMBOLIC_P1_ONLY,
            False,
        ),
        # Unseen OOD general rigid pick-and-place -> rigid_p1_with_severe_fallback
        (
            "Pick up the ceramic vase and place it inside the wooden crate.",
            PROFILE_RIGID_SEVERE_FALLBACK,
            True,
        ),
        # Adversarial snake_case identifiers stripped -> pure symbolic
        (
            "fold_clothes build_tower_v2: Remember the color under each cup "
            "and recall it after covering.",
            PROFILE_SYMBOLIC_P1_ONLY,
            False,
        ),
    ],
)
def test_capability_profile_ood_bidirectional_and_adversarial(
    instruction: str,
    expected_profile: str,
    expected_eligible: bool,
) -> None:
    cap = classify_task_capability(instruction)
    assert cap.profile == expected_profile
    assert cap.escalation_eligible is expected_eligible


# ---------------------------------------------------------------------------
# 2. Closed-loop config parsing & workflow-hints compatibility
# ---------------------------------------------------------------------------


def test_workflow_config_parsing_closed_loop_and_hints() -> None:
    hints_cfg = parse_workflow_control_config({"enabled": True})
    assert hints_cfg == WorkflowControlConfig()
    assert hints_cfg.active_orchestration_enabled is False
    assert hints_cfg.protocol == WORKFLOW_HINTS_PROTOCOL
    assert "vla_escalation" not in hints_cfg.identity()

    closed_loop_cfg = parse_workflow_control_config(
        {
            "enabled": True,
            "vla_escalation": True,
            "active_stall_recovery": True,
            "vla_chunk_actions": 80,
            "max_escalations": 2,
            "max_stall_recoveries": 3,
        }
    )
    assert closed_loop_cfg is not None
    assert closed_loop_cfg.active_orchestration_enabled is True
    assert closed_loop_cfg.protocol == WORKFLOW_CLOSED_LOOP_PROTOCOL
    ident = closed_loop_cfg.identity()
    assert ident["protocol"] == WORKFLOW_CLOSED_LOOP_PROTOCOL
    assert ident["vla_escalation"] is True
    assert ident["active_stall_recovery"] is True
    assert ident["vla_chunk_actions"] == 80
    assert ident["max_escalations"] == 2
    assert ident["max_stall_recoveries"] == 3

    with pytest.raises(ValueError, match="vla_escalation must be a boolean"):
        parse_workflow_control_config({"enabled": True, "vla_escalation": "yes"})
    with pytest.raises(ValueError, match="vla_chunk_actions must be an integer"):
        parse_workflow_control_config({"enabled": True, "vla_chunk_actions": 5})
    with pytest.raises(ValueError, match="max_escalations must be an integer"):
        parse_workflow_control_config({"enabled": True, "max_escalations": 9})
    with pytest.raises(ValueError, match="max_stall_recoveries must be an integer"):
        parse_workflow_control_config({"enabled": True, "max_stall_recoveries": 0})


# ---------------------------------------------------------------------------
# 3. Helpers for live RobotEnvironment + ClosedLoopWorkflowEnvironment tests
# ---------------------------------------------------------------------------


class _ScriptedVLAExecutor:
    """Fake vla_act executor supporting terminal success, movement, or no-motion handback."""

    def __init__(
        self,
        episode: Any,
        *,
        step_shift_x_m: float = 0.04,
        steps_per_call: int = 2,
        on_step_callback: Any | None = None,
        stop_reason: str = "action_limit",
    ) -> None:
        self._episode = episode
        self._step_shift_x_m = step_shift_x_m
        self._steps_per_call = steps_per_call
        self._on_step_callback = on_step_callback
        self._stop_reason = stop_reason
        self.calls: list[dict[str, Any]] = []

    def execute(self, request: Any, _context: Any) -> ToolResponse:
        self.calls.append(dict(request.arguments))
        call_num = len(self.calls)
        executed = 0
        for step_idx in range(self._steps_per_call):
            if self._on_step_callback is not None:
                self._on_step_callback(call_num, step_idx)
            obs = self._episode.observe()
            targets = {}
            for arm in dt.ARMS:
                pos = list(obs.arms[arm].end_effector_position_m)
                if arm == "right":
                    pos[0] += self._step_shift_x_m
                targets[arm] = {
                    "position": pos,
                    "quaternion_xyzw": list(obs.arms[arm].end_effector_quaternion_xyzw),
                    "gripper_closed": False,
                }
            self._episode.execute(
                RobotAction(
                    kind="eef_pose",
                    arguments={"targets": targets},
                    provenance={"provider": "fake-vla"},
                )
            )
            executed += 1
            if self._episode.status().done:
                break
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(
                {
                    "actions_executed": 0 if self._stop_reason == "no_motion" else executed,
                    "stop_reason": (
                        "episode_ended" if self._episode.status().done else self._stop_reason
                    ),
                }
            ),
            exit_code=0,
        )


def _make_closed_loop_env(
    tmp_path: Path,
    *,
    task_id: str,
    instruction: str,
    config: WorkflowControlConfig,
    vla: Any | None = None,
    max_episode_steps: int = 400,
    max_turns: int | None = 20,
    load_artifact: Any | None = None,
) -> tuple[ClosedLoopWorkflowEnvironment, RobotEnvironment, Any]:
    _rpc, episode = _scripted(tmp_path)
    toolset = dt.DefaultToolset(
        episode,
        vla=vla,
        vla_task_instruction=instruction if vla is not None else None,
    )
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    specs = (
        (*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)
        if vla is not None
        else (*dt.TOOL_SPECS, dt.FINISH_SPEC)
    )
    robot = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(instruction),
        task_id=task_id,
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog(specs),
        max_episode_steps=max_episode_steps,
        max_turns=max_turns,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=load_artifact or (lambda _ref, _png=png: _png),
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot.configure_workflow_control(config)
    wrapped = ClosedLoopWorkflowEnvironment(robot, robot=robot)
    return wrapped, robot, episode


# ---------------------------------------------------------------------------
# 4. Direction A: Bounded VLA escalation, safe handoff, progress check & handback
# ---------------------------------------------------------------------------


def test_closed_loop_precision_contact_safe_handoff_and_vla_handback(tmp_path: Path) -> None:
    """On precision_contact_hybrid (OOD stack_blocks), repeated open-loop faults trigger
    safe release/clear -> bounded vla_act -> clean handback with fresh images & preserved call_id.
    """
    cfg = WorkflowControlConfig(
        vla_escalation=True,
        active_stall_recovery=False,
        vla_chunk_actions=50,
        max_escalations=1,
    )
    sub = tmp_path / "handback"
    sub.mkdir()
    _rpc, episode = _scripted(sub)
    # VLA runs 1 chunk then reports no_motion -> immediately hands back to P1.
    vla = _ScriptedVLAExecutor(
        episode, step_shift_x_m=0.0, steps_per_call=1, stop_reason="no_motion"
    )
    toolset = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="stack blocks")
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    instruction = _OFFICIAL_DESCRIPTIONS["stack_blocks"]
    robot = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(instruction),
        task_id="stack_blocks",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=400,
        max_turns=10,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref, _png=png: _png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot.configure_workflow_control(cfg)
    env = ClosedLoopWorkflowEnvironment(robot, robot=robot)
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-handback",
                actor="solver",
                task_id="stack_blocks",
                user_prompt=dt.task_message(instruction),
                task_payload={},
            )
        )
        assert robot._workflow_control.capability_profile.profile == (
            PROFILE_PRECISION_CONTACT_HYBRID
        )

        # Trigger 4 missed grasps (fault_trigger_threshold=4 for precision_contact_hybrid).
        last_tr = None
        for idx in range(4):
            last_tr = env.step(
                {
                    "id": f"agent-call-{idx + 1}",
                    "type": "function",
                    "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
                }
            )

        assert last_tr is not None
        assert last_tr.done is False
        # Agent turns stayed at 4 (synthetic closed-loop prep + vla_act use consume_turn=False).
        assert robot._turns_used == 4
        # VLA ran 1 chunk and stopped immediately on no_motion; DefaultToolset accepted
        # the gated vla_act schema (no extra instruction arg) and injected its own instruction.
        assert len(vla.calls) == 1
        assert vla.calls[0]["instruction"] == "stack blocks"

        obs = json.loads(last_tr.observation)
        assert obs["workflow_closed_loop"]["action"] == "vla_escalation_handback"
        assert obs["workflow_closed_loop"]["stop_reason"] == "vla_no_motion"
        assert obs["workflow_closed_loop"]["chunks"] == 1
        # DefaultToolset budget projection stays fresh after handback (not pre-escalation!).
        assert obs["steps_remaining"] == robot._remaining_steps()
        assert last_tr.metadata["observation"]["workflow_closed_loop"]["action"] == (
            "vla_escalation_handback"
        )
        # Safe release opened the closed gripper before calling vla_act!
        assert any(p.startswith("release(") for p in obs["workflow_closed_loop"]["prep"])

        # Continuation feedback stays bound to the Agent's exact triggering call_id!
        assert robot._feedback is not None
        assert robot._feedback.call_id == "agent-call-4"
        assert len(robot._feedback.image_blocks) > 0

        wc_ev = robot.execution_evidence["workflow_control"]
        assert wc_ev["version"] == WORKFLOW_CLOSED_LOOP_PROTOCOL
        assert wc_ev["counts"]["vla_escalations"] == 1
        assert wc_ev["counts"]["vla_escalation_chunks"] == 1
        assert wc_ev["counts"]["vla_handbacks"] == 1
        # Orchestrated vla_act chunks are counted in vla_escalation_chunks, not vla_bypassed.
        assert wc_ev["counts"]["vla_bypassed"] == 0
        assert wc_ev["capability_profile"]["profile"] == PROFILE_PRECISION_CONTACT_HYBRID
    finally:
        env.close()
        episode.close()


def test_closed_loop_symbolic_task_never_triggers_vla_escalation(tmp_path: Path) -> None:
    """Symbolic tasks (T3/T5/T10) MUST NEVER escalate to blind whole-task vla_act."""

    cfg = WorkflowControlConfig(
        vla_escalation=True,
        active_stall_recovery=False,
        vla_chunk_actions=50,
    )
    for task_id in ("arrange_largest_number", "classify_objects", "cover_blocks"):
        sub = tmp_path / f"sym_{task_id}"
        sub.mkdir()
        _rpc, episode = _scripted(sub)
        vla = _ScriptedVLAExecutor(episode, steps_per_call=2)
        toolset = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="symbolic")
        executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
        png = _png()
        instruction = _OFFICIAL_DESCRIPTIONS[task_id]
        robot = RobotEnvironment(
            episode=episode,
            instruction=dt.task_message(instruction),
            task_id=task_id,
            benchmark="robodojo",
            tool_bridge=ExecutorToolBridge(
                RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
            ),
            catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
            max_episode_steps=400,
            max_turns=20,
            deadline_monotonic=None,
            tool_timeout_s=30,
            load_artifact=lambda _ref, _png=png: _png,
            toolset=toolset,
            toolset_finish_spec=dt.FINISH_SPEC,
        )
        robot.configure_workflow_control(cfg)
        env = ClosedLoopWorkflowEnvironment(robot, robot=robot)
        try:
            env.init(
                EnvironmentContext(
                    session_id=f"sym-{task_id}",
                    actor="solver",
                    task_id=task_id,
                    user_prompt=dt.task_message(instruction),
                    task_payload={},
                )
            )
            assert robot._workflow_control.capability_profile.profile == PROFILE_SYMBOLIC_P1_ONLY
            for idx in range(6):
                tr = env.step(
                    {
                        "id": f"sym-call-{idx}",
                        "type": "function",
                        "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
                    }
                )
                assert "workflow_closed_loop" not in json.loads(tr.observation)
            assert len(vla.calls) == 0
            assert robot.execution_evidence["workflow_control"]["counts"]["vla_escalations"] == 0
        finally:
            env.close()
            episode.close()


# ---------------------------------------------------------------------------
# 5. Direction B: Active stall safe-retreat & empty-arm singularity home reset
# ---------------------------------------------------------------------------


def test_closed_loop_active_stall_recovery_vertical_lift_and_home_reset_escalation() -> None:
    """Controller plans vertical_lift on 2 severe stalls, then home_reset if empty arm stalls
    again within the recovery window, and ignores closed-jaw button pressing (W6).
    """
    cfg = WorkflowControlConfig(vla_escalation=False, active_stall_recovery=True)
    ctrl = WorkflowTelemetryController(cfg)
    home_right = [0.0, -0.25, 0.35, 0.0, 0.0, 0.0]
    work_pose = [0.22, -0.15, 0.16, 0.0, 1.5708, 0.0]
    ctrl.reset(
        instruction=_OFFICIAL_DESCRIPTIONS["classify_objects"],
        initial_arms={
            "left": {
                "pose": [0.0, 0.25, 0.35, 0, 0, 0],
                "home_pose": [0.0, 0.25, 0.35, 0.0, 0.0, 0.0],
                "opening_m": 0.08,
            },
            "right": {"pose": work_pose, "home_pose": home_right, "opening_m": 0.08},
        },
        max_episode_steps=1100,
    )

    # 2 consecutive severe stalls (>3cm) on open-gripper approach -> plans vertical_lift!
    for st in (20, 40):
        ctrl.after_tool(
            "move",
            {"targets": [{"arm": "right", "pose": [0.22, -0.15, 0.10, 0.0, 1.5708, 0.0]}]},
            {
                "stop_reason": "stalled",
                "steps_used": 20,
                "arms": {
                    "right": {
                        "pose": work_pose,
                        "opening_m": 0.08,
                        "position_error_m": 0.06,
                    }
                },
            },
            steps_used=st,
            remaining_steps=1100 - st,
        )

    plan1 = ctrl.plan_active_orchestration(steps_used=40, remaining_steps=1060, vla_available=True)
    assert plan1 is not None
    assert plan1["kind"] == "stall_recovery"
    assert plan1["arm"] == "right"
    assert plan1["mode"] == "vertical_lift"
    ctrl.record_stall_recovery(
        arm="right", mode="vertical_lift", steps_used=48, stop_reason="reached"
    )

    # Cooldown prevents immediate re-trigger.
    assert (
        ctrl.plan_active_orchestration(steps_used=55, remaining_steps=1045, vla_available=True)
        is None
    )

    # After 45-step cooldown but within 70-step window, empty arm stalls severely 2x again ->
    # escalates to singularity-free home_reset!
    for st in (95, 110):
        ctrl.after_tool(
            "move",
            {"targets": [{"arm": "right", "pose": [0.22, -0.15, 0.10, 0.0, 1.5708, 0.0]}]},
            {
                "stop_reason": "stalled",
                "steps_used": 15,
                "arms": {
                    "right": {
                        "pose": work_pose,
                        "opening_m": 0.08,
                        "position_error_m": 0.06,
                    }
                },
            },
            steps_used=st,
            remaining_steps=1100 - st,
        )
    plan2 = ctrl.plan_active_orchestration(steps_used=110, remaining_steps=990, vla_available=True)
    assert plan2 is not None
    assert plan2["kind"] == "stall_recovery"
    assert plan2["mode"] == "home_reset"
    # Full 6-DOF home_pose is preserved so empty-arm reset unwinds singular wrist pitch.
    assert plan2["home_pose"] == home_right
    # Stale stalls (older than 10 steps) must not fire on an unrelated arm's later turn.
    assert (
        ctrl.plan_active_orchestration(steps_used=130, remaining_steps=970, vla_available=True)
        is None
    )
    ctrl.record_stall_recovery(
        arm="right", mode="home_reset", steps_used=118, stop_reason="reached"
    )

    snap = ctrl.snapshot()
    assert snap["counts"]["stall_recoveries"] == 2
    assert snap["counts"]["home_resets"] == 1

    # W6 guard: closed-jaw pressing (opening_m=0.001, not holding) MUST NOT trigger recovery!
    ctrl_press = WorkflowTelemetryController(cfg)
    ctrl_press.reset(
        instruction="Press the red button three times.",
        initial_arms={
            "left": {
                "pose": [0.0, 0.25, 0.35, 0, 0, 0],
                "home_pose": [0.0, 0.25, 0.35],
                "opening_m": 0.08,
            },
            "right": {"pose": work_pose, "home_pose": home_right[:3], "opening_m": 0.001},
        },
        max_episode_steps=400,
    )
    for st in (10, 20, 30):
        ctrl_press.after_tool(
            "move",
            {"targets": [{"arm": "right", "pose": [0.22, -0.15, 0.10, 0.0, 1.5708, 0.0]}]},
            {
                "stop_reason": "stalled",
                "steps_used": 10,
                "arms": {
                    "right": {
                        "pose": work_pose,
                        "opening_m": 0.001,
                        "position_error_m": 0.05,
                    }
                },
            },
            steps_used=st,
            remaining_steps=400 - st,
        )
    assert (
        ctrl_press.plan_active_orchestration(
            steps_used=30, remaining_steps=370, vla_available=False
        )
        is None
    )

    # Holding-arm guard: active stall recovery MUST NEVER auto-lift an arm holding an object
    # (prevents ripping held covers/tiles off targets during tight placement contact stalls).
    ctrl_hold = WorkflowTelemetryController(cfg)
    ctrl_hold.reset(
        instruction=_OFFICIAL_DESCRIPTIONS["cover_blocks"],
        initial_arms={
            "left": {
                "pose": [0.0, 0.25, 0.35, 0, 0, 0],
                "home_pose": [0.0, 0.25, 0.35, 0, 0, 0],
                "opening_m": 0.08,
            },
            "right": {"pose": work_pose, "home_pose": home_right, "opening_m": 0.045},
        },
        max_episode_steps=800,
    )
    ctrl_hold.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"stop_reason": "reached", "arms": {"right": {"contact": True, "opening_m": 0.045}}},
        steps_used=10,
        remaining_steps=790,
    )
    for st in (25, 40):
        ctrl_hold.after_tool(
            "move",
            {"targets": [{"arm": "right", "pose": [0.22, -0.15, 0.10, 0.0, 1.5708, 0.0]}]},
            {
                "stop_reason": "stalled",
                "steps_used": 15,
                "arms": {
                    "right": {
                        "pose": work_pose,
                        "opening_m": 0.045,
                        "position_error_m": 0.05,
                    }
                },
            },
            steps_used=st,
            remaining_steps=800 - st,
        )
    assert (
        ctrl_hold.plan_active_orchestration(steps_used=40, remaining_steps=760, vla_available=False)
        is None
    )


@pytest.mark.parametrize("fail_after_motion", [False, True])
def test_closed_loop_live_stall_recovery_executes_move_without_consuming_agent_turn(
    tmp_path: Path, monkeypatch, fail_after_motion
) -> None:
    import base64
    from io import BytesIO

    from PIL import Image

    def current_frame(_ref):
        # Encode acknowledged steps so stale image feedback is detectable.
        buffer = BytesIO()
        Image.new("RGB", (640, 480), (robot._steps_used,) * 3).save(buffer, format="PNG")
        return buffer.getvalue()

    cfg = WorkflowControlConfig(vla_escalation=False, active_stall_recovery=True)
    env, robot, episode = _make_closed_loop_env(
        tmp_path,
        task_id="classify_objects",
        instruction=_OFFICIAL_DESCRIPTIONS["classify_objects"],
        config=cfg,
        vla=None,
        max_episode_steps=200,
        max_turns=10,
        load_artifact=current_frame,
    )
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-stall-live",
                actor="solver",
                task_id="classify_objects",
                user_prompt=dt.task_message(_OFFICIAL_DESCRIPTIONS["classify_objects"]),
                task_payload={},
            )
        )
        # Prime controller with 2 recent severe stalls so the next step triggers recovery.
        pose = list(robot._workflow_control._arms["right"].pose)
        robot._workflow_control._arms["right"].consecutive_severe_stalls = 2
        robot._workflow_control._arms["right"].last_severe_stall_step = 1

        if fail_after_motion:

            def fail_record(**_kwargs):
                raise RuntimeError("post-motion recording failure")

            monkeypatch.setattr(robot._workflow_control, "record_stall_recovery", fail_record)

        tr = env.step(
            {
                "id": "agent-wait-1",
                "type": "function",
                "function": {"name": "wait", "arguments": json.dumps({"steps": 1})},
            }
        )
        assert tr.done is False
        assert robot._turns_used == 1  # Recovery move did NOT consume an agent turn!
        obs = json.loads(tr.observation)
        assert robot._steps_used > 1
        assert obs["steps_remaining"] == robot._remaining_steps()
        assert tr.metadata["episode_steps_used"] == robot._steps_used
        assert obs["arms"]["right"]["pose"][:3] == pytest.approx(
            dt.DefaultToolset._arm_pose(episode.observe(), "right")[:3], abs=0.001
        )
        assert robot._feedback is not None
        assert robot._feedback.call_id == "agent-wait-1"
        assert robot._feedback.observation_text == tr.observation
        images = [b for b in robot._feedback.image_blocks if b.get("type") == "image_url"]
        assert images
        for block in images:
            pixels = base64.b64decode(block["image_url"]["url"].split(",", 1)[1])
            with Image.open(BytesIO(pixels)) as image:
                assert image.getpixel((0, 0)) == (robot._steps_used,) * 3
        evidence = robot.execution_evidence["workflow_control"]
        if fail_after_motion:
            assert obs["workflow_closed_loop"]["action"] == "closed_loop_fail_open_handback"
            assert robot._workflow_control is None
            assert evidence["disabled_after_error"] is True
            assert evidence["errors"][0]["stage"] == "closed_loop_orchestrator"
        else:
            assert obs["workflow_closed_loop"]["action"] == "stall_vertical_lift"
            assert obs["workflow_closed_loop"]["arm"] == "right"
            assert evidence["counts"]["stall_recoveries"] == 1
        # Arm pose is finite & updated after lift.
        assert len(obs["arms"]["right"]["pose"]) == 6
        assert pose is not None
    finally:
        env.close()
        episode.close()


# ---------------------------------------------------------------------------
# 6. W7 Fail-Open safety on ClosedLoopWorkflowEnvironment
# ---------------------------------------------------------------------------


def test_closed_loop_orchestrator_fails_open_and_disables_control_plane_on_exception(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = WorkflowControlConfig(vla_escalation=True, active_stall_recovery=True)
    env, robot, episode = _make_closed_loop_env(
        tmp_path,
        task_id="build_tower",
        instruction=_OFFICIAL_DESCRIPTIONS["build_tower"],
        config=cfg,
        vla=None,
    )
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-fail-open",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(_OFFICIAL_DESCRIPTIONS["build_tower"]),
                task_payload={},
            )
        )

        def _boom(**kwargs: Any) -> Any:
            raise RuntimeError("orchestrator planning crash")

        monkeypatch.setattr(robot._workflow_control, "plan_active_orchestration", _boom)

        tr1 = env.step(
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
            }
        )
        tr2 = env.step(
            {
                "id": "call-2",
                "type": "function",
                "function": {"name": "release", "arguments": json.dumps({"arms": ["right"]})},
            }
        )
        assert tr1.done is False and tr2.done is False
        assert "stop_reason" in json.loads(tr1.observation)
        assert "stop_reason" in json.loads(tr2.observation)
        assert robot._workflow_control is None
        wc_ev = robot.execution_evidence["workflow_control"]
        assert wc_ev["disabled_after_error"] is True
        assert wc_ev["errors"][0]["stage"] == "closed_loop_orchestrator"
        assert wc_ev["errors"][0]["type"] == "RuntimeError"
    finally:
        env.close()
        episode.close()


# ---------------------------------------------------------------------------
# 7. Additional closed-loop edge cases: terminal VLA success, low-motion handback,
#    budget+release-cycle trigger, and builder wrapping contract
# ---------------------------------------------------------------------------


def test_closed_loop_vla_escalation_terminal_success_merges_outcome(tmp_path: Path) -> None:
    """When closed-loop vla_act solves the task, ClosedLoopWorkflowEnvironment merges terminal
    done=True, success=True cleanly onto the Agent's triggering transition.
    """
    cfg = WorkflowControlConfig(
        vla_escalation=True,
        active_stall_recovery=False,
        vla_chunk_actions=50,
        max_escalations=1,
    )
    sub = tmp_path / "term_success"
    sub.mkdir()
    rpc, episode = _scripted(sub)
    finish_next = {"flag": False}
    orig_request = rpc.request

    def _patched_request(op: str, **kwargs: Any) -> Any:
        reply = orig_request(op, **kwargs)
        if op == "chunk_step" and finish_next["flag"]:
            reply["steps"][0].update(terminated=True, truncated=False, success=True)
        return reply

    rpc.request = _patched_request  # type: ignore[method-assign]

    def _finish_on_first_vla(call_num: int, step_idx: int) -> None:
        if call_num == 1 and step_idx == 0:
            finish_next["flag"] = True

    vla = _ScriptedVLAExecutor(
        episode,
        step_shift_x_m=0.04,
        steps_per_call=2,
        on_step_callback=_finish_on_first_vla,
    )
    toolset = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="build tower")
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    instruction = _OFFICIAL_DESCRIPTIONS["build_tower"]
    robot = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(instruction),
        task_id="build_tower",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=400,
        max_turns=10,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref, _png=png: _png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot.configure_workflow_control(cfg)
    env = ClosedLoopWorkflowEnvironment(robot, robot=robot)
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-term-success",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(instruction),
                task_payload={},
            )
        )
        last_tr = None
        for idx in range(4):
            last_tr = env.step(
                {
                    "id": f"tower-call-{idx + 1}",
                    "type": "function",
                    "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
                }
            )
        assert last_tr is not None
        assert last_tr.done is True
        assert last_tr.success is True
        assert robot._turns_used == 4
        obs = json.loads(last_tr.observation)
        assert obs["workflow_closed_loop"]["action"] == "vla_escalation_completed"
        assert obs["workflow_closed_loop"]["stop_reason"] == "episode_ended"
        wc_ev = robot.execution_evidence["workflow_control"]
        assert wc_ev["counts"]["vla_escalations"] == 1
        assert wc_ev["counts"]["vla_handbacks"] == 0
    finally:
        env.close()
        episode.close()


def test_closed_loop_vla_escalation_low_displacement_hands_back_after_two_chunks(
    tmp_path: Path,
) -> None:
    """Two consecutive low-displacement (<2.5cm) VLA chunks stop early and hand back to P1."""
    cfg = WorkflowControlConfig(
        vla_escalation=True,
        active_stall_recovery=False,
        vla_chunk_actions=20,
        max_escalations=1,
    )
    sub = tmp_path / "low_disp"
    sub.mkdir()
    _rpc, episode = _scripted(sub)
    # 2 substeps x 0.002m = 0.004m per chunk (< 0.025m threshold).
    vla = _ScriptedVLAExecutor(
        episode, step_shift_x_m=0.002, steps_per_call=1, stop_reason="action_limit"
    )
    toolset = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="stack blocks")
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    instruction = _OFFICIAL_DESCRIPTIONS["stack_blocks"]
    robot = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(instruction),
        task_id="stack_blocks",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=400,
        max_turns=10,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref, _png=png: _png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot.configure_workflow_control(cfg)
    env = ClosedLoopWorkflowEnvironment(robot, robot=robot)
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-low-disp",
                actor="solver",
                task_id="stack_blocks",
                user_prompt=dt.task_message(instruction),
                task_payload={},
            )
        )
        last_tr = None
        for idx in range(4):
            last_tr = env.step(
                {
                    "id": f"disp-call-{idx + 1}",
                    "type": "function",
                    "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
                }
            )
        assert last_tr is not None
        assert last_tr.done is False
        obs = json.loads(last_tr.observation)
        assert obs["workflow_closed_loop"]["action"] == "vla_escalation_handback"
        assert obs["workflow_closed_loop"]["stop_reason"] == "vla_low_progress"
        assert obs["workflow_closed_loop"]["chunks"] == 2
        assert robot._feedback is not None
        assert robot._feedback.call_id == "disp-call-4"
    finally:
        env.close()
        episode.close()


def test_closed_loop_budget_release_cycle_trigger_catches_low_stall_topple_loop() -> None:
    """Precision-contact tasks cycling >=5 grasp/releases past 50% budget escalate at 0 stalls,
    while 3 clean placements at 35% budget (e.g. stack_blocks) are NEVER hijacked.
    """
    cfg = WorkflowControlConfig(vla_escalation=True, active_stall_recovery=False)
    ctrl = WorkflowTelemetryController(cfg)
    ctrl.reset(
        instruction=_OFFICIAL_DESCRIPTIONS["build_tower"],
        initial_arms={
            "left": {"pose": [0.0, 0.25, 0.35, 0, 0, 0], "opening_m": 0.08},
            "right": {"pose": [0.0, -0.25, 0.35, 0, 0, 0], "opening_m": 0.08},
        },
        max_episode_steps=1050,
    )
    # Bare releases without holding do not count as pick-and-place cycles.
    ctrl.after_tool(
        "release",
        {"arms": ["right"]},
        {"stop_reason": "reached", "arms": {"right": {"opening_m": 0.08}}},
        steps_used=20,
        remaining_steps=1030,
    )
    assert ctrl._open_loop_release_cycles == 0

    def _do_cycle(st: int) -> None:
        ctrl.after_tool(
            "grasp",
            {"arms": ["right"]},
            {
                "stop_reason": "reached",
                "arms": {"right": {"contact": True, "opening_m": 0.045}},
            },
            steps_used=st - 20,
            remaining_steps=1050 - (st - 20),
        )
        ctrl.after_tool(
            "release",
            {"arms": ["right"]},
            {"stop_reason": "reached", "arms": {"right": {"opening_m": 0.08}}},
            steps_used=st,
            remaining_steps=1050 - st,
        )

    # 3 clean placements at 35% budget MUST NOT hijack a healthy 3-object precision task!
    for st in (120, 240, 360):
        _do_cycle(st)
    assert ctrl._open_loop_release_cycles == 3
    assert (
        ctrl.plan_active_orchestration(steps_used=370, remaining_steps=680, vla_available=True)
        is None
    )

    # 4th grasp->release cycle past 35% budget (380/1050 = 36.2%) -> triggers escalation
    # with allow_vla_completion=True so progressing VLA is not killed mid-placement!
    _do_cycle(380)
    assert ctrl._open_loop_release_cycles == 4
    plan = ctrl.plan_active_orchestration(steps_used=380, remaining_steps=670, vla_available=True)
    assert plan is not None
    assert plan["kind"] == "vla_escalation"
    assert plan["trigger"] == "precision_contact_budget_cycle_stall"
    assert plan["profile"] == PROFILE_PRECISION_CONTACT_HYBRID
    assert plan["allow_vla_completion"] is True

    # Insufficient remaining steps (< VLA_ESCALATION_MIN_REMAINING_STEPS=120) must NOT escalate.
    assert (
        ctrl.plan_active_orchestration(steps_used=950, remaining_steps=100, vla_available=True)
        is None
    )

    # On rigid_p1_with_severe_fallback (allow_vla_completion=False), reserve 150 + 40 = 190
    # still blocks destructive 0-chunk escalations.
    ctrl_rigid = WorkflowTelemetryController(cfg)
    ctrl_rigid.reset(
        instruction=_OFFICIAL_DESCRIPTIONS["pack_objects_into_box"],
        initial_arms={
            "left": {"pose": [0.0, 0.25, 0.35, 0, 0, 0], "opening_m": 0.08},
            "right": {"pose": [0.0, -0.25, 0.35, 0, 0, 0], "opening_m": 0.08},
        },
        max_episode_steps=1050,
    )
    ctrl_rigid._open_loop_fault_score = 10
    ctrl_rigid._open_loop_stall_steps = 400
    assert (
        ctrl_rigid.plan_active_orchestration(
            steps_used=880, remaining_steps=170, vla_available=True
        )
        is None
    )
    plan_rigid = ctrl_rigid.plan_active_orchestration(
        steps_used=800, remaining_steps=250, vla_available=True
    )
    assert plan_rigid is not None
    assert plan_rigid["allow_vla_completion"] is False


def test_closed_loop_vla_escalation_survives_holding_interrupts_and_stops_on_timeout(
    tmp_path: Path,
) -> None:
    """Short DefaultToolset 'holding' stops consume step budget (not raw chunk count),
    while 'timeout' breaks immediately.
    """
    cfg = WorkflowControlConfig(
        vla_escalation=True,
        active_stall_recovery=False,
        vla_chunk_actions=20,
        max_escalations=1,
    )
    sub = tmp_path / "holding_loop"
    sub.mkdir()
    _rpc, episode = _scripted(sub)
    # Each call moves 0.04m (>= 2.5cm) and runs 10 steps, stopping with "holding" for calls 1..5
    # then returning "timeout" on call 6 -> proves >5 calls ran without premature abort AND
    # timeout breaks immediately.
    call_stops = ["holding", "holding", "holding", "holding", "holding", "timeout"]

    class _HoldingThenTimeoutVLA(_ScriptedVLAExecutor):
        def execute(self, request: Any, context: Any) -> ToolResponse:
            idx = len(self.calls)
            self._stop_reason = call_stops[min(idx, len(call_stops) - 1)]
            return super().execute(request, context)

    vla = _HoldingThenTimeoutVLA(episode, step_shift_x_m=0.04, steps_per_call=10)
    toolset = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="build tower")
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    instruction = _OFFICIAL_DESCRIPTIONS["build_tower"]
    robot = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(instruction),
        task_id="build_tower",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=600,
        max_turns=10,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref, _png=png: _png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot.configure_workflow_control(cfg)
    env = ClosedLoopWorkflowEnvironment(robot, robot=robot)
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-holding-loop",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(instruction),
                task_payload={},
            )
        )
        last_tr = None
        for idx in range(4):
            last_tr = env.step(
                {
                    "id": f"hold-call-{idx + 1}",
                    "type": "function",
                    "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
                }
            )
        assert last_tr is not None
        assert last_tr.done is False
        obs = json.loads(last_tr.observation)
        assert obs["workflow_closed_loop"]["chunks"] == 6
        assert obs["workflow_closed_loop"]["stop_reason"] == "vla_timeout"
        assert obs["steps_remaining"] == robot._remaining_steps()
    finally:
        env.close()
        episode.close()


def test_closed_loop_fail_open_preserves_terminal_transition_after_synthetic_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a synthetic closed-loop step ends the episode and a post-step hook raises, W7 fail-open
    MUST return done=True (never a stale done=False transition on a terminated RobotEnvironment).
    """
    cfg = WorkflowControlConfig(
        vla_escalation=True,
        active_stall_recovery=False,
        vla_chunk_actions=50,
        max_escalations=1,
    )
    sub = tmp_path / "fail_open_term"
    sub.mkdir()
    rpc, episode = _scripted(sub)
    finish_next = {"flag": False}
    orig_request = rpc.request

    def _patched_request(op: str, **kwargs: Any) -> Any:
        reply = orig_request(op, **kwargs)
        if op == "chunk_step" and finish_next["flag"]:
            reply["steps"][0].update(terminated=True, truncated=False, success=True)
        return reply

    rpc.request = _patched_request  # type: ignore[method-assign]

    vla = _ScriptedVLAExecutor(
        episode,
        step_shift_x_m=0.04,
        steps_per_call=1,
        on_step_callback=lambda c, s: finish_next.__setitem__("flag", True),
    )
    toolset = dt.DefaultToolset(episode, vla=vla, vla_task_instruction="build tower")
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    instruction = _OFFICIAL_DESCRIPTIONS["build_tower"]
    robot = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(instruction),
        task_id="build_tower",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=400,
        max_turns=10,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref, _png=png: _png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot.configure_workflow_control(cfg)
    env = ClosedLoopWorkflowEnvironment(robot, robot=robot)
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-fail-open-term",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(instruction),
                task_payload={},
            )
        )

        def _boom(**kwargs: Any) -> None:
            raise RuntimeError("post-terminal record crash")

        monkeypatch.setattr(robot._workflow_control, "record_vla_escalation", _boom)

        last_tr = None
        for idx in range(4):
            last_tr = env.step(
                {
                    "id": f"term-crash-{idx + 1}",
                    "type": "function",
                    "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
                }
            )
        assert last_tr is not None
        assert last_tr.done is True
        assert last_tr.success is True
        assert robot._workflow_control is None
        assert env.agent_exited("finished") is None
        wc_ev = robot.execution_evidence["workflow_control"]
        assert wc_ev["disabled_after_error"] is True
        assert wc_ev["errors"][0]["stage"] == "closed_loop_orchestrator"
    finally:
        env.close()
        episode.close()


def test_closed_loop_precision_contact_clean_opening_vla_and_ood_handback(tmp_path: Path) -> None:
    """On precision_contact_hybrid, a zero-step Turn 1 (e.g. locate) launches VLA from the
    untouched initial scene: solves in 1 turn when VLA succeeds, or immediately hands back
    to P1 with ~full budget when VLA reports no_motion on an unseen OOD task.
    """
    cfg = WorkflowControlConfig(
        vla_escalation=True,
        active_stall_recovery=False,
        vla_chunk_actions=100,
        max_escalations=1,
    )
    # Subcase A: VLA succeeds from clean initial state in 1 Agent turn.
    sub_a = tmp_path / "clean_ok"
    sub_a.mkdir()
    rpc_a, ep_a = _scripted(sub_a)
    finish_a = {"flag": False}
    orig_req_a = rpc_a.request

    def _patched_a(op: str, **kwargs: Any) -> Any:
        reply = orig_req_a(op, **kwargs)
        if op == "chunk_step" and finish_a["flag"]:
            reply["steps"][0].update(terminated=True, truncated=False, success=True)
        return reply

    rpc_a.request = _patched_a  # type: ignore[method-assign]
    vla_a = _ScriptedVLAExecutor(
        ep_a,
        step_shift_x_m=0.04,
        steps_per_call=2,
        on_step_callback=lambda c, s: finish_a.__setitem__("flag", True),
    )
    toolset_a = dt.DefaultToolset(ep_a, vla=vla_a, vla_task_instruction="build tower")
    executors_a = {tid: toolset_a for tid in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    instruction = _OFFICIAL_DESCRIPTIONS["build_tower"]
    robot_a = RobotEnvironment(
        episode=ep_a,
        instruction=dt.task_message(instruction),
        task_id="build_tower",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors_a), allowed_tool_ids=tuple(executors_a)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=1050,
        max_turns=10,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref, _png=png: _png,
        toolset=toolset_a,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot_a.configure_workflow_control(cfg)
    env_a = ClosedLoopWorkflowEnvironment(robot_a, robot=robot_a)
    try:
        env_a.init(
            EnvironmentContext(
                session_id="closed-loop-clean-ok",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(instruction),
                task_payload={},
            )
        )
        # Turn 1: zero-step tool (observe) keeps physical scene 100% untouched.
        tr_a = env_a.step(
            {
                "id": "clean-call-1",
                "type": "function",
                "function": {"name": "observe", "arguments": "{}"},
            }
        )
        assert tr_a.done is True
        assert tr_a.success is True
        assert robot_a._turns_used == 1
        obs_a = json.loads(tr_a.observation)
        assert obs_a["workflow_closed_loop"]["trigger"] == "precision_contact_clean_opening_vla"
        assert obs_a["workflow_closed_loop"]["prep"] == []  # Arms already open & at home!
    finally:
        env_a.close()
        ep_a.close()

    # Subcase B: OOD precision task where VLA reports no_motion -> fast handback to P1.
    sub_b = tmp_path / "clean_ood_hb"
    sub_b.mkdir()
    _rpc_b, ep_b = _scripted(sub_b)
    vla_b = _ScriptedVLAExecutor(
        ep_b, step_shift_x_m=0.0, steps_per_call=1, stop_reason="no_motion"
    )
    toolset_b = dt.DefaultToolset(ep_b, vla=vla_b, vla_task_instruction="insert brass peg")
    executors_b = {tid: toolset_b for tid in dt.EXECUTABLE_TOOL_IDS}
    ood_inst = "Insert the brass peg into the narrow socket until fully seated."
    robot_b = RobotEnvironment(
        episode=ep_b,
        instruction=dt.task_message(ood_inst),
        task_id="ood_insert_peg",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors_b), allowed_tool_ids=tuple(executors_b)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=600,
        max_turns=10,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref, _png=png: _png,
        toolset=toolset_b,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    robot_b.configure_workflow_control(cfg)
    env_b = ClosedLoopWorkflowEnvironment(robot_b, robot=robot_b)
    try:
        env_b.init(
            EnvironmentContext(
                session_id="closed-loop-clean-ood-hb",
                actor="solver",
                task_id="ood_insert_peg",
                user_prompt=dt.task_message(ood_inst),
                task_payload={},
            )
        )
        tr_b = env_b.step(
            {
                "id": "ood-call-1",
                "type": "function",
                "function": {"name": "observe", "arguments": "{}"},
            }
        )
        assert tr_b.done is False
        assert robot_b._turns_used == 1
        obs_b = json.loads(tr_b.observation)
        assert obs_b["workflow_closed_loop"]["action"] == "vla_escalation_handback"
        assert obs_b["workflow_closed_loop"]["stop_reason"] == "vla_no_motion"
        assert obs_b["steps_remaining"] >= 590  # Virtually full budget returned to P1!
        assert robot_b._feedback is not None
        assert robot_b._feedback.call_id == "ood-call-1"
    finally:
        env_b.close()
        ep_b.close()


def test_closed_loop_symbolic_tasks_match_baseline_byte_for_byte(tmp_path: Path) -> None:
    """Closed loop (vla_escalation=True, passive guards=False, active_stall_recovery=False)
    produces byte-for-byte identical observations on symbolic tasks (T3/T5/T10) compared to
    Workflow OFF baseline: 0 pushes, 0 unrequested moves, 0 vla_act calls.
    """
    closed_loop_cfg = parse_workflow_control_config(
        {
            "enabled": True,
            "empty_carry_guard": False,
            "motion_fault_guard": False,
            "defer_guard": False,
            "empty_transit_guard": False,
            "vla_escalation": True,
            "active_stall_recovery": False,
            "vla_chunk_actions": 100,
            "max_escalations": 1,
        }
    )
    assert closed_loop_cfg is not None
    assert closed_loop_cfg.active_orchestration_enabled is True
    assert closed_loop_cfg.protocol == WORKFLOW_CLOSED_LOOP_PROTOCOL

    for task_id in ("arrange_largest_number", "classify_objects", "cover_blocks"):
        instruction = _OFFICIAL_DESCRIPTIONS[task_id]
        obs_by_mode: dict[str, list[str]] = {"off": [], "closed_loop": []}
        for mode in ("off", "closed_loop"):
            sub = tmp_path / f"parity_{task_id}_{mode}"
            sub.mkdir()
            _rpc, episode = _scripted(sub)
            vla = _ScriptedVLAExecutor(episode, steps_per_call=2)
            toolset = dt.DefaultToolset(episode, vla=vla, vla_task_instruction=task_id)
            executors = {tid: toolset for tid in dt.EXECUTABLE_TOOL_IDS}
            png = _png()
            robot = RobotEnvironment(
                episode=episode,
                instruction=dt.task_message(instruction),
                task_id=task_id,
                benchmark="robodojo",
                tool_bridge=ExecutorToolBridge(
                    RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
                ),
                catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
                max_episode_steps=400,
                max_turns=20,
                deadline_monotonic=None,
                tool_timeout_s=30,
                load_artifact=lambda _ref, _png=png: _png,
                toolset=toolset,
                toolset_finish_spec=dt.FINISH_SPEC,
            )
            env: Any = robot
            if mode == "closed_loop":
                robot.configure_workflow_control(closed_loop_cfg)
                env = ClosedLoopWorkflowEnvironment(robot, robot=robot)
            try:
                env.init(
                    EnvironmentContext(
                        session_id=f"parity-{task_id}-{mode}",
                        actor="solver",
                        task_id=task_id,
                        user_prompt=dt.task_message(instruction),
                        task_payload={},
                    )
                )
                # Exercise missed grasps, empty carries, releases, and waits that previously
                # triggered workflow-hint pushes or active stall recovery.
                actions = [
                    ("grasp", {"arms": ["right"]}),
                    ("grasp", {"arms": ["right"]}),
                    ("grasp", {"arms": ["right"]}),
                    ("release", {"arms": ["right"]}),
                    ("wait", {"steps": 2}),
                ]
                for idx, (tool_name, args) in enumerate(actions):
                    tr = env.step(
                        {
                            "id": f"p-{idx}",
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps(args)},
                        }
                    )
                    obs_by_mode[mode].append(tr.observation)
                assert len(vla.calls) == 0
                if mode == "closed_loop":
                    wc = robot.execution_evidence["workflow_control"]
                    assert wc["counts"]["push_hints"] == 0
                    assert wc["counts"]["vla_escalations"] == 0
                    assert wc["counts"]["stall_recoveries"] == 0
            finally:
                env.close()
                episode.close()
        assert obs_by_mode["closed_loop"] == obs_by_mode["off"], task_id


def test_closed_loop_merge_handback_preserves_non_json_bash_stdout(tmp_path: Path) -> None:
    """When handback runs after a plain-text (non-JSON) turn such as bash/programs stdout,
    _merge_handback preserves the triggering stdout verbatim instead of overwriting it.
    """
    from alphaapollo.tool_execution.environments import EnvironmentTransition

    cfg = WorkflowControlConfig(vla_escalation=True, active_stall_recovery=False)
    env, robot, episode = _make_closed_loop_env(
        tmp_path / "bash_hb",
        task_id="build_tower",
        instruction=_OFFICIAL_DESCRIPTIONS["build_tower"],
        config=cfg,
        vla=None,
    )
    try:
        env.init(
            EnvironmentContext(
                session_id="closed-loop-bash-hb",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(_OFFICIAL_DESCRIPTIONS["build_tower"]),
                task_payload={},
            )
        )
        bash_stdout = "COORDS left=(-0.12, -0.10, 0.80)\nPROGRAM_OK"
        trig = EnvironmentTransition(
            observation=bash_stdout,
            reward=0.0,
            done=False,
            success=None,
            response_format_valid=True,
            env_action_valid=True,
            termination_reason=None,
            metadata={"episode_steps_used": 0, "turns_used": 1},
        )
        last = EnvironmentTransition(
            observation=json.dumps({"steps_remaining": 900, "arms": {}}),
            reward=0.0,
            done=False,
            success=None,
            response_format_valid=True,
            env_action_valid=True,
            termination_reason=None,
            metadata={"episode_steps_used": 100, "turns_used": 1},
        )
        merged = env._merge_handback(
            trig,
            last,
            orig_feedback=None,
            summary={"action": "vla_escalation_handback", "stop_reason": "vla_no_motion"},
        )
        assert bash_stdout in merged.observation
        assert "[workflow_closed_loop]" in merged.observation
        assert "900" in merged.observation
    finally:
        env.close()
        episode.close()


def test_closed_loop_orchestrator_has_no_cross_private_environment_imports() -> None:
    """Enforce package boundary encapsulation: _workflow_control must not import _environment.*."""
    import ast

    orch_path = (
        Path(__file__).resolve().parents[4]
        / "alphaapollo/domains/robotics/environment/_workflow_control/orchestrator.py"
    )
    tree = ast.parse(orch_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "._environment" not in node.module, node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "._environment" not in alias.name, alias.name


def test_closed_loop_wrap_environment_factory_wraps_only_when_active_orchestration_enabled(
    tmp_path: Path,
) -> None:
    """_wrap_environment_factory wraps only active closed loop (not OFF or passive hints)."""
    from types import SimpleNamespace

    from alphaapollo.workflows.setup.robotics._methods.builder import _wrap_environment_factory

    def _make_robot(sub: Path) -> tuple[RobotEnvironment, Any]:
        sub.mkdir()
        _rpc, episode = _scripted(sub)
        toolset = dt.DefaultToolset(episode)
        executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
        png = _png()
        robot = RobotEnvironment(
            episode=episode,
            instruction=dt.task_message(_OFFICIAL_DESCRIPTIONS["build_tower"]),
            task_id="build_tower",
            benchmark="robodojo",
            tool_bridge=ExecutorToolBridge(
                RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
            ),
            catalog=ToolCatalog((*dt.TOOL_SPECS, dt.FINISH_SPEC)),
            max_episode_steps=400,
            max_turns=10,
            deadline_monotonic=None,
            tool_timeout_s=30,
            load_artifact=lambda _ref, _png=png: _png,
            toolset=toolset,
            toolset_finish_spec=dt.FINISH_SPEC,
        )
        return robot, episode

    for label, wf_cfg, expect_wrapped in (
        ("off", None, False),
        ("hints_passive", WorkflowControlConfig(), False),
        (
            "closed_loop_active",
            WorkflowControlConfig(vla_escalation=True, active_stall_recovery=True),
            True,
        ),
    ):
        robot, episode = _make_robot(tmp_path / label)
        try:
            session = SimpleNamespace(environment_factory=lambda _task, r=robot: r)
            single_agent = SimpleNamespace(
                workflow_control=wf_cfg,
                physical_form_routing=None,
            )
            factory = _wrap_environment_factory(
                session,
                single_agent,  # type: ignore[arg-type]
                adapter=None,
                tool_ids=("move", "grasp", "release", "vla_act"),
            )
            env = factory(object())
            assert isinstance(env, ClosedLoopWorkflowEnvironment) is expect_wrapped, label
        finally:
            robot.close()
            episode.close()
