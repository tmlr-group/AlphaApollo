"""Unit and Relay integration tests for the non-destructive workflow-hints control plane."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.robot_relay import STALL_TOLERANCE_M, RobotRelay
from alphaapollo.domains.robotics.environment.workflow_control import (
    _STALL_POS_ERROR_M,
    WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
    WORKFLOW_HINTS_PROTOCOL,
    WorkflowControlConfig,
    WorkflowTelemetryController,
    parse_workflow_control_config,
)
from alphaapollo.domains.robotics.runtime import RobotAction
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ToolCatalog, ToolResponse
from tests.unit.common.environment import test_robot_relay as base
from tests.unit.common.execution.tools.test_default_toolset import _png, _scripted

_DETAIL_DESCRIPTIONS_PATH = (
    Path(__file__).resolve().parents[4]
    / "alphaapollo/domains/robotics/robodojo_detail_descriptions.json"
)
_OFFICIAL_DESCRIPTIONS: dict[str, str] = json.loads(
    _DETAIL_DESCRIPTIONS_PATH.read_text(encoding="utf-8")
)

_RIGID_INSTRUCTION = _OFFICIAL_DESCRIPTIONS["build_tower"]
_CLOTH_INSTRUCTION = _OFFICIAL_DESCRIPTIONS["fold_clothes"]

_HOME_LEFT = [0.0, 0.25, 0.35, 0.0, 0.0, 0.0]
_HOME_RIGHT = [0.0, -0.25, 0.35, 0.0, 0.0, 0.0]


def _make_controller(
    *,
    instruction: str = _RIGID_INSTRUCTION,
    config: WorkflowControlConfig | None = None,
    left_pose: list[float] | None = None,
    right_pose: list[float] | None = None,
) -> WorkflowTelemetryController:
    ctrl = WorkflowTelemetryController(config or WorkflowControlConfig())
    ctrl.reset(
        instruction=instruction,
        initial_arms={
            "left": {
                "pose": list(left_pose or _HOME_LEFT),
                "home_pose": list(_HOME_LEFT[:3]),
                "opening_m": 0.08,
            },
            "right": {
                "pose": list(right_pose or _HOME_RIGHT),
                "home_pose": list(_HOME_RIGHT[:3]),
                "opening_m": 0.08,
            },
        },
    )
    return ctrl


def _move_args(arm: str, pose: list[float]) -> dict[str, Any]:
    return {"targets": [{"arm": arm, "pose": pose}]}


# ---------------------------------------------------------------------------
# 1. Config parsing & validation
# ---------------------------------------------------------------------------


def test_parse_workflow_control_config_validation() -> None:
    assert WORKFLOW_HINTS_PROTOCOL == "workflow_control_hints"
    assert len(WORKFLOW_CONTROL_IMPLEMENTATION_SHA256) == 16
    assert parse_workflow_control_config(None) is None
    assert parse_workflow_control_config(False) is None
    assert parse_workflow_control_config({"enabled": False}) is None
    assert parse_workflow_control_config({"enabled": False, "empty_carry_guard": True}) is None
    assert parse_workflow_control_config(True) == WorkflowControlConfig()
    assert parse_workflow_control_config({}) == WorkflowControlConfig()

    partial = parse_workflow_control_config({"enabled": True, "defer_guard": False})
    assert partial == WorkflowControlConfig(
        empty_carry_guard=True,
        motion_fault_guard=True,
        defer_guard=False,
        empty_transit_guard=True,
    )
    assert partial.identity() == {
        "protocol": WORKFLOW_HINTS_PROTOCOL,
        "implementation_sha256": WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
        "empty_carry_guard": True,
        "motion_fault_guard": True,
        "defer_guard": False,
        "empty_transit_guard": True,
    }

    assert (
        parse_workflow_control_config(
            {
                "enabled": True,
                "empty_carry_guard": False,
                "motion_fault_guard": False,
                "defer_guard": False,
                "empty_transit_guard": False,
            }
        )
        is None
    )

    with pytest.raises(ValueError, match="boolean or mapping"):
        parse_workflow_control_config("on")
    with pytest.raises(ValueError, match="boolean or mapping"):
        parse_workflow_control_config(1)
    with pytest.raises(ValueError, match="unsupported option"):
        parse_workflow_control_config({"enabled": True, "unknown_guard": True})
    with pytest.raises(ValueError, match=r"enabled must be a boolean"):
        parse_workflow_control_config({"enabled": "yes"})
    with pytest.raises(ValueError, match=r"empty_carry_guard must be a boolean"):
        parse_workflow_control_config({"enabled": True, "empty_carry_guard": 1})


# ---------------------------------------------------------------------------
# 2. Hints invariant: zero pre-dispatch ToolError rejections (mv_err == 0)
# ---------------------------------------------------------------------------


def test_hints_never_blocks_before_tool_including_defensive_hover_and_empty_carry() -> None:
    grasp_pose = [0.20, -0.15, 0.12, 0.0, 0.0, 0.0]
    ctrl = _make_controller(right_pose=grasp_pose)
    assert ctrl.deformable_regime is False

    # Defensive hover move already within 4mm of current pose MUST NOT be blocked!
    hover_pose = [0.201, -0.15, 0.12, 0.0, 0.0, 0.0]
    assert ctrl.before_tool("move", _move_args("right", hover_pose), is_relayed=True) is None

    # Grasp misses (contact=False) -> sets empty_grasp_pending.
    pause, push = ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=10,
        remaining_steps=400,
    )
    assert pause is None and push is None

    # Small <2cm vertical nudge (<= 4cm lateral, 0 <= dz < 2cm) emits nothing yet.
    retract_pose = [0.21, -0.15, 0.135, 0.0, 0.0, 0.0]
    assert ctrl.before_tool("move", _move_args("right", retract_pose)) is None
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", retract_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": retract_pose, "opening_m": 0.001}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert pause is None and push is None

    # Direct lateral carry (> 4cm, without lift-check) emits conditional empty_grasp_carry Push.
    carry_pose = [0.35, -0.15, 0.135, 0.0, 0.0, 0.0]
    assert ctrl.before_tool("move", _move_args("right", carry_pose), is_relayed=True) is None
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", carry_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.001}}},
        steps_used=22,
        remaining_steps=388,
        is_relayed=True,
    )
    assert pause is None
    assert push is not None
    assert push["event"] == "empty_grasp_carry"
    assert push["arm"] == "right"
    assert "Open gripper" not in push["hint"]
    assert "verify" in push["hint"].lower()

    counts = ctrl.snapshot()["counts"]
    assert counts["zero_step_blocks"] == 0
    assert counts["relay_pauses"] == 0
    assert counts["empty_grasp_pushes"] == 1

    # Release clears empty_grasp_pending so subsequent lateral move emits nothing.
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=25,
        remaining_steps=385,
    )
    ctrl.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "opening_m": 0.08}}},
        steps_used=27,
        remaining_steps=383,
    )
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", carry_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.08}}},
        steps_used=35,
        remaining_steps=375,
    )
    assert pause is None and push is None


# ---------------------------------------------------------------------------
# 3. Non-blocking grip-slip Push (zero RobotError / zero release refusal)
# ---------------------------------------------------------------------------


def test_post_move_grip_slip_is_non_blocking_push_and_requires_real_jaw_collapse() -> None:
    grasp_pose = [0.15, 0.15, 0.12, 0.0, 0.0, 0.0]
    ctrl = _make_controller(left_pose=grasp_pose)

    # Rigid grasp succeeds with 4cm jaw opening.
    pause, push = ctrl.after_tool(
        "grasp",
        {"arms": ["left"]},
        {"arms": {"left": {"pose": grasp_pose, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=400,
    )
    assert pause is None and push is None

    # Normal carry keeping jaw open does NOT trigger grip slip.
    mid_pose = [0.18, 0.15, 0.16, 0.0, 0.0, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("left", mid_pose),
        {"stop_reason": "reached", "arms": {"left": {"pose": mid_pose, "opening_m": 0.038}}},
        steps_used=20,
        remaining_steps=390,
        is_relayed=True,
    )
    assert pause is None and push is None

    # Carry >= 2.5cm ending with jaw snapped closed (0.04 -> 0.001, drop >= 6mm):
    # emits non-blocking grip_slip Push (pause MUST be None!).
    slipped_pose = [0.25, 0.15, 0.22, 0.0, 0.0, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("left", slipped_pose),
        {"stop_reason": "reached", "arms": {"left": {"pose": slipped_pose, "opening_m": 0.001}}},
        steps_used=30,
        remaining_steps=380,
        is_relayed=True,
    )
    assert pause is None
    assert push is not None
    assert push["event"] == "grip_slip"
    assert push["arm"] == "left"
    assert ctrl.snapshot()["counts"]["grip_slip_pushes"] == 1
    assert ctrl.snapshot()["counts"]["relay_pauses"] == 0

    # Thin object grasp (8mm -> 3mm, drop = 5mm < 6mm) MUST NOT falsely trigger grip_slip.
    ctrl2 = _make_controller(left_pose=grasp_pose)
    ctrl2.after_tool(
        "grasp",
        {"arms": ["left"]},
        {"arms": {"left": {"pose": grasp_pose, "contact": True, "opening_m": 0.008}}},
        steps_used=10,
        remaining_steps=400,
    )
    pause2, push2 = ctrl2.after_tool(
        "move",
        _move_args("left", slipped_pose),
        {"stop_reason": "reached", "arms": {"left": {"pose": slipped_pose, "opening_m": 0.003}}},
        steps_used=20,
        remaining_steps=390,
    )
    assert pause2 is None and push2 is None


# ---------------------------------------------------------------------------
# 4. HARD ANTI-PITFALL TEST (PR #887): vla_act & deformable/cloth tasks
# ---------------------------------------------------------------------------


def test_pr887_vla_act_is_never_intercepted_or_pushed() -> None:
    grasp_pose = [0.20, -0.15, 0.12, 0.0, 0.0, 0.0]
    ctrl = _make_controller(left_pose=grasp_pose, right_pose=grasp_pose)

    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=5,
        remaining_steps=400,
    )
    ctrl.after_tool(
        "grasp",
        {"arms": ["left"]},
        {"arms": {"left": {"pose": grasp_pose, "contact": True, "opening_m": 0.04}}},
        steps_used=8,
        remaining_steps=397,
    )
    slip_pause, slip_push = ctrl.after_tool(
        "move",
        _move_args("left", [0.28, -0.15, 0.22, 0.0, 0.0, 0.0]),
        {
            "stop_reason": "reached",
            "arms": {"left": {"pose": [0.28, -0.15, 0.22, 0.0, 0.0, 0.0], "opening_m": 0.001}},
        },
        steps_used=15,
        remaining_steps=390,
    )
    assert slip_pause is None
    assert slip_push is not None and slip_push["event"] == "grip_slip"

    assert ctrl.before_tool("vla_act", {"instruction": "pick and place", "max_actions": 15}) is None
    pause, push = ctrl.after_tool(
        "vla_act",
        {"instruction": "pick and place", "max_actions": 15},
        {"stop_reason": "max_actions", "arms": {"left": {"opening_m": 0.0}}},
        steps_used=30,
        remaining_steps=375,
    )
    assert pause is None and push is None
    assert ctrl.snapshot()["counts"]["vla_bypassed"] == 2
    assert ctrl.snapshot()["counts"]["zero_step_blocks"] == 0


def test_pr887_deformable_cloth_never_triggers_empty_grasp_or_grip_slip() -> None:
    pose_a = [0.15, -0.15, 0.10, 0.0, 0.0, 0.0]
    pose_b = [0.35, 0.05, 0.22, 0.0, 0.0, 0.0]
    ctrl = _make_controller(instruction=_CLOTH_INSTRUCTION, right_pose=pose_a)
    assert ctrl.deformable_regime is True
    assert ctrl.snapshot()["deformable_regime"] is True

    # Cloth compresses to 0.0mm with contact=False -> must NOT trigger empty_grasp_carry!
    pause, push = ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "contact": False, "opening_m": 0.0}}},
        steps_used=10,
        remaining_steps=400,
    )
    assert pause is None and push is None
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", pose_b),
        {"stop_reason": "reached", "arms": {"right": {"pose": pose_b, "opening_m": 0.0}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert pause is None and push is None

    # Even if contact=True and jaw closes to 0.0 during move -> must NOT trigger grip_slip!
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "contact": True, "opening_m": 0.04}}},
        steps_used=20,
        remaining_steps=390,
    )
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", pose_b),
        {"stop_reason": "reached", "arms": {"right": {"pose": pose_b, "opening_m": 0.0}}},
        steps_used=25,
        remaining_steps=385,
    )
    assert pause is None and push is None
    counts = ctrl.snapshot()["counts"]
    assert counts["empty_grasp_pushes"] == 0
    assert counts["grip_slip_pushes"] == 0


# ---------------------------------------------------------------------------
# 5. Progress-aware unreachable / stalled Pushes (zero blocking, clears on progress)
# ---------------------------------------------------------------------------


def test_repeat_fault_and_consecutive_fault_pushes_with_progress_reset() -> None:
    ctrl = _make_controller()
    target = [0.35, -0.25, 0.15, 0.0, 1.5708, 1.1]

    # 1st unreachable (realistic DefaultToolset receipt) -> no push yet, records 6-DOF fault pose.
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", target),
        {
            "executed": False,
            "stop_reason": "unreachable",
            "steps_used": 0,
            "error": "unreachable: right target outside workspace",
            "unreachable_arms": ["right"],
            "arms": {"right": {"pose": _HOME_RIGHT}},
        },
        steps_used=5,
        remaining_steps=400,
    )
    assert pause is None and push is None

    # Identical 6-DOF target unreachable again -> non-blocking repeat_unreachable Push!
    near_target = [0.355, -0.245, 0.15, 0.0, 1.5708, 1.12]
    assert ctrl.before_tool("move", _move_args("right", near_target)) is None
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", near_target),
        {
            "executed": False,
            "stop_reason": "unreachable",
            "steps_used": 0,
            "error": "unreachable: right target outside workspace",
            "unreachable_arms": ["right"],
            "arms": {"right": {"pose": _HOME_RIGHT}},
        },
        steps_used=6,
        remaining_steps=399,
    )
    assert pause is None
    assert push is not None and push["event"] == "repeat_unreachable"
    assert ctrl.snapshot()["counts"]["repeat_fault_pushes"] == 1

    # Different target (>10cm away) unreachable (2+ consecutive) -> consecutive_unreachable Push.
    far_target = [0.50, -0.25, 0.15, 0.0, 1.5708, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", far_target),
        {
            "executed": False,
            "stop_reason": "unreachable",
            "steps_used": 0,
            "error": "unreachable: right target outside workspace",
            "unreachable_arms": ["right"],
            "arms": {"right": {"pose": _HOME_RIGHT}},
        },
        steps_used=10,
        remaining_steps=395,
    )
    assert pause is None
    assert push is not None and push["event"] == "consecutive_unreachable"
    assert ctrl.snapshot()["counts"]["consecutive_unreachable_pushes"] == 1

    # Severe stall followed by a cleared-path reached move (>= 2cm) MUST reset last_fault_pose,
    # so re-approaching the original 6-DOF pose does NOT falsely emit repeat_stalled!
    start_pose = [0.20, -0.15, 0.30, 0.0, 1.5708, 0.0]
    ctrl_s = _make_controller(right_pose=start_pose)
    bad_target = [0.20, -0.15, 0.16, 0.0, 1.5708, 0.0]
    pause, push = ctrl_s.after_tool(
        "move",
        _move_args("right", bad_target),
        {
            "stop_reason": "stalled",
            "arms": {
                "right": {"pose": [0.20, -0.15, 0.22, 0.0, 1.5708, 0.0], "position_error_m": 0.06}
            },
        },
        steps_used=20,
        remaining_steps=380,
    )
    assert pause is None and push is None

    # Arm clears obstacle by moving +8cm away (reached).
    clear_pose = [0.20, -0.15, 0.30, 0.0, 1.5708, 0.0]
    pause, push = ctrl_s.after_tool(
        "move",
        _move_args("right", clear_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": clear_pose, "opening_m": 0.08}}},
        steps_used=28,
        remaining_steps=372,
    )
    assert pause is None and push is None

    # Re-approaching bad_target after clearing obstacle: first stall is fresh, NOT repeat_stalled!
    pause, push = ctrl_s.after_tool(
        "move",
        _move_args("right", bad_target),
        {
            "stop_reason": "stalled",
            "arms": {
                "right": {"pose": [0.20, -0.15, 0.22, 0.0, 1.5708, 0.0], "position_error_m": 0.06}
            },
        },
        steps_used=36,
        remaining_steps=364,
    )
    assert pause is None and push is None

    # Immediate back-to-back identical severe stall on a fresh cluster DOES emit repeat_stalled.
    ctrl_s2 = _make_controller(right_pose=start_pose)
    ctrl_s2.after_tool(
        "move",
        _move_args("right", bad_target),
        {
            "stop_reason": "stalled",
            "arms": {
                "right": {"pose": [0.20, -0.15, 0.22, 0.0, 1.5708, 0.0], "position_error_m": 0.06}
            },
        },
        steps_used=20,
        remaining_steps=380,
    )
    pause, push = ctrl_s2.after_tool(
        "move",
        _move_args("right", bad_target),
        {
            "stop_reason": "stalled",
            "arms": {
                "right": {"pose": [0.20, -0.15, 0.22, 0.0, 1.5708, 0.0], "position_error_m": 0.06}
            },
        },
        steps_used=28,
        remaining_steps=372,
    )
    assert pause is None
    assert push is not None and push["event"] == "repeat_stalled"


# ---------------------------------------------------------------------------
# 6. Progress-aware, windowed spatial DEFER Push (never hard-pauses bash)
# ---------------------------------------------------------------------------


def test_defer_spatial_clustering_progress_reset_and_window_expiry() -> None:
    # 6a. 3 faults within 10cm XY triggers non-blocking defer_target EVEN when is_relayed=True!
    ctrl = _make_controller(right_pose=[0.20, 0.10, 0.25, 0.0, 0.0, 0.0])
    step = 10
    pushes = []
    for dx in (0.0, 0.03, -0.03):
        target = [0.20 + dx, 0.10, 0.25, 0.0, 0.0, 0.0]
        pause, push = ctrl.after_tool(
            "move",
            _move_args("right", target),
            {
                "stop_reason": "stalled",
                "arms": {
                    "right": {
                        "pose": [0.20, 0.10, 0.25, 0.0, 0.0, 0.0],
                        "position_error_m": 0.025,
                    }
                },
            },
            steps_used=step,
            remaining_steps=400 - step,
            is_relayed=True,
        )
        assert pause is None  # Hints NEVER hard-pause bash on DEFER!
        pushes.append(push)
        step += 5
    assert pushes[0] is None
    assert pushes[1] is not None and pushes[1]["event"] == "consecutive_stall"
    assert pushes[2] is not None and pushes[2]["event"] == "defer_target"
    assert ctrl.snapshot()["counts"]["defer_pushes"] == 1
    assert ctrl.snapshot()["counts"]["relay_pauses"] == 0

    # 6b. Progress-aware reset: 1 grasp fault -> successful grasp at same region -> another grasp
    #     fault later MUST NOT trigger DEFER (valid grasp cleared the cluster!).
    ctrl_prog = _make_controller(right_pose=[0.10, -0.10, 0.12, 0.0, 0.0, 0.0])
    _, p1 = ctrl_prog.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=10,
        remaining_steps=400,
    )
    assert p1 is None
    # Succeed in grasping at same region -> resets cluster!
    _, p_ok = ctrl_prog.after_tool(
        "grasp",
        {"arms": ["right"]},
        {
            "arms": {
                "right": {
                    "pose": [0.11, -0.10, 0.12, 0.0, 0.0, 0.0],
                    "contact": True,
                    "opening_m": 0.035,
                }
            }
        },
        steps_used=20,
        remaining_steps=390,
    )
    assert p_ok is None
    assert ctrl_prog.snapshot()["counts"]["cluster_progress_resets"] == 1
    # Next single grasp fault starts fresh (count=1 < 2) -> NO false DEFER!
    _, p2 = ctrl_prog.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=40,
        remaining_steps=370,
    )
    assert p2 is None

    # 6c. Window expiry: a fault from >150 steps ago expires so revisiting the same XY in a later
    #     phase (e.g., cover then uncover) does NOT trigger a stale DEFER!
    ctrl_win = _make_controller(right_pose=[0.10, -0.10, 0.12, 0.0, 0.0, 0.0])
    ctrl_win.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=20,
        remaining_steps=600,
    )
    _, p_late = ctrl_win.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=200,  # 180 steps later > 150-step window -> old fault expired!
        remaining_steps=420,
    )
    assert p_late is None

    # 6d. Cooldown gating: 2 immediate grasp faults fire once, then suppressed during cooldown.
    ctrl_cd = _make_controller(right_pose=[0.10, -0.10, 0.12, 0.0, 0.0, 0.0])
    ctrl_cd.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=10,
        remaining_steps=400,
    )
    _, p_fire = ctrl_cd.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.12, -0.09, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert p_fire is not None and p_fire["event"] == "defer_target"
    # During cooldown (< 8 actions / < 60 steps), 2 more grasp faults MUST NOT spam.
    ctrl_cd.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=20,
        remaining_steps=390,
    )
    _, p_sup = ctrl_cd.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=25,
        remaining_steps=385,
    )
    assert p_sup is None


# ---------------------------------------------------------------------------
# 7. Direct-only 2nd-hop empty-transit Push (never fires inside relayed bash pick)
# ---------------------------------------------------------------------------


def test_empty_transit_push_fires_only_on_direct_2nd_hop_never_inside_relayed_bash() -> None:
    work_pose = [0.25, -0.10, 0.15, 0.0, 0.0, 0.0]
    ctrl = _make_controller(right_pose=work_pose)

    # Relayed bash sequence: grasp -> release -> move(retract) -> move(next_hover) -> MUST NOT fire!
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": work_pose, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=800,
        is_relayed=True,
    )
    ctrl.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": work_pose, "opening_m": 0.08}}},
        steps_used=15,
        remaining_steps=795,
        is_relayed=True,
    )
    retreat = [0.25, -0.10, 0.30, 0.0, 0.0, 0.0]
    p1, h1 = ctrl.after_tool(
        "move",
        _move_args("right", retreat),
        {"stop_reason": "reached", "arms": {"right": {"pose": retreat, "opening_m": 0.08}}},
        steps_used=20,
        remaining_steps=790,
        is_relayed=True,
    )
    assert p1 is None and h1 is None

    next_hover = [0.35, -0.10, 0.30, 0.0, 0.0, 0.0]
    p2, h2 = ctrl.after_tool(
        "move",
        _move_args("right", next_hover),
        {"stop_reason": "reached", "arms": {"right": {"pose": next_hover, "opening_m": 0.08}}},
        steps_used=30,
        remaining_steps=780,
        is_relayed=True,
    )
    assert p2 is None and h2 is None  # Relayed pick-script move suppressed!

    # Direct 2nd-hop park move AFTER relayed release+retreat DOES fire (max 3/episode, 100st cd).
    steps = 50
    emitted = 0
    for idx in range(4):
        ctrl.after_tool(
            "grasp",
            {"arms": ["right"]},
            {"arms": {"right": {"pose": work_pose, "contact": True, "opening_m": 0.04}}},
            steps_used=steps,
            remaining_steps=900 - steps,
            is_relayed=True,
        )
        ctrl.after_tool(
            "release",
            {"arms": ["right"]},
            {"arms": {"right": {"pose": work_pose, "opening_m": 0.08}}},
            steps_used=steps + 5,
            remaining_steps=900 - (steps + 5),
            is_relayed=True,
        )
        # 1st hop vertical retreat inside bash.
        ctrl.after_tool(
            "move",
            _move_args("right", retreat),
            {"stop_reason": "reached", "arms": {"right": {"pose": retreat, "opening_m": 0.08}}},
            steps_used=steps + 10,
            remaining_steps=900 - (steps + 10),
            is_relayed=True,
        )
        # 2nd hop DIRECT non-home move to clear camera / park -> fires!
        side_park = (
            [0.35, -0.22, 0.35, 0.0, 0.0, 0.0]
            if idx % 2 == 0
            else [0.32, -0.18, 0.36, 0.0, 0.0, 0.0]
        )
        pause, hint = ctrl.after_tool(
            "move",
            _move_args("right", side_park),
            {
                "stop_reason": "reached",
                "steps_used": 18,
                "arms": {"right": {"pose": side_park, "opening_m": 0.08}},
            },
            steps_used=steps + 20,
            remaining_steps=900 - (steps + 20),
            is_relayed=False,
        )
        assert pause is None
        if hint is not None:
            assert hint["event"] == "empty_transit_overhead"
            emitted += 1
        steps += 130
    assert emitted == 3
    assert ctrl.snapshot()["counts"]["empty_transit_pushes"] == 3


# ---------------------------------------------------------------------------
# 8. Strict token budget test (0 tokens on normal path; <= 220 chars / <= 50 tokens)
# ---------------------------------------------------------------------------


def test_strict_token_budget_on_normal_and_fault_events() -> None:
    p0 = [0.15, -0.15, 0.12, 0.0, 0.0, 0.0]
    p1 = [0.25, -0.10, 0.22, 0.0, 0.0, 0.0]
    ctrl = _make_controller(right_pose=p0)

    assert ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=400,
    ) == (None, None)
    assert ctrl.after_tool(
        "move",
        _move_args("right", p1),
        {"stop_reason": "reached", "arms": {"right": {"pose": p1, "opening_m": 0.039}}},
        steps_used=20,
        remaining_steps=390,
    ) == (None, None)
    assert ctrl.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p1, "opening_m": 0.08}}},
        steps_used=22,
        remaining_steps=388,
    ) == (None, None)
    assert ctrl.snapshot()["events"] == []

    collected: dict[str, dict[str, Any]] = {}

    # empty_grasp_carry
    c = _make_controller(right_pose=p0)
    c.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": False, "opening_m": 0.001}}},
        steps_used=5,
        remaining_steps=400,
    )
    _, ev = c.after_tool(
        "move",
        _move_args("right", p1),
        {"stop_reason": "reached", "arms": {"right": {"pose": p1, "opening_m": 0.001}}},
        steps_used=12,
        remaining_steps=393,
    )
    assert ev is not None
    collected[ev["event"]] = ev

    # grip_slip
    c = _make_controller(right_pose=p0)
    c.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": True, "opening_m": 0.04}}},
        steps_used=5,
        remaining_steps=400,
    )
    _, ev_slip = c.after_tool(
        "move",
        _move_args("right", p1),
        {"stop_reason": "reached", "arms": {"right": {"pose": p1, "opening_m": 0.001}}},
        steps_used=15,
        remaining_steps=390,
    )
    assert ev_slip is not None
    collected[ev_slip["event"]] = ev_slip

    # repeat_unreachable + consecutive_unreachable
    c = _make_controller(right_pose=p0)
    c.after_tool(
        "move",
        _move_args("right", [0.35, -0.25, 0.15, 0, 0, 0]),
        {"stop_reason": "unreachable", "arms": {"right": {"pose": p0}}},
        steps_used=5,
        remaining_steps=400,
    )
    _, ev_rep = c.after_tool(
        "move",
        _move_args("right", [0.35, -0.25, 0.15, 0, 0, 0]),
        {"stop_reason": "unreachable", "arms": {"right": {"pose": p0}}},
        steps_used=6,
        remaining_steps=399,
    )
    assert ev_rep is not None
    collected[ev_rep["event"]] = ev_rep
    _, ev_consec = c.after_tool(
        "move",
        _move_args("right", [0.50, -0.25, 0.15, 0, 0, 0]),
        {"stop_reason": "unreachable", "arms": {"right": {"pose": p0}}},
        steps_used=10,
        remaining_steps=395,
    )
    assert ev_consec is not None
    collected[ev_consec["event"]] = ev_consec

    # repeat_stalled + consecutive_stall
    c = _make_controller(right_pose=[0.20, -0.15, 0.30, 0, 0, 0])
    c.after_tool(
        "move",
        _move_args("right", [0.20, -0.15, 0.18, 0, 0, 0]),
        {
            "stop_reason": "stalled",
            "arms": {"right": {"pose": [0.20, -0.15, 0.22, 0, 0, 0], "position_error_m": 0.04}},
        },
        steps_used=10,
        remaining_steps=400,
    )
    _, ev_rep_stall = c.after_tool(
        "move",
        _move_args("right", [0.20, -0.15, 0.18, 0, 0, 0]),
        {
            "stop_reason": "stalled",
            "arms": {"right": {"pose": [0.20, -0.15, 0.22, 0, 0, 0], "position_error_m": 0.04}},
        },
        steps_used=15,
        remaining_steps=395,
    )
    assert ev_rep_stall is not None
    collected[ev_rep_stall["event"]] = ev_rep_stall
    _, ev_stall = c.after_tool(
        "move",
        _move_args("right", [0.35, -0.15, 0.18, 0, 0, 0]),
        {
            "stop_reason": "stalled",
            "arms": {"right": {"pose": [0.35, -0.15, 0.22, 0, 0, 0], "position_error_m": 0.04}},
        },
        steps_used=20,
        remaining_steps=390,
    )
    assert ev_stall is not None
    collected[ev_stall["event"]] = ev_stall

    # defer_target
    c = _make_controller(right_pose=p0)
    c.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": False}}},
        steps_used=5,
        remaining_steps=400,
    )
    _, ev_defer = c.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": False}}},
        steps_used=10,
        remaining_steps=395,
    )
    assert ev_defer is not None
    collected[ev_defer["event"]] = ev_defer

    # empty_transit_overhead
    c = _make_controller(right_pose=p0)
    c.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=500,
    )
    c.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "opening_m": 0.08}}},
        steps_used=15,
        remaining_steps=495,
    )
    c.after_tool(
        "move",
        _move_args("right", [0.20, -0.15, 0.30, 0, 0, 0]),
        {
            "stop_reason": "reached",
            "arms": {"right": {"pose": [0.20, -0.15, 0.30, 0, 0, 0], "opening_m": 0.08}},
        },
        steps_used=20,
        remaining_steps=490,
        is_relayed=True,
    )
    non_home_park = [0.35, -0.22, 0.35, 0, 0, 0]
    _, ev_park = c.after_tool(
        "move",
        _move_args("right", non_home_park),
        {
            "stop_reason": "reached",
            "arms": {"right": {"pose": non_home_park, "opening_m": 0.08}},
        },
        steps_used=25,
        remaining_steps=485,
        is_relayed=False,
    )
    assert ev_park is not None
    collected[ev_park["event"]] = ev_park

    expected_events = {
        "empty_grasp_carry",
        "grip_slip",
        "repeat_unreachable",
        "consecutive_unreachable",
        "repeat_stalled",
        "consecutive_stall",
        "defer_target",
        "empty_transit_overhead",
    }
    assert set(collected) == expected_events
    for event_name, payload in collected.items():
        serialized = json.dumps(payload, separators=(",", ":"))
        assert len(serialized) <= 220, f"{event_name} too long ({len(serialized)}): {serialized}"
        assert len(serialized.split()) <= 35, event_name
        assert (len(serialized) + 3) // 4 <= 50, event_name


# ---------------------------------------------------------------------------
# 9. End-to-end Relay integration tests (ZERO workflow_paused / ZERO RobotError)
# ---------------------------------------------------------------------------


@pytest.fixture
def workflow_rigs(tmp_path, monkeypatch):
    made = []

    def make(
        name: str = "a",
        *,
        workflow_control: WorkflowControlConfig | None = None,
        stop_after_failure: bool = True,
        **options: Any,
    ):
        class _ConfiguredRobotEnvironment(RobotEnvironment):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                if workflow_control is not None:
                    self.configure_workflow_control(workflow_control)

        monkeypatch.setattr(base, "RobotEnvironment", _ConfiguredRobotEnvironment)
        monkeypatch.setattr(
            base, "RobotRelay", functools.partial(RobotRelay, stop_after_failure=stop_after_failure)
        )
        (tmp_path / name).mkdir()
        rig = base.Rig(tmp_path / name, monkeypatch, **options)
        made.append(rig)
        return rig

    yield make
    for rig in made:
        rig.close()


_EMPTY_CARRY_AND_RELEASE_PROGRAM = """
import json
import robot

results = []
stop_info = None
try:
    r1 = robot.grasp(arms=["right"])
    results.append({"tool": "grasp", "contact": r1["arms"]["right"]["contact"], "keys": sorted(r1)})
    pose = list(r1["arms"]["right"]["pose"])
    pose[0] += 0.15  # 15cm lateral carry after missed grasp
    r2 = robot.move(targets=[{"arm": "right", "pose": pose}])
    # Hints guarantee stop_reason is ALWAYS present (zero ToolError KeyError)!
    results.append({
        "tool": "move",
        "stop_reason": r2["stop_reason"],
        "workflow_push": r2.get("workflow_push"),
        "keys": sorted(r2),
    })
    r3 = robot.release(arms=["right"])
    results.append({"tool": "release", "stop_reason": r3["stop_reason"], "keys": sorted(r3)})
except (robot.RobotStop, robot.RobotError) as err:
    stop_info = [getattr(err, "code", getattr(err, "reason", None)), str(err)]
print(json.dumps({"results": results, "stop": stop_info}))
"""


def test_relay_hints_non_blocking_push_preserves_stop_reason_and_release(workflow_rigs) -> None:
    rig = workflow_rigs("hints", workflow_control=WorkflowControlConfig(), stop_after_failure=True)
    transition = rig.bash(_EMPTY_CARRY_AND_RELEASE_PROGRAM)

    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])

    # All 3 calls complete cleanly with zero RobotError / zero KeyError / zero workflow_paused!
    assert [row["tool"] for row in report["results"]] == ["grasp", "move", "release"]
    assert report["stop"] is None
    assert report["results"][0]["contact"] is False
    assert report["results"][1]["stop_reason"] == "reached"
    assert report["results"][1]["workflow_push"]["event"] == "empty_grasp_carry"
    assert "workflow_pause" not in report["results"][1]["keys"]

    # Enclosing bash observation bubbles workflow_push cleanly with zero workflow_pause.
    outer_obs = json.loads(transition.observation)
    assert outer_obs["workflow_push"]["event"] == "empty_grasp_carry"
    assert "workflow_pause" not in outer_obs

    evidence = rig.env.execution_evidence
    relay_call = evidence["robot_relay"]["calls"][0]
    assert relay_call["workflow_push"]["event"] == "empty_grasp_carry"
    assert "workflow_pause" not in relay_call
    assert relay_call["refused"] == {}

    wf_snap = evidence["workflow_control"]
    assert wf_snap["version"] == WORKFLOW_HINTS_PROTOCOL
    assert wf_snap["counts"]["zero_step_blocks"] == 0
    assert wf_snap["counts"]["relay_pauses"] == 0
    assert wf_snap["counts"]["empty_grasp_pushes"] == 1


def test_relay_workflow_control_off_emits_no_workflow_keys(workflow_rigs) -> None:
    rig = workflow_rigs("off", workflow_control=None, stop_after_failure=False)
    transition = rig.bash(_EMPTY_CARRY_AND_RELEASE_PROGRAM)

    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])

    assert [r["tool"] for r in report["results"]] == ["grasp", "move", "release"]
    assert report["stop"] is None
    for row in report["results"]:
        assert "workflow_pause" not in row["keys"]
        assert "workflow_push" not in row["keys"]

    outer_obs = json.loads(transition.observation)
    assert "workflow_pause" not in outer_obs
    assert "workflow_push" not in outer_obs

    evidence = rig.env.execution_evidence
    assert "workflow_control" not in evidence
    assert "physical_form_routing" not in evidence
    assert "workflow_pause" not in evidence["robot_relay"]["calls"][0]
    for turn in evidence["turns"]:
        assert "workflow_pause" not in turn
        assert "workflow_push" not in turn


_DEFENSIVE_HOVER_PICK_PROGRAM = """
import json
import robot

results = []
r0 = robot.move(targets=[{"arm": "left", "pose": [-0.3, 0.2, 0.9, 0.0, 1.5708, 0.0]}])
results.append(r0["stop_reason"])
# Defensive hover to exact same pose (<= 4mm) followed by grasp MUST NOT crash!
r1 = robot.move(targets=[{"arm": "left", "pose": list(r0["arms"]["left"]["pose"])}])
results.append(r1["stop_reason"])
r2 = robot.grasp(arms=["left"])
results.append(r2["arms"]["left"]["contact"])
print(json.dumps({"results": results}))
"""


def test_relay_defensive_hover_in_pick_script_never_crashes(workflow_rigs) -> None:
    rig = workflow_rigs(
        "hover",
        workflow_control=WorkflowControlConfig(),
        stop_after_failure=True,
        max_episode_steps=400,
    )
    transition = rig.bash(_DEFENSIVE_HOVER_PICK_PROGRAM)

    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])
    assert report["results"] == ["reached", "reached", True]
    outer_obs = json.loads(transition.observation)
    assert "workflow_pause" not in outer_obs
    assert "workflow_push" not in outer_obs
    assert rig.env.execution_evidence["robot_relay"]["calls"][0]["refused"] == {}


# ---------------------------------------------------------------------------
# 10. RobotEnvironment grasp -> vla_act -> move telemetry resync integration
# ---------------------------------------------------------------------------


class _ShiftingVLAExecutor:
    """Fake vla_act executor that steps the episode to shift the right arm by +6cm."""

    def __init__(self, episode: Any, *, shift_x_m: float = 0.06) -> None:
        self._episode = episode
        self._shift_x_m = shift_x_m
        self.calls: int = 0

    def execute(self, request: Any, _context: Any) -> ToolResponse:
        self.calls += 1
        obs = self._episode.observe()
        targets = {}
        for arm in dt.ARMS:
            pos = list(obs.arms[arm].end_effector_position_m)
            if arm == "right":
                pos[0] += self._shift_x_m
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
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps({"actions_executed": 1, "stop_reason": "action_limit"}),
            exit_code=0,
        )


def test_robot_environment_grasp_vla_act_move_resyncs_telemetry(tmp_path: Path) -> None:
    _rpc, episode = _scripted(tmp_path)
    fake_vla = _ShiftingVLAExecutor(episode, shift_x_m=0.06)
    toolset = dt.DefaultToolset(
        episode,
        vla=fake_vla,
        vla_task_instruction="stack the blocks",
    )
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    env = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(_RIGID_INSTRUCTION),
        task_id="build_tower",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)),
        max_episode_steps=200,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref: png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    env.configure_workflow_control(WorkflowControlConfig())
    try:
        init_res = env.init(
            EnvironmentContext(
                session_id="vla-resync",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(_RIGID_INSTRUCTION),
                task_payload={},
            )
        )
        init_payload = json.loads(init_res.observation[1]["text"])
        home_pose = list(init_payload["arms"]["right"]["pose"])

        work_pose = list(home_pose)
        work_pose[0] += 0.12
        tr_setup = env.step(
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "move",
                    "arguments": json.dumps({"targets": [{"arm": "right", "pose": work_pose}]}),
                },
            }
        )
        pre_vla_pose = list(json.loads(tr_setup.observation)["arms"]["right"]["pose"])

        tr_grasp = env.step(
            {
                "id": "call-2",
                "type": "function",
                "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
            }
        )
        grasp_obs = json.loads(tr_grasp.observation)
        assert grasp_obs["arms"]["right"]["contact"] is False

        tr_vla = env.step(
            {
                "id": "call-3",
                "type": "function",
                "function": {
                    "name": "vla_act",
                    "arguments": json.dumps({"max_actions": 5}),
                },
            }
        )
        vla_obs = json.loads(tr_vla.observation)
        assert fake_vla.calls == 1
        assert "workflow_pause" not in vla_obs
        assert "workflow_push" not in vla_obs
        post_vla_pose = vla_obs["arms"]["right"]["pose"]
        assert abs(post_vla_pose[0] - pre_vla_pose[0]) == pytest.approx(0.06, abs=0.01)

        wf_after_vla = env.execution_evidence["workflow_control"]
        assert wf_after_vla["counts"]["vla_bypassed"] == 1

        # Subsequent 6cm lateral move back to pre_vla_pose MUST NOT emit empty_grasp_carry!
        tr_move = env.step(
            {
                "id": "call-4",
                "type": "function",
                "function": {
                    "name": "move",
                    "arguments": json.dumps({"targets": [{"arm": "right", "pose": pre_vla_pose}]}),
                },
            }
        )
        move_obs = json.loads(tr_move.observation)
        assert move_obs["stop_reason"] == "reached"
        assert "workflow_pause" not in move_obs
        assert "workflow_push" not in move_obs

        counts = env.execution_evidence["workflow_control"]["counts"]
        assert counts["zero_step_blocks"] == 0
        assert counts["empty_grasp_pushes"] == 0
    finally:
        env.close()
        episode.close()


# ---------------------------------------------------------------------------
# 11. PR Review regression tests (B1, B2, bimanual stalls, DEFER/transit edges)
# ---------------------------------------------------------------------------


def test_b1_thin_object_and_invalid_opening_grasp_clear_stale_flags() -> None:
    grasp_pose = [0.20, -0.15, 0.12, 0.0, 0.0, 0.0]
    carry_pose = [0.35, -0.15, 0.22, 0.0, 0.0, 0.0]

    # Case 1: missed grasp -> thin rigid grasp (contact=True, opening=5mm < 8mm) -> carry.
    ctrl = _make_controller(right_pose=grasp_pose)
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=10,
        remaining_steps=400,
    )
    pause, push = ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": True, "opening_m": 0.005}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert pause is None and push is None
    assert ctrl.snapshot()["counts"]["cluster_progress_resets"] == 1
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", carry_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.005}}},
        steps_used=25,
        remaining_steps=385,
    )
    assert pause is None and push is None

    # Case 2: wide grasp (40mm) -> re-grasp thin object (2mm) without release -> carry.
    ctrl2 = _make_controller(right_pose=grasp_pose)
    ctrl2.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=400,
    )
    ctrl2.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": True, "opening_m": 0.002}}},
        steps_used=15,
        remaining_steps=395,
    )
    pause, push = ctrl2.after_tool(
        "move",
        _move_args("right", carry_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.002}}},
        steps_used=25,
        remaining_steps=385,
    )
    assert pause is None and push is None

    # Case 3: non-finite / bool / None opening_m with contact=True clears stale flags safely.
    for bad_opening in (None, True, float("nan"), float("inf")):
        ctrl3 = _make_controller(right_pose=grasp_pose)
        ctrl3.after_tool(
            "grasp",
            {"arms": ["right"]},
            {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
            steps_used=10,
            remaining_steps=400,
        )
        ctrl3.after_tool(
            "grasp",
            {"arms": ["right"]},
            {"arms": {"right": {"pose": grasp_pose, "contact": True, "opening_m": bad_opening}}},
            steps_used=15,
            remaining_steps=395,
        )
        pause, push = ctrl3.after_tool(
            "move",
            _move_args("right", carry_pose),
            {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.001}}},
            steps_used=25,
            remaining_steps=385,
        )
        assert pause is None and push is None


def test_b2_grip_slip_does_not_burn_defer_cooldown_or_double_count_push_hints() -> None:
    grasp_pose = [0.15, 0.15, 0.12, 0.0, 0.0, 0.0]
    slipped_pose = [0.25, 0.15, 0.22, 0.0, 0.0, 0.0]
    ctrl = _make_controller(left_pose=grasp_pose, right_pose=grasp_pose)

    # Left arm grasps cleanly; right arm misses within 10cm -> active grasp fault in cluster.
    ctrl.after_tool(
        "grasp",
        {"arms": ["left"]},
        {"arms": {"left": {"pose": grasp_pose, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=400,
    )
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.16, 0.15, 0.12, 0, 0, 0], "contact": False}}},
        steps_used=15,
        remaining_steps=395,
    )

    # Left arm slips: returns grip_slip, bumps push_hints by exactly 1, does NOT fire/burn DEFER.
    pause, push = ctrl.after_tool(
        "move",
        _move_args("left", slipped_pose),
        {"stop_reason": "reached", "arms": {"left": {"pose": slipped_pose, "opening_m": 0.001}}},
        steps_used=25,
        remaining_steps=385,
    )
    assert pause is None
    assert push is not None and push["event"] == "grip_slip"
    counts = ctrl.snapshot()["counts"]
    assert counts["grip_slip_pushes"] == 1
    assert counts["defer_pushes"] == 0
    assert counts["push_hints"] == 1

    # Immediate next grasp miss in the same cluster triggers DEFER (cooldown was NOT burned!).
    pause2, push2 = ctrl.after_tool(
        "grasp",
        {"arms": ["left"]},
        {"arms": {"left": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=30,
        remaining_steps=380,
    )
    assert pause2 is None
    assert push2 is not None and push2["event"] == "defer_target"
    counts2 = ctrl.snapshot()["counts"]
    assert counts2["defer_pushes"] == 1
    assert counts2["push_hints"] == 2


def test_bimanual_stalled_move_and_defer_release_reset_and_action_window() -> None:
    # Bimanual stall: arm 1 has consecutive_stall, arm 2 triggers DEFER -> only DEFER counted!
    ctrl = _make_controller(
        left_pose=[-0.20, 0.10, 0.25, 0, 0, 0],
        right_pose=[0.20, -0.10, 0.25, 0, 0, 0],
    )
    # Prime left arm with 1 stall, right arm cluster with 2 faults.
    ctrl.after_tool(
        "move",
        _move_args("left", [-0.20, 0.10, 0.18, 0, 0, 0]),
        {
            "stop_reason": "stalled",
            "arms": {"left": {"pose": [-0.20, 0.10, 0.22, 0, 0, 0], "position_error_m": 0.04}},
        },
        steps_used=10,
        remaining_steps=400,
    )
    for dx, st in ((0.0, 15), (0.02, 20)):
        ctrl.after_tool(
            "move",
            _move_args("right", [0.20 + dx, -0.10, 0.18, 0, 0, 0]),
            {
                "stop_reason": "stalled",
                "arms": {
                    "right": {"pose": [0.20, -0.10, 0.22, 0, 0, 0], "position_error_m": 0.025}
                },
            },
            steps_used=st,
            remaining_steps=400 - st,
        )
    # Now bimanual stall: left would hit consecutive_stall, right hits 3rd fault -> DEFER wins.
    pause, push = ctrl.after_tool(
        "move",
        {
            "targets": [
                {"arm": "left", "pose": [-0.25, 0.10, 0.18, 0, 0, 0]},
                {"arm": "right", "pose": [0.19, -0.10, 0.18, 0, 0, 0]},
            ]
        },
        {
            "stop_reason": "stalled",
            "arms": {
                "left": {"pose": [-0.25, 0.10, 0.22, 0, 0, 0], "position_error_m": 0.04},
                "right": {"pose": [0.19, -0.10, 0.22, 0, 0, 0], "position_error_m": 0.025},
            },
        },
        steps_used=30,
        remaining_steps=370,
    )
    assert pause is None
    assert push is not None and push["event"] == "defer_target"
    # consecutive_stall_pushes was NOT incremented for the bimanual move (only earlier right stall).
    assert ctrl.snapshot()["counts"]["consecutive_stall_pushes"] == 1
    assert ctrl.snapshot()["counts"]["defer_pushes"] == 1
    assert ctrl.snapshot()["counts"]["push_hints"] == 2

    # DEFER cluster reset via holding release() at destination region + 12-action window expiry.
    ctrl_rel = _make_controller(right_pose=[0.10, -0.10, 0.12, 0, 0, 0])
    ctrl_rel.after_tool(
        "move",
        _move_args("right", [0.30, -0.10, 0.12, 0, 0, 0]),
        {"stop_reason": "unreachable", "arms": {"right": {"pose": [0.10, -0.10, 0.12, 0, 0, 0]}}},
        steps_used=5,
        remaining_steps=400,
    )
    ctrl_rel.after_tool(
        "grasp",
        {"arms": ["right"]},
        {
            "arms": {
                "right": {
                    "pose": [0.10, -0.10, 0.12, 0, 0, 0],
                    "contact": True,
                    "opening_m": 0.04,
                }
            }
        },
        steps_used=10,
        remaining_steps=395,
    )
    ctrl_rel.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.30, -0.10, 0.12, 0, 0, 0], "opening_m": 0.08}}},
        steps_used=20,
        remaining_steps=385,
    )
    assert ctrl_rel.snapshot()["counts"]["cluster_progress_resets"] == 1

    # 12-action expiry window (even within < 150 steps).
    ctrl_act = _make_controller(right_pose=[0.10, -0.10, 0.12, 0, 0, 0])
    ctrl_act.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0, 0, 0], "contact": False}}},
        steps_used=10,
        remaining_steps=500,
    )
    for idx in range(13):
        ctrl_act.after_tool(
            "wait",
            {"steps": 1},
            {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0, 0, 0]}}},
            steps_used=12 + idx,
            remaining_steps=498 - idx,
        )
    _, p_exp = ctrl_act.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0, 0, 0], "contact": False}}},
        steps_used=30,
        remaining_steps=480,
    )
    assert p_exp is None

    # empty_transit_overhead suppressed on short (<6cm) move and endgame (remaining_steps <= 150).
    for travel_dx, rem in ((0.03, 500), (0.12, 150)):
        c_et = _make_controller(right_pose=[0.20, -0.10, 0.15, 0, 0, 0])
        c_et.after_tool(
            "grasp",
            {"arms": ["right"]},
            {
                "arms": {
                    "right": {
                        "pose": [0.20, -0.10, 0.15, 0, 0, 0],
                        "contact": True,
                        "opening_m": 0.04,
                    }
                }
            },
            steps_used=10,
            remaining_steps=rem + 20,
        )
        c_et.after_tool(
            "release",
            {"arms": ["right"]},
            {"arms": {"right": {"pose": [0.20, -0.10, 0.15, 0, 0, 0], "opening_m": 0.08}}},
            steps_used=15,
            remaining_steps=rem + 15,
        )
        c_et.after_tool(
            "move",
            _move_args("right", [0.20, -0.10, 0.25, 0, 0, 0]),
            {
                "stop_reason": "reached",
                "arms": {"right": {"pose": [0.20, -0.10, 0.25, 0, 0, 0], "opening_m": 0.08}},
            },
            steps_used=20,
            remaining_steps=rem + 5,
            is_relayed=True,
        )
        _, p_et = c_et.after_tool(
            "move",
            _move_args("right", [0.20 + travel_dx, -0.10, 0.25, 0, 0, 0]),
            {
                "stop_reason": "reached",
                "arms": {
                    "right": {"pose": [0.20 + travel_dx, -0.10, 0.25, 0, 0, 0], "opening_m": 0.08}
                },
            },
            steps_used=25,
            remaining_steps=rem,
            is_relayed=False,
        )
        assert p_et is None


_GRIP_SLIP_CLEANUP_PROGRAM = """
import json
import robot

results = []
r1 = robot.grasp(arms=["left"])
results.append({"tool": "grasp", "contact": r1["arms"]["left"]["contact"]})
p_carry = list(r1["arms"]["left"]["pose"])
p_carry[0] += 0.10
r2 = robot.move(targets=[{"arm": "left", "pose": p_carry}])
results.append({"tool": "carry", "stop_reason": r2["stop_reason"], "push": r2.get("workflow_push")})
r3 = robot.release(arms=["left"])
results.append(
    {"tool": "release", "stop_reason": r3["stop_reason"], "push": r3.get("workflow_push")}
)
p_ret = list(r3["arms"]["left"]["pose"])
p_ret[2] += 0.08
r4 = robot.move(targets=[{"arm": "left", "pose": p_ret}])
results.append(
    {"tool": "retract", "stop_reason": r4["stop_reason"], "push": r4.get("workflow_push")}
)
print(json.dumps(results))
"""


def test_relay_grip_slip_allows_release_and_bubbles_push_to_outer_bash(
    workflow_rigs, monkeypatch
) -> None:
    rig = workflow_rigs(
        "slip-bubble",
        workflow_control=WorkflowControlConfig(),
        stop_after_failure=True,
        max_episode_steps=400,
    )
    # Force post-grasp carry receipt to report opening_m=0.001m while keeping release=0.08m.
    orig_after = rig.env._workflow_control.after_tool

    def _patched_after(tool_id, arguments, receipt, **kwargs):
        if (
            tool_id == "move"
            and isinstance(receipt, dict)
            and rig.env._workflow_control._arms["left"].holding
        ):
            receipt = json.loads(json.dumps(receipt))
            receipt.setdefault("arms", {}).setdefault("left", {})["opening_m"] = 0.001
        return orig_after(tool_id, arguments, receipt, **kwargs)

    monkeypatch.setattr(rig.env._workflow_control, "after_tool", _patched_after)

    transition = rig.bash(_GRIP_SLIP_CLEANUP_PROGRAM)
    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])

    assert [row["tool"] for row in report] == ["grasp", "carry", "release", "retract"]
    assert report[0]["contact"] is True
    assert report[1]["stop_reason"] == "reached"
    assert report[1]["push"]["event"] == "grip_slip"
    assert report[2]["stop_reason"] == "settled"
    assert report[2]["push"] is None
    assert report[3]["stop_reason"] == "reached"
    assert report[3]["push"] is None

    # Outer bash observation retains grip_slip Push after release + retract, with ZERO refusals!
    outer_obs = json.loads(transition.observation)
    assert outer_obs["workflow_push"]["event"] == "grip_slip"
    assert "workflow_pause" not in outer_obs
    relay_call = rig.env.execution_evidence["robot_relay"]["calls"][0]
    assert relay_call["refused"] == {}
    assert relay_call["workflow_push"]["event"] == "grip_slip"
    assert "workflow_pause" not in relay_call


# ---------------------------------------------------------------------------
# 12. Review remediation tests (W5-W10)
# ---------------------------------------------------------------------------


def test_w5_thin_object_lift_check_and_push_expiry_prevent_false_empty_grasp_carry() -> None:
    grasp_pose = [0.20, -0.15, 0.12, 0.0, 0.0, 0.0]
    lift_check_pose = [0.20, -0.15, 0.15, 0.0, 0.0, 0.0]  # +3cm vertical lift check
    carry_pose = [0.35, -0.15, 0.18, 0.0, 0.0, 0.0]

    # 1. Thin object (<4mm): grasp(contact=False) -> lift +3cm -> lateral carry -> NO push!
    ctrl = _make_controller(right_pose=grasp_pose)
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.002}}},
        steps_used=10,
        remaining_steps=400,
    )
    pause1, push1 = ctrl.after_tool(
        "move",
        _move_args("right", lift_check_pose),
        {
            "stop_reason": "reached",
            "arms": {"right": {"pose": lift_check_pose, "opening_m": 0.002}},
        },
        steps_used=14,
        remaining_steps=396,
    )
    assert pause1 is None and push1 is None

    pause2, push2 = ctrl.after_tool(
        "move",
        _move_args("right", carry_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.002}}},
        steps_used=20,
        remaining_steps=390,
    )
    assert pause2 is None and push2 is None
    assert ctrl.snapshot()["counts"]["empty_grasp_pushes"] == 0

    # 2. Direct push with closed empty gripper: non-imperative wording (never commands drop).
    ctrl_push = _make_controller(right_pose=grasp_pose)
    ctrl_push.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=10,
        remaining_steps=400,
    )
    _, p_push = ctrl_push.after_tool(
        "move",
        _move_args("right", carry_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.001}}},
        steps_used=16,
        remaining_steps=394,
    )
    assert p_push is not None and p_push["event"] == "empty_grasp_carry"
    assert "Open gripper" not in p_push["hint"]
    assert "<4mm" in p_push["hint"] or "pushing" in p_push["hint"]

    # 3. Stale empty_grasp_pending expires after >3 actions or >40 steps.
    ctrl_exp = _make_controller(right_pose=grasp_pose)
    ctrl_exp.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=10,
        remaining_steps=400,
    )
    for idx in range(4):
        ctrl_exp.after_tool(
            "wait",
            {"steps": 1},
            {"arms": {"right": {"pose": grasp_pose, "opening_m": 0.001}}},
            steps_used=11 + idx,
            remaining_steps=399 - idx,
        )
    _, p_exp = ctrl_exp.after_tool(
        "move",
        _move_args("right", carry_pose),
        {"stop_reason": "reached", "arms": {"right": {"pose": carry_pose, "opening_m": 0.001}}},
        steps_used=18,
        remaining_steps=392,
    )
    assert p_exp is None


def test_w6_defer_neutral_wording_single_object_and_repeated_pressing_no_false_defer() -> None:
    # 1. Single-object task: DEFER hint is neutral and does not assume another target exists.
    ctrl_single = _make_controller(
        instruction="Pick up the single red block on the table and place it on the blue mat.",
        right_pose=[0.20, -0.10, 0.12, 0.0, 0.0, 0.0],
    )
    ctrl_single.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.20, -0.10, 0.12, 0, 0, 0], "contact": False}}},
        steps_used=10,
        remaining_steps=400,
    )
    _, defer = ctrl_single.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.20, -0.10, 0.12, 0, 0, 0], "contact": False}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert defer is not None and defer["event"] == "defer_target"
    assert "untouched target" not in defer["hint"]
    assert "if one exists" in defer["hint"]

    # 2. Repeated button pressing at one XY with closed empty gripper -> ZERO DEFER / stall push.
    press_top = [0.20, -0.10, 0.18, 0.0, 1.5708, 0.0]
    press_bot = [0.20, -0.10, 0.11, 0.0, 1.5708, 0.0]
    ctrl_press = _make_controller(
        instruction="Press the red button three times in a row.",
        right_pose=press_top,
    )
    ctrl_press.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": press_top, "contact": False, "opening_m": 0.001}}},
        steps_used=5,
        remaining_steps=400,
    )
    for idx in range(4):
        pause, push = ctrl_press.after_tool(
            "move",
            _move_args("right", press_bot),
            {
                "stop_reason": "stalled",
                "arms": {
                    "right": {
                        "pose": [0.20, -0.10, 0.145, 0.0, 1.5708, 0.0],
                        "opening_m": 0.001,
                        "position_error_m": 0.035,
                    }
                },
            },
            steps_used=10 + idx * 5,
            remaining_steps=390 - idx * 5,
        )
        assert pause is None and push is None
    counts = ctrl_press.snapshot()["counts"]
    assert counts["defer_pushes"] == 0
    assert counts["consecutive_stall_pushes"] == 0
    assert counts["repeat_fault_pushes"] == 0


def test_w7_environment_and_relay_fail_open_when_workflow_control_raises(
    tmp_path: Path, workflow_rigs, monkeypatch
) -> None:
    class _ExplodingController:
        def __init__(self, fail_at: str) -> None:
            self.fail_at = fail_at
            self.calls: list[str] = []

        def reset(self, **kwargs: Any) -> None:
            self.calls.append("reset")
            if self.fail_at == "reset":
                raise RuntimeError("boom reset")

        def before_tool(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append("before_tool")
            if self.fail_at == "before_tool":
                raise RuntimeError("boom before_tool")
            return None

        def after_tool(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append("after_tool")
            if self.fail_at == "after_tool":
                raise RuntimeError("boom after_tool")
            return None, None

        def snapshot(self) -> dict[str, Any]:
            self.calls.append("snapshot")
            if self.fail_at == "snapshot":
                raise RuntimeError("boom snapshot")
            return {"version": "fake", "counts": {}}

    # Direct RobotEnvironment fail-open across reset, before_tool, after_tool, and snapshot.
    for fail_stage in ("reset", "before_tool", "after_tool", "snapshot"):
        sub = tmp_path / f"fail_{fail_stage}"
        sub.mkdir()
        _rpc, episode = _scripted(sub)
        toolset = dt.DefaultToolset(episode)
        executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
        png = _png()
        env = RobotEnvironment(
            episode=episode,
            instruction=dt.task_message(_RIGID_INSTRUCTION),
            task_id="build_tower",
            benchmark="robodojo",
            tool_bridge=ExecutorToolBridge(
                RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
            ),
            catalog=ToolCatalog((*dt.TOOL_SPECS, dt.FINISH_SPEC)),
            max_episode_steps=100,
            deadline_monotonic=None,
            tool_timeout_s=30,
            load_artifact=lambda _ref, _png=png: _png,
            toolset=toolset,
            toolset_finish_spec=dt.FINISH_SPEC,
        )
        ctrl = _ExplodingController(fail_stage)
        env._workflow_control = ctrl
        try:
            env.init(
                EnvironmentContext(
                    session_id=f"fail-{fail_stage}",
                    actor="solver",
                    task_id="build_tower",
                    user_prompt=dt.task_message(_RIGID_INSTRUCTION),
                    task_payload={},
                )
            )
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
            assert "stop_reason" in json.loads(tr1.observation)
            assert "stop_reason" in json.loads(tr2.observation)
            ev = env.execution_evidence
            assert env._workflow_control is None
            wc_ev = ev["workflow_control"]
            assert wc_ev["disabled_after_error"] is True
            assert wc_ev["errors"][0]["stage"] == fail_stage
            assert wc_ev["errors"][0]["type"] == "RuntimeError"
            # Once disabled, subsequent turns do NOT call the broken controller again.
            if fail_stage in ("reset", "before_tool", "after_tool"):
                assert ctrl.calls.count(fail_stage) == 1
        finally:
            env.close()
            episode.close()

    # Relayed bash step fail-open: raising inside after_tool MUST NOT cause relay_failed!
    rig = workflow_rigs(
        "fail-relay", workflow_control=WorkflowControlConfig(), stop_after_failure=False
    )

    def _boom_after(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("relay control plane bug")

    monkeypatch.setattr(rig.env._workflow_control, "after_tool", _boom_after)
    rig.bash(_EMPTY_CARRY_AND_RELEASE_PROGRAM)
    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])
    assert [row["tool"] for row in report["results"]] == ["grasp", "move", "release"]
    assert report["stop"] is None
    ev_relay = rig.env.execution_evidence
    assert ev_relay["robot_relay"]["calls"][0]["refused"] == {}
    assert ev_relay["workflow_control"]["disabled_after_error"] is True
    assert ev_relay["workflow_control"]["errors"][0]["stage"] == "after_tool"


def test_w8_deformable_regime_silences_all_pushes_and_soft_material_disables_grasp_alerts() -> None:
    # 1. Deformable regime (fold_clothes) silences ALL pushes: unreachable, stalled, DEFER, transit.
    ctrl = _make_controller(instruction=_CLOTH_INSTRUCTION)
    assert ctrl.deformable_regime is True
    assert ctrl.soft_material_cue is True

    for idx in range(4):
        _, p_unreach = ctrl.after_tool(
            "move",
            _move_args("right", [0.40, -0.15, 0.15, 0, 0, 0]),
            {"stop_reason": "unreachable", "arms": {"right": {"pose": _HOME_RIGHT}}},
            steps_used=5 + idx * 2,
            remaining_steps=400,
        )
        assert p_unreach is None

    for idx in range(4):
        _, p_stall = ctrl.after_tool(
            "move",
            _move_args("right", [0.20, -0.15, 0.15, 0, 0, 0]),
            {
                "stop_reason": "stalled",
                "arms": {
                    "right": {
                        "pose": [0.20, -0.15, 0.22, 0, 0, 0],
                        "opening_m": 0.08,
                        "position_error_m": 0.05,
                    }
                },
            },
            steps_used=20 + idx * 5,
            remaining_steps=380,
        )
        assert p_stall is None

    assert ctrl.snapshot()["counts"]["push_hints"] == 0

    # 2. Pick-and-place of a soft/cloth item (rigid route, soft_material_cue=True):
    #    suppresses rigid empty_grasp_carry & grip_slip even though route is rigid!
    pose_a = [0.15, -0.15, 0.10, 0.0, 0.0, 0.0]
    pose_b = [0.35, -0.15, 0.22, 0.0, 0.0, 0.0]
    ctrl_towel = _make_controller(
        instruction="Pick up the towel and place it in the basket.",
        right_pose=pose_a,
    )
    assert ctrl_towel.deformable_regime is False
    assert ctrl_towel.soft_material_cue is True

    ctrl_towel.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "contact": False, "opening_m": 0.0}}},
        steps_used=10,
        remaining_steps=400,
    )
    _, p_carry = ctrl_towel.after_tool(
        "move",
        _move_args("right", pose_b),
        {"stop_reason": "reached", "arms": {"right": {"pose": pose_b, "opening_m": 0.0}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert p_carry is None
    assert ctrl_towel.snapshot()["counts"]["empty_grasp_pushes"] == 0


def test_w9_stall_tolerance_synced_with_robot_relay() -> None:
    assert _STALL_POS_ERROR_M == STALL_TOLERANCE_M


def test_w10_bimanual_unreachable_unexecuted_release_expiry_home_and_cooldown() -> None:
    # 1. Bimanual unreachable with realistic DefaultToolset fields (executed=False + error +
    #    unreachable_arms=["right"]): MUST be processed and only fault right arm!
    ctrl = _make_controller()
    ctrl.after_tool(
        "move",
        {
            "targets": [
                {"arm": "left", "pose": [-0.20, 0.20, 0.20, 0, 0, 0]},
                {"arm": "right", "pose": [0.55, -0.25, 0.15, 0, 0, 0]},
            ]
        },
        {
            "executed": False,
            "stop_reason": "unreachable",
            "steps_used": 0,
            "error": "unreachable: right target outside workspace",
            "unreachable_arms": ["right"],
            "arms": {"left": {"pose": _HOME_LEFT}, "right": {"pose": _HOME_RIGHT}},
        },
        steps_used=5,
        remaining_steps=400,
    )
    assert ctrl._arms["right"].consecutive_unreachable == 1
    assert ctrl._arms["left"].consecutive_unreachable == 0

    # Non-unreachable rejected move (executed=False + error without stop_reason="unreachable")
    # MUST still be ignored without mutating fault state.
    ctrl.after_tool(
        "move",
        _move_args("left", [-0.20, 0.20, 0.20, 0, 0, 0]),
        {
            "executed": False,
            "error": "invalid pose argument",
            "arms": {"left": {"pose": _HOME_LEFT}, "right": {"pose": _HOME_RIGHT}},
        },
        steps_used=6,
        remaining_steps=399,
    )
    assert ctrl._arms["left"].consecutive_unreachable == 0

    # 2. Unexecuted / error release MUST NOT clear state.holding!
    pose_a = [0.15, -0.15, 0.12, 0.0, 0.0, 0.0]
    ctrl_rel = _make_controller(right_pose=pose_a)
    ctrl_rel.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=400,
    )
    assert ctrl_rel._arms["right"].holding is True
    ctrl_rel.after_tool(
        "release",
        {"arms": ["right"]},
        {"executed": False, "error": "rejected", "arms": {"right": {"pose": pose_a}}},
        steps_used=12,
        remaining_steps=398,
    )
    assert ctrl_rel._arms["right"].holding is True

    # 3. released_recently expires after >60 steps (never fires 280+ steps later).
    ctrl_exp = _make_controller(right_pose=pose_a)
    ctrl_exp.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=800,
    )
    ctrl_exp.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "opening_m": 0.08}}},
        steps_used=15,
        remaining_steps=795,
    )
    ctrl_exp.after_tool(
        "move",
        _move_args("right", [0.15, -0.15, 0.25, 0, 0, 0]),
        {
            "stop_reason": "reached",
            "arms": {"right": {"pose": [0.15, -0.15, 0.25, 0, 0, 0], "opening_m": 0.08}},
        },
        steps_used=20,
        remaining_steps=790,
        is_relayed=True,
    )
    _, p_late_et = ctrl_exp.after_tool(
        "move",
        _move_args("right", [0.35, -0.22, 0.35, 0, 0, 0]),
        {
            "stop_reason": "reached",
            "arms": {"right": {"pose": [0.35, -0.22, 0.35, 0, 0, 0], "opening_m": 0.08}},
        },
        steps_used=300,  # 285 steps after release -> expired!
        remaining_steps=510,
        is_relayed=False,
    )
    assert p_late_et is None

    # 4. Returning to home_pose is EXEMPT from empty_transit_overhead!
    ctrl_home = _make_controller(right_pose=pose_a)
    ctrl_home.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=500,
    )
    ctrl_home.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "opening_m": 0.08}}},
        steps_used=15,
        remaining_steps=495,
    )
    ctrl_home.after_tool(
        "move",
        _move_args("right", [0.15, -0.15, 0.25, 0, 0, 0]),
        {
            "stop_reason": "reached",
            "arms": {"right": {"pose": [0.15, -0.15, 0.25, 0, 0, 0], "opening_m": 0.08}},
        },
        steps_used=20,
        remaining_steps=490,
        is_relayed=True,
    )
    _, p_home = ctrl_home.after_tool(
        "move",
        _move_args("right", _HOME_RIGHT),
        {"stop_reason": "reached", "arms": {"right": {"pose": _HOME_RIGHT, "opening_m": 0.08}}},
        steps_used=25,
        remaining_steps=485,
        is_relayed=False,
    )
    assert p_home is None

    # 5. consecutive_unreachable cooldown with realistic DefaultToolset unreachable receipts.
    ctrl_cu = _make_controller()
    _, u1 = ctrl_cu.after_tool(
        "move",
        _move_args("right", [0.35, -0.25, 0.15, 0, 0, 0]),
        {
            "executed": False,
            "stop_reason": "unreachable",
            "steps_used": 0,
            "error": "unreachable: right target outside workspace",
            "unreachable_arms": ["right"],
            "arms": {"right": {"pose": _HOME_RIGHT}},
        },
        steps_used=5,
        remaining_steps=400,
    )
    assert u1 is None
    _, u2 = ctrl_cu.after_tool(
        "move",
        _move_args("right", [0.50, -0.25, 0.15, 0, 0, 0]),
        {
            "executed": False,
            "stop_reason": "unreachable",
            "steps_used": 0,
            "error": "unreachable: right target outside workspace",
            "unreachable_arms": ["right"],
            "arms": {"right": {"pose": _HOME_RIGHT}},
        },
        steps_used=6,
        remaining_steps=399,
    )
    assert u2 is not None and u2["event"] == "consecutive_unreachable"
    _, u3 = ctrl_cu.after_tool(
        "move",
        _move_args("right", [0.65, -0.25, 0.15, 0, 0, 0]),
        {
            "executed": False,
            "stop_reason": "unreachable",
            "steps_used": 0,
            "error": "unreachable: right target outside workspace",
            "unreachable_arms": ["right"],
            "arms": {"right": {"pose": _HOME_RIGHT}},
        },
        steps_used=7,
        remaining_steps=398,
    )
    assert u3 is None
    assert ctrl_cu.snapshot()["counts"]["consecutive_unreachable_pushes"] == 1
