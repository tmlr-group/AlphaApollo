"""Unit and Relay integration tests for the Track C deterministic workflow control plane."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.robot_relay import RobotRelay
from alphaapollo.domains.robotics.environment.workflow_control import (
    WORKFLOW_CONTROL_VERSION,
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
        "protocol": WORKFLOW_CONTROL_VERSION,
        "empty_carry_guard": True,
        "motion_fault_guard": True,
        "defer_guard": False,
        "empty_transit_guard": True,
    }

    # All subflags false collapses to disabled (None).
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
# 2. Rigid empty-grasp carry zero-step interrupt
# ---------------------------------------------------------------------------


def test_rigid_empty_grasp_carry_zero_step_interrupt_and_recovery() -> None:
    grasp_pose = [0.20, -0.15, 0.12, 0.0, 0.0, 0.0]
    ctrl = _make_controller(right_pose=grasp_pose)
    assert ctrl.deformable_regime is False

    # Grasp misses (contact=False) -> sets empty_grasp_pending.
    pause, push = ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=10,
        remaining_steps=400,
    )
    assert pause is None and push is None

    # Small pure vertical retract (<= 4cm lateral, 0 <= dz <= 12cm) IS allowed.
    retract_pose = [0.21, -0.15, 0.20, 0.0, 0.0, 0.0]
    assert ctrl.before_tool("move", _move_args("right", retract_pose)) is None

    # Lateral carry move (> 4cm) is blocked at 0 simulator steps!
    carry_pose = [0.35, -0.15, 0.20, 0.0, 0.0, 0.0]
    pre_pause = ctrl.before_tool("move", _move_args("right", carry_pose), is_relayed=True)
    assert pre_pause is not None
    assert pre_pause["event"] == "empty_grasp_carry"
    assert pre_pause["arm"] == "right"
    assert pre_pause["zero_step"] is True

    counts = ctrl.snapshot()["counts"]
    assert counts["zero_step_blocks"] == 1
    assert counts["empty_grasp_blocks"] == 1
    assert counts["relay_pauses"] == 1

    # Re-trigger empty grasp, then call release -> clears flag and permits subsequent lateral move.
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "contact": False, "opening_m": 0.001}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert ctrl.before_tool("release", {"arms": ["right"]}) is None
    ctrl.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": grasp_pose, "opening_m": 0.08}}},
        steps_used=16,
        remaining_steps=394,
    )
    assert ctrl.before_tool("move", _move_args("right", carry_pose)) is None


# ---------------------------------------------------------------------------
# 3. Post-move grip-slip instant halt
# ---------------------------------------------------------------------------


def test_post_move_grip_slip_instant_halt_and_subsequent_carry_block() -> None:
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
        {
            "stop_reason": "reached",
            "arms": {"left": {"pose": mid_pose, "opening_m": 0.038}},
        },
        steps_used=20,
        remaining_steps=390,
    )
    assert pause is None and push is None

    # Carry >= 3cm ending with jaw snapped closed (opening=0.001m) -> instant grip_slip pause!
    slipped_pose = [0.25, 0.15, 0.22, 0.0, 0.0, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("left", slipped_pose),
        {
            "stop_reason": "reached",
            "arms": {"left": {"pose": slipped_pose, "opening_m": 0.001}},
        },
        steps_used=30,
        remaining_steps=380,
    )
    assert pause is not None
    assert pause["event"] == "grip_slip"
    assert pause["arm"] == "left"
    assert ctrl.snapshot()["counts"]["grip_slip_pauses"] == 1

    # Subsequent lateral carry without release is blocked at 0 steps with grip_slip_carry!
    next_pose = [0.35, 0.15, 0.22, 0.0, 0.0, 0.0]
    pre_pause = ctrl.before_tool("move", _move_args("left", next_pose))
    assert pre_pause is not None
    assert pre_pause["event"] == "grip_slip_carry"
    assert pre_pause["arm"] == "left"
    assert pre_pause["zero_step"] is True


# ---------------------------------------------------------------------------
# 4. HARD ANTI-PITFALL TEST (PR #887): vla_act & deformable/cloth tasks
# ---------------------------------------------------------------------------


def test_pr887_vla_act_is_never_intercepted() -> None:
    grasp_pose = [0.20, -0.15, 0.12, 0.0, 0.0, 0.0]
    ctrl = _make_controller(left_pose=grasp_pose, right_pose=grasp_pose)

    # Put right arm into empty_grasp_pending and left arm into slipped_pending.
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
    slip_pause, _ = ctrl.after_tool(
        "move",
        _move_args("left", [0.28, -0.15, 0.22, 0.0, 0.0, 0.0]),
        {
            "stop_reason": "reached",
            "arms": {"left": {"pose": [0.28, -0.15, 0.22, 0.0, 0.0, 0.0], "opening_m": 0.001}},
        },
        steps_used=15,
        remaining_steps=390,
    )
    assert slip_pause is not None and slip_pause["event"] == "grip_slip"

    # vla_act MUST NEVER be intercepted before or after dispatch.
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
    assert ctrl.before_tool("move", _move_args("right", pose_b)) is None

    # Even if contact=True and jaw closes to 0.0 during move -> must NOT trigger grip_slip!
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": pose_a, "contact": True, "opening_m": 0.04}}},
        steps_used=15,
        remaining_steps=395,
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
    assert counts["empty_grasp_blocks"] == 0
    assert counts["grip_slip_pauses"] == 0


# ---------------------------------------------------------------------------
# 5. Exact 6-DOF repeat fault zero-step block (yaw/Z/home exempt) & consecutive pushes
# ---------------------------------------------------------------------------


def test_repeat_fault_6dof_zero_step_block_and_home_exemption() -> None:
    ctrl = _make_controller()
    target = [0.35, -0.25, 0.15, 0.0, 1.5708, 1.1]

    # 1st single-arm unreachable move -> no pause yet, records exact 6-DOF fault pose.
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", target),
        {"stop_reason": "unreachable", "arms": {"right": {"pose": _HOME_RIGHT}}},
        steps_used=5,
        remaining_steps=400,
    )
    assert pause is None and push is None

    # Identical 6-DOF target (<= 1.5cm and <= 10 deg) -> zero-step block!
    near_target = [0.355, -0.245, 0.15, 0.0, 1.5708, 1.12]
    pre_pause = ctrl.before_tool("move", _move_args("right", near_target))
    assert pre_pause is not None
    assert pre_pause["event"] == "repeat_unreachable"
    assert pre_pause["arm"] == "right"
    assert pre_pause["zero_step"] is True
    assert ctrl.snapshot()["counts"]["repeat_fault_blocks"] == 1

    # Adjusting yaw (1.1 -> 0.0) or Z (+2cm) at same XY MUST be allowed!
    yaw_adjusted = [0.35, -0.25, 0.15, 0.0, 1.5708, 0.0]
    assert ctrl.before_tool("move", _move_args("right", yaw_adjusted)) is None
    z_adjusted = [0.35, -0.25, 0.17, 0.0, 1.5708, 1.1]
    assert ctrl.before_tool("move", _move_args("right", z_adjusted)) is None

    # Different arm at exact same target -> allowed!
    assert ctrl.before_tool("move", _move_args("left", target)) is None

    # Second unreachable -> non-blocking consecutive_unreachable Push (does NOT preempt bash).
    far_target = [0.42, -0.25, 0.15, 0.0, 1.5708, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", far_target),
        {"stop_reason": "unreachable", "arms": {"right": {"pose": _HOME_RIGHT}}},
        steps_used=10,
        remaining_steps=395,
    )
    assert pause is None
    assert push is not None
    assert push["event"] == "consecutive_unreachable"
    assert push["arm"] == "right"
    assert ctrl.snapshot()["counts"]["consecutive_unreachable_pushes"] == 1

    # Bimanual unreachable MUST NOT poison single-arm return-to-home!
    ctrl_bi = _make_controller()
    ctrl_bi.after_tool(
        "move",
        {
            "targets": [
                {"arm": "left", "pose": _HOME_LEFT},
                {"arm": "right", "pose": _HOME_RIGHT},
            ]
        },
        {"stop_reason": "unreachable", "arms": {"left": {"pose": _HOME_LEFT}}},
        steps_used=50,
        remaining_steps=200,
    )
    assert ctrl_bi.before_tool("move", _move_args("right", _HOME_RIGHT)) is None


# ---------------------------------------------------------------------------
# 6. Non-preemptive stalls + exact 6-DOF repeat-stall zero-step block
# ---------------------------------------------------------------------------


def test_non_preemptive_stalls_and_repeat_severe_stall_block() -> None:
    start_pose = [0.20, -0.15, 0.30, 0.0, 1.5708, 0.0]
    ctrl = _make_controller(right_pose=start_pose)

    # Small stall (<= 1.5cm position error) -> no pause, no push, no repeat block.
    stall_target = [0.20, -0.15, 0.20, 0.0, 1.5708, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", stall_target),
        {
            "stop_reason": "stalled",
            "arms": {
                "right": {
                    "pose": [0.20, -0.15, 0.212, 0.0, 1.5708, 0.0],
                    "position_error_m": 0.012,
                }
            },
        },
        steps_used=10,
        remaining_steps=400,
    )
    assert pause is None and push is None

    # Single severe stall (> 3cm): NEVER preempts bash (pause=None), records 6-DOF pose!
    bad_target = [0.20, -0.15, 0.16, 0.0, 1.5708, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", bad_target),
        {
            "stop_reason": "stalled",
            "arms": {
                "right": {"pose": [0.20, -0.15, 0.22, 0.0, 1.5708, 0.0], "position_error_m": 0.06}
            },
        },
        steps_used=20,
        remaining_steps=390,
    )
    assert pause is None and push is None

    # Repeating identical colliding 6-DOF pose is zero-step blocked!
    pre = ctrl.before_tool("move", _move_args("right", bad_target))
    assert pre is not None and pre["event"] == "repeat_stalled" and pre["zero_step"] is True

    # Second consecutive stall at a different pose emits non-blocking consecutive_stall Push.
    bad_target2 = [0.25, -0.15, 0.16, 0.0, 1.5708, 0.0]
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", bad_target2),
        {
            "stop_reason": "stalled",
            "arms": {
                "right": {"pose": [0.25, -0.15, 0.21, 0.0, 1.5708, 0.0], "position_error_m": 0.05}
            },
        },
        steps_used=30,
        remaining_steps=380,
    )
    assert pause is None
    assert push is not None and push["event"] == "consecutive_stall"
    assert ctrl.snapshot()["counts"]["consecutive_stall_pushes"] == 1


# ---------------------------------------------------------------------------
# 7. Cooldown-gated spatial DEFER reordering Push
# ---------------------------------------------------------------------------


def test_defer_spatial_clustering_and_cooldown_gating() -> None:
    # 7a. 3 motion faults within 10cm XY triggers defer_target.
    ctrl = _make_controller(right_pose=[0.20, 0.10, 0.25, 0.0, 0.0, 0.0])
    step = 10
    pushes = []
    for dx in (0.0, 0.02, -0.02):
        # Horizontal stall -> no downward_stall pause.
        target = [0.20 + dx, 0.10, 0.25, 0.0, 0.0, 0.0]
        pause, push = ctrl.after_tool(
            "move",
            _move_args("right", target),
            {
                "stop_reason": "stalled",
                "arms": {
                    "right": {
                        "pose": [0.20, 0.10, 0.25, 0.0, 0.0, 0.0],
                        "position_error_m": 0.03,
                    }
                },
            },
            steps_used=step,
            remaining_steps=400 - step,
        )
        assert pause is None
        pushes.append(push)
        step += 5
    assert pushes[0] is None
    assert pushes[1] is not None and pushes[1]["event"] == "consecutive_stall"
    assert pushes[2] is not None and pushes[2]["event"] == "defer_target"
    assert ctrl.snapshot()["counts"]["defer_pushes"] == 1

    # 7b. 2 grasp faults during cooldown (< 6 actions or < 50 steps) MUST NOT spam.
    for i in range(2):
        step += 5
        _, push = ctrl.after_tool(
            "grasp",
            {"arms": ["right"]},
            {
                "arms": {
                    "right": {
                        "pose": [0.21 + 0.005 * i, 0.11, 0.12, 0.0, 0.0, 0.0],
                        "contact": False,
                        "opening_m": 0.001,
                    }
                }
            },
            steps_used=step,
            remaining_steps=400 - step,
        )
        assert push is None
    assert ctrl.snapshot()["counts"]["defer_pushes"] == 1

    # 7c. Advance >= 6 actions AND >= 50 steps, then a fresh grasp fault re-triggers DEFER.
    for _ in range(6):
        step += 10
        ctrl.after_tool(
            "wait",
            {"steps": 1},
            {"arms": {"right": {"pose": [0.21, 0.11, 0.12, 0.0, 0.0, 0.0]}}},
            steps_used=step,
            remaining_steps=400 - step,
        )
    step += 5
    _, push = ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {
            "arms": {
                "right": {
                    "pose": [0.21, 0.11, 0.12, 0.0, 0.0, 0.0],
                    "contact": False,
                    "opening_m": 0.001,
                }
            }
        },
        steps_used=step,
        remaining_steps=400 - step,
    )
    assert push is not None and push["event"] == "defer_target"
    assert ctrl.snapshot()["counts"]["defer_pushes"] == 2

    # 7d. Fresh controller: 2 grasp faults within 10cm XY immediately triggers defer_target.
    ctrl2 = _make_controller(right_pose=[0.10, -0.10, 0.12, 0.0, 0.0, 0.0])
    _, p1 = ctrl2.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.10, -0.10, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=10,
        remaining_steps=400,
    )
    _, p2 = ctrl2.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": [0.12, -0.09, 0.12, 0.0, 0.0, 0.0], "contact": False}}},
        steps_used=15,
        remaining_steps=395,
    )
    assert p1 is None
    assert p2 is not None and p2["event"] == "defer_target"


# ---------------------------------------------------------------------------
# 8. 2nd-hop post-release empty-hand parking Push & zero-step no-op move block
# ---------------------------------------------------------------------------


def test_post_release_empty_parking_push_and_noop_empty_move_block() -> None:
    ctrl = _make_controller(right_pose=[0.25, -0.10, 0.25, 0.0, 0.0, 0.5])

    # Legitimate 0.8cm fine alignment / re-centering empty move (> 4mm) MUST be allowed.
    assert (
        ctrl.before_tool("move", _move_args("right", [0.258, -0.10, 0.25, 0.0, 0.0, 0.5])) is None
    )
    # Legitimate orientation-only refinement (> 0.03 rad) MUST also be allowed.
    assert (
        ctrl.before_tool("move", _move_args("right", [0.25, -0.10, 0.25, 0.0, 0.0, 0.55])) is None
    )

    # Zero-step no-op empty-move block when empty & already within 4mm and 0.03rad (away from home).
    noop_pause = ctrl.before_tool(
        "move",
        _move_args("right", [0.252, -0.101, 0.25, 0.0, 0.0, 0.51]),
        is_relayed=True,
    )
    assert noop_pause is not None
    assert noop_pause["event"] == "noop_empty_move"
    assert noop_pause["zero_step"] is True
    counts = ctrl.snapshot()["counts"]
    assert counts["noop_move_blocks"] == 1
    assert counts["zero_step_blocks"] == 1
    assert counts["relay_pauses"] == 1

    # Near home -> no-op empty move is NOT blocked.
    ctrl_home = _make_controller(right_pose=_HOME_RIGHT)
    assert ctrl_home.before_tool("move", _move_args("right", [0.002, -0.25, 0.35, 0, 0, 0])) is None

    # Grasp then release -> 1st direct retreat to home does NOT emit empty_transit_overhead.
    work_pose = [0.25, -0.10, 0.15, 0.0, 0.0, 0.0]
    ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": work_pose, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=500,
    )
    # While holding, tiny move within 4mm is NOT blocked as noop_empty_move.
    tiny_hold_move = _move_args("right", [0.252, -0.10, 0.15, 0.0, 0.0, 0.0])
    assert ctrl.before_tool("move", tiny_hold_move) is None

    ctrl.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": work_pose, "opening_m": 0.08}}},
        steps_used=15,
        remaining_steps=495,
    )
    pause, push = ctrl.after_tool(
        "move",
        _move_args("right", _HOME_RIGHT),
        {"stop_reason": "reached", "arms": {"right": {"pose": _HOME_RIGHT, "opening_m": 0.08}}},
        steps_used=25,
        remaining_steps=485,
    )
    assert pause is None and push is None  # 1st hop only -> suppressed.

    # Now test 2nd-hop empty-transit push (fires on ANY >=6cm 2nd empty move, not just home):
    # Max 3 hints per episode; 4th attempt after cooldown is suppressed.
    steps = 40
    emitted = 0
    for idx in range(4):
        ctrl.after_tool(
            "grasp",
            {"arms": ["right"]},
            {"arms": {"right": {"pose": work_pose, "contact": True, "opening_m": 0.04}}},
            steps_used=steps,
            remaining_steps=900 - steps,
        )
        ctrl.after_tool(
            "release",
            {"arms": ["right"]},
            {"arms": {"right": {"pose": work_pose, "opening_m": 0.08}}},
            steps_used=steps + 5,
            remaining_steps=900 - (steps + 5),
        )
        retreat = [0.25, -0.10, 0.30, 0.0, 0.0, 0.0]
        p1, h1 = ctrl.after_tool(
            "move",
            _move_args("right", retreat),
            {"stop_reason": "reached", "arms": {"right": {"pose": retreat, "opening_m": 0.08}}},
            steps_used=steps + 10,
            remaining_steps=900 - (steps + 10),
        )
        assert p1 is None and h1 is None
        # Non-home camera-clear park pose >= 6cm away from retreat.
        side_park = [0.35, -0.22, 0.35, 0.0, 0.0, 0.0] if idx % 2 == 0 else _HOME_RIGHT
        p2, h2 = ctrl.after_tool(
            "move",
            _move_args("right", side_park),
            {
                "stop_reason": "reached",
                "steps_used": 18,
                "arms": {"right": {"pose": side_park, "opening_m": 0.08}},
            },
            steps_used=steps + 20,
            remaining_steps=900 - (steps + 20),
        )
        assert p2 is None  # Strictly non-blocking.
        if h2 is not None:
            assert h2["event"] == "empty_transit_overhead"
            emitted += 1
        steps += 130  # Exceeds 100-step cooldown.
    assert emitted == 3
    assert ctrl.snapshot()["counts"]["empty_transit_pushes"] == 3

    # Suppressed when remaining_steps <= 150.
    ctrl_low = _make_controller(right_pose=work_pose)
    ctrl_low.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": work_pose, "contact": True, "opening_m": 0.04}}},
        steps_used=200,
        remaining_steps=160,
    )
    ctrl_low.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": work_pose, "opening_m": 0.08}}},
        steps_used=205,
        remaining_steps=155,
    )
    ctrl_low.after_tool(
        "move",
        _move_args("right", [0.25, -0.10, 0.30, 0.0, 0.0, 0.0]),
        {
            "stop_reason": "reached",
            "arms": {"right": {"pose": [0.25, -0.10, 0.30, 0.0, 0.0, 0.0], "opening_m": 0.08}},
        },
        steps_used=210,
        remaining_steps=150,
    )
    _, push_low = ctrl_low.after_tool(
        "move",
        _move_args("right", _HOME_RIGHT),
        {"stop_reason": "reached", "arms": {"right": {"pose": _HOME_RIGHT, "opening_m": 0.08}}},
        steps_used=215,
        remaining_steps=145,
    )
    assert push_low is None


# ---------------------------------------------------------------------------
# 9. Strict token budget test (0 tokens on normal path; <= 220 chars / <= 50 tokens)
# ---------------------------------------------------------------------------


def test_strict_token_budget_on_normal_and_fault_events() -> None:
    # Normal successful grasp -> move -> release emits ZERO workflow_pause and ZERO workflow_push.
    p0 = [0.15, -0.15, 0.12, 0.0, 0.0, 0.0]
    p1 = [0.25, -0.10, 0.22, 0.0, 0.0, 0.0]
    ctrl = _make_controller(right_pose=p0)

    assert ctrl.before_tool("grasp", {"arms": ["right"]}) is None
    assert ctrl.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": True, "opening_m": 0.04}}},
        steps_used=10,
        remaining_steps=400,
    ) == (None, None)

    assert ctrl.before_tool("move", _move_args("right", p1)) is None
    assert ctrl.after_tool(
        "move",
        _move_args("right", p1),
        {"stop_reason": "reached", "arms": {"right": {"pose": p1, "opening_m": 0.039}}},
        steps_used=20,
        remaining_steps=390,
    ) == (None, None)

    assert ctrl.before_tool("release", {"arms": ["right"]}) is None
    assert ctrl.after_tool(
        "release",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p1, "opening_m": 0.08}}},
        steps_used=22,
        remaining_steps=388,
    ) == (None, None)
    assert ctrl.snapshot()["events"] == []

    # Collect EVERY distinct pause/push payload and enforce <= 220 chars / <= 50 tokens.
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
    ev = c.before_tool("move", _move_args("right", p1))
    assert ev is not None
    collected[ev["event"]] = ev

    # grip_slip + grip_slip_carry
    c = _make_controller(right_pose=p0)
    c.after_tool(
        "grasp",
        {"arms": ["right"]},
        {"arms": {"right": {"pose": p0, "contact": True, "opening_m": 0.04}}},
        steps_used=5,
        remaining_steps=400,
    )
    ev_slip, _ = c.after_tool(
        "move",
        _move_args("right", p1),
        {"stop_reason": "reached", "arms": {"right": {"pose": p1, "opening_m": 0.001}}},
        steps_used=15,
        remaining_steps=390,
    )
    assert ev_slip is not None
    collected[ev_slip["event"]] = ev_slip
    ev_carry = c.before_tool("move", _move_args("right", [0.40, -0.10, 0.22, 0, 0, 0]))
    assert ev_carry is not None
    collected[ev_carry["event"]] = ev_carry

    # repeat_unreachable + consecutive_unreachable
    c = _make_controller(right_pose=p0)
    c.after_tool(
        "move",
        _move_args("right", [0.35, -0.25, 0.15, 0, 0, 0]),
        {"stop_reason": "unreachable", "arms": {"right": {"pose": p0}}},
        steps_used=5,
        remaining_steps=400,
    )
    ev_rep = c.before_tool("move", _move_args("right", [0.35, -0.25, 0.15, 0, 0, 0]))
    assert ev_rep is not None
    collected[ev_rep["event"]] = ev_rep
    _, ev_consec = c.after_tool(
        "move",
        _move_args("right", [0.45, -0.25, 0.15, 0, 0, 0]),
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
    ev_rep_stall = c.before_tool("move", _move_args("right", [0.20, -0.15, 0.18, 0, 0, 0]))
    assert ev_rep_stall is not None
    collected[ev_rep_stall["event"]] = ev_rep_stall
    _, ev_stall = c.after_tool(
        "move",
        _move_args("right", [0.25, -0.15, 0.18, 0, 0, 0]),
        {
            "stop_reason": "stalled",
            "arms": {"right": {"pose": [0.25, -0.15, 0.22, 0, 0, 0], "position_error_m": 0.04}},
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

    # noop_empty_move
    c = _make_controller(right_pose=[0.25, -0.10, 0.25, 0, 0, 0.5])
    ev_noop = c.before_tool("move", _move_args("right", [0.252, -0.101, 0.25, 0, 0, 0.51]))
    assert ev_noop is not None
    collected[ev_noop["event"]] = ev_noop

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
    )
    _, ev_park = c.after_tool(
        "move",
        _move_args("right", _HOME_RIGHT),
        {"stop_reason": "reached", "arms": {"right": {"pose": _HOME_RIGHT, "opening_m": 0.08}}},
        steps_used=25,
        remaining_steps=485,
    )
    assert ev_park is not None
    collected[ev_park["event"]] = ev_park

    expected_events = {
        "empty_grasp_carry",
        "grip_slip",
        "grip_slip_carry",
        "repeat_unreachable",
        "consecutive_unreachable",
        "repeat_stalled",
        "consecutive_stall",
        "defer_target",
        "noop_empty_move",
        "empty_transit_overhead",
    }
    assert set(collected) == expected_events
    for event_name, payload in collected.items():
        serialized = json.dumps(payload, separators=(",", ":"))
        assert len(serialized) <= 220, f"{event_name} too long ({len(serialized)}): {serialized}"
        # Conservative upper bound on tokenizer tokens (~4 chars/token; whitespace words <= 35).
        assert len(serialized.split()) <= 35, event_name
        assert (len(serialized) + 3) // 4 <= 50, event_name


# ---------------------------------------------------------------------------
# 10. End-to-end Relay zero-step interrupt integration test (NO Podman)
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


_EMPTY_CARRY_PROGRAM = """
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
    results.append({"tool": "move", "workflow_pause": r2.get("workflow_pause"), "keys": sorted(r2)})
    r3 = robot.wait(steps=1)
    results.append({"tool": "wait", "keys": sorted(r3)})
except (robot.RobotStop, robot.RobotError) as err:
    stop_info = [getattr(err, "code", getattr(err, "reason", None)), str(err)]
print(json.dumps({"results": results, "stop": stop_info}))
"""


def test_relay_zero_step_empty_carry_interrupt_and_bubbling(workflow_rigs) -> None:
    # Even with stop_after_failure=True (P1 setting), `move` is a recovery tool so
    # without workflow_control it would run and burn simulator steps. With workflow_control,
    # before_tool blocks the lateral move at 0 extra simulator steps and pauses the relay!
    rig = workflow_rigs("on", workflow_control=WorkflowControlConfig(), stop_after_failure=True)
    transition = rig.bash(_EMPTY_CARRY_PROGRAM)

    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])

    assert report["results"][0]["tool"] == "grasp"
    assert report["results"][0]["contact"] is False
    assert report["results"][1]["tool"] == "move"
    assert report["results"][1]["workflow_pause"]["event"] == "empty_grasp_carry"
    assert report["results"][1]["workflow_pause"]["zero_step"] is True
    assert len(report["results"]) == 2  # `wait` was refused before dispatch!
    assert report["stop"] is not None
    assert report["stop"][0] == "workflow_paused"

    # Verify 0 extra simulator steps consumed by the blocked `move` turn!
    evidence = rig.env.execution_evidence
    turns = evidence["turns"]
    assert [t["request"]["tool_id"] for t in turns] == ["read", "grasp", "move"]
    grasp_turn, move_turn = turns[1], turns[2]
    assert grasp_turn["episode_steps_after"] > grasp_turn["episode_steps_before"]
    assert move_turn["episode_steps_after"] == move_turn["episode_steps_before"]
    assert move_turn["disposition"] == "rejected"
    assert move_turn["workflow_pause"]["event"] == "empty_grasp_carry"
    assert rig.rpc.tick == grasp_turn["episode_steps_after"]

    # Verify RobotRelay recorded workflow_pause and refused the subsequent call.
    relay_call = evidence["robot_relay"]["calls"][0]
    assert relay_call["workflow_pause"]["event"] == "empty_grasp_carry"
    assert relay_call["refused"] == {"workflow_paused": 1}

    # Verify enclosing bash step bubbled workflow_pause AND fresh RGB images!
    outer_obs = json.loads(transition.observation)
    assert outer_obs["workflow_pause"]["event"] == "empty_grasp_carry"
    assert outer_obs["workflow_pause"]["zero_step"] is True
    image_blocks = rig.env.last_image_blocks()
    labels = [b["text"] for b in image_blocks if b.get("type") == "text"]
    assert labels == ["HEAD", "LEFT_WRIST", "RIGHT_WRIST"]
    assert sum(1 for b in image_blocks if b.get("type") == "image_url") == 3

    # Verify controller telemetry counts.
    wf_snap = evidence["workflow_control"]
    assert wf_snap["counts"]["zero_step_blocks"] == 1
    assert wf_snap["counts"]["empty_grasp_blocks"] == 1
    assert wf_snap["counts"]["relay_pauses"] == 1


def test_relay_workflow_control_off_emits_no_workflow_keys(workflow_rigs) -> None:
    rig = workflow_rigs("off", workflow_control=None, stop_after_failure=False)
    transition = rig.bash(_EMPTY_CARRY_PROGRAM)

    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])

    # All three calls execute without workflow interruption and move consumes simulator steps.
    assert [r["tool"] for r in report["results"]] == ["grasp", "move", "wait"]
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
    move_turn = evidence["turns"][2]
    assert move_turn["request"]["tool_id"] == "move"
    assert move_turn["episode_steps_after"] > move_turn["episode_steps_before"]
    for turn in evidence["turns"]:
        assert "workflow_pause" not in turn
        assert "workflow_push" not in turn


_EMPTY_TRANSIT_PUSH_PROGRAM = """
import json
import robot

results = []
stop_info = None
try:
    r1 = robot.grasp(arms=["left"])
    results.append({"tool": "grasp", "contact": r1["arms"]["left"]["contact"], "keys": sorted(r1)})
    r2 = robot.release(arms=["left"])
    results.append({"tool": "release", "keys": sorted(r2)})
    pose1 = list(r2["arms"]["left"]["pose"])
    pose1[2] += 0.10
    r3 = robot.move(targets=[{"arm": "left", "pose": pose1}])
    results.append({"tool": "move1", "workflow_push": r3.get("workflow_push"), "keys": sorted(r3)})
    pose2 = list(r3["arms"]["left"]["pose"])
    pose2[0] += 0.10
    r4 = robot.move(targets=[{"arm": "left", "pose": pose2}])
    results.append({"tool": "move2", "workflow_push": r4.get("workflow_push"), "keys": sorted(r4)})
    r5 = robot.wait(steps=1)
    results.append({"tool": "wait", "keys": sorted(r5)})
except (robot.RobotStop, robot.RobotError) as err:
    stop_info = [getattr(err, "code", getattr(err, "reason", None)), str(err)]
print(json.dumps({"results": results, "stop": stop_info}))
"""


def test_relay_non_blocking_workflow_push_bubbles_without_halting_bash(workflow_rigs) -> None:
    rig = workflow_rigs(
        "push",
        workflow_control=WorkflowControlConfig(),
        stop_after_failure=True,
        max_episode_steps=400,
    )
    transition = rig.bash(_EMPTY_TRANSIT_PUSH_PROGRAM)

    output = rig.outputs[-1]
    assert output.returncode == 0, output.stderr
    report = json.loads(output.stdout.splitlines()[-1])

    # Non-blocking push MUST NOT halt the bash script: subsequent wait(steps=1) succeeds.
    assert [row["tool"] for row in report["results"]] == [
        "grasp",
        "release",
        "move1",
        "move2",
        "wait",
    ]
    assert report["stop"] is None
    assert report["results"][0]["contact"] is True
    assert report["results"][2]["workflow_push"] is None
    assert report["results"][3]["workflow_push"]["event"] == "empty_transit_overhead"
    assert "workflow_pause" not in report["results"][3]["keys"]

    # Enclosing bash observation bubbles workflow_push cleanly with zero workflow_pause.
    outer_obs = json.loads(transition.observation)
    assert outer_obs["workflow_push"]["event"] == "empty_transit_overhead"
    assert "workflow_pause" not in outer_obs

    evidence = rig.env.execution_evidence
    relay_call = evidence["robot_relay"]["calls"][0]
    assert relay_call["workflow_push"]["event"] == "empty_transit_overhead"
    assert "workflow_pause" not in relay_call
    assert relay_call["refused"] == {}

    counts = evidence["workflow_control"]["counts"]
    assert counts["empty_transit_pushes"] == 1
    assert counts["relay_pauses"] == 0


# ---------------------------------------------------------------------------
# 11. RobotEnvironment grasp -> vla_act -> move telemetry resync integration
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
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.VLA_ACT_SPEC, dt.FINISH_SPEC)),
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

        # Move right arm 12cm away from home (outside the 6cm home exemption).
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

        # Rigid grasp misses (contact=False) -> sets empty_grasp_pending on right arm.
        tr_grasp = env.step(
            {
                "id": "call-2",
                "type": "function",
                "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
            }
        )
        grasp_obs = json.loads(tr_grasp.observation)
        assert grasp_obs["arms"]["right"]["contact"] is False

        # vla_act MUST NOT attach workflow_pause/workflow_push, MUST increment vla_bypassed,
        # and MUST resync arm pose (+6cm) while clearing stale empty_grasp_pending/fault state.
        tr_vla = env.step(
            {
                "id": "call-3",
                "type": "function",
                "function": {
                    "name": "vla_act",
                    "arguments": json.dumps(
                        {"instruction": "re-grasp the block", "max_actions": 5}
                    ),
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
        vla_turn = env.execution_evidence["turns"][2]
        assert vla_turn["request"]["tool_id"] == "vla_act"
        assert "workflow_pause" not in vla_turn
        assert "workflow_push" not in vla_turn

        # Subsequent 6cm lateral move back to pre_vla_pose MUST NOT be falsely blocked by
        # empty_grasp_carry (flag cleared) OR noop_empty_move (arm pose resynced from VLA)!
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

        move_turn = env.execution_evidence["turns"][3]
        assert move_turn["disposition"] == "dispatch_returned"
        assert move_turn["episode_steps_after"] > move_turn["episode_steps_before"]
        counts = env.execution_evidence["workflow_control"]["counts"]
        assert counts["zero_step_blocks"] == 0
        assert counts["empty_grasp_blocks"] == 0
        assert counts["noop_move_blocks"] == 0
    finally:
        env.close()
        episode.close()
