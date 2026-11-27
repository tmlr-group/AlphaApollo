# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Post-move phase evaluation pipeline for :class:`WorkflowTelemetryController`.

Each helper owns one complete decision or phase transition after a ``move`` tool
call:
1. Empty-grasp carry observation and rigid grip-slip detection.
2. Unreachable move accounting (repeat, consecutive, and spatial DEFER).
3. Stalled move accounting with intentional contact-press exclusion.
4. Reached-move progress reset and direct-only 2nd-hop empty-transit detection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    _STALL_POS_ERROR_M,
    CLOSED_JAW_PRESS_MAX_OPENING_M,
    CONSEC_UNREACH_COOLDOWN_ACTIONS,
    CONSEC_UNREACH_COOLDOWN_STEPS,
    EMPTY_CARRY_LATERAL_M,
    EMPTY_CARRY_UPWARD_MAX_M,
    EMPTY_TRANSIT_COOLDOWN_STEPS,
    EMPTY_TRANSIT_MAX_HINTS,
    EMPTY_TRANSIT_MIN_REMAINING_STEPS,
    EMPTY_TRANSIT_MIN_TRAVEL_M,
    GRIP_SLIP_MAX_OPENING_M,
    GRIP_SLIP_MIN_DROP_M,
    GRIP_SLIP_MIN_TRAVEL_M,
    LIFT_CHECK_MIN_DZ_M,
    PROGRESS_RESET_TRAVEL_M,
    REPEAT_FAULT_ANGLE_RAD,
    REPEAT_FAULT_POS_M,
    SEVERE_STALL_POS_ERROR_M,
    VERTICAL_PRESS_MAX_LATERAL_M,
    VERTICAL_PRESS_MAX_OPENING_M,
    VERTICAL_PRESS_MIN_DOWN_DZ_M,
)
from alphaapollo.domains.robotics.environment._workflow_control.messages import (
    format_consecutive_stall_push,
    format_consecutive_unreachable_push,
    format_empty_grasp_carry_push,
    format_empty_transit_overhead_push,
    format_grip_slip_push,
    format_repeat_stalled_push,
    format_repeat_unreachable_push,
)
from alphaapollo.domains.robotics.environment._workflow_control.state import (
    ArmState,
    Pose6,
    dist3,
    expire_arm_windows,
    is_near_home,
    max_rot_diff,
    parse_move_targets,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.environment._workflow_control.controller import (
        WorkflowTelemetryController,
    )


def _is_repeat_fault_target(
    state: ArmState,
    target_pose: Pose6,
    *,
    kind: str,
) -> bool:
    return (
        state.last_fault_pose is not None
        and state.last_fault_kind == kind
        and state.last_fault_age <= 2
        and not is_near_home(state, target_pose[:3])
        and dist3(state.last_fault_pose[:3], target_pose[:3]) <= REPEAT_FAULT_POS_M
        and max_rot_diff(state.last_fault_pose, target_pose) <= REPEAT_FAULT_ANGLE_RAD
    )


def _is_intentional_contact_press(
    state: ArmState,
    pre_pose: Pose6 | None,
    target_pose: Pose6,
) -> bool:
    """Return True for expected contact stalls during closed/narrow-jaw pressing."""

    if state.holding or state.holding_thin or state.opening_m is None:
        return False
    if state.opening_m <= CLOSED_JAW_PRESS_MAX_OPENING_M:
        return True
    if pre_pose is None or state.opening_m > VERTICAL_PRESS_MAX_OPENING_M:
        return False
    lateral = math.hypot(target_pose[0] - pre_pose[0], target_pose[1] - pre_pose[1])
    dz = target_pose[2] - pre_pose[2]
    return lateral <= VERTICAL_PRESS_MAX_LATERAL_M and dz <= -VERTICAL_PRESS_MIN_DOWN_DZ_M


def _evaluate_empty_grasp_carry(
    ctrl: WorkflowTelemetryController,
    *,
    targets: Mapping[str, Pose6],
    pre_poses: Mapping[str, Pose6 | None],
    stop_reason: Any,
) -> dict[str, Any] | None:
    if stop_reason == "unreachable":
        return None
    push: dict[str, Any] | None = None
    for arm, target_pose in targets.items():
        state = ctrl._arms[arm]
        if not state.empty_grasp_pending:
            continue
        pre = pre_poses.get(arm)
        is_small_retract = False
        is_lift_check = False
        is_vertical_descent = False
        if pre is not None:
            lateral = math.hypot(target_pose[0] - pre[0], target_pose[1] - pre[1])
            dz = target_pose[2] - pre[2]
            is_small_retract = (
                lateral <= EMPTY_CARRY_LATERAL_M and 0.0 <= dz <= EMPTY_CARRY_UPWARD_MAX_M
            )
            is_lift_check = (
                stop_reason == "reached" and is_small_retract and dz >= LIFT_CHECK_MIN_DZ_M
            )
            is_vertical_descent = lateral <= EMPTY_CARRY_LATERAL_M and dz < 0.0
        if is_lift_check or is_vertical_descent:
            # Prompt +3cm lift check completed, or vertical descent
            # (re-approach / button press, not a lateral carry).
            state.empty_grasp_pending = False
        elif not is_small_retract:
            state.empty_grasp_pending = False
            if push is None:
                push = ctrl._emit_push(
                    "empty_grasp_pushes",
                    "empty_grasp_carry",
                    format_empty_grasp_carry_push(arm),
                )
    return push


def _evaluate_grip_slip(
    ctrl: WorkflowTelemetryController,
    *,
    steps_used: int,
) -> dict[str, Any] | None:
    slip_push: dict[str, Any] | None = None
    for arm, state in ctrl._arms.items():
        if (
            not state.holding
            or state.grasp_xyz is None
            or state.grasp_opening_m is None
            or state.pose is None
        ):
            continue
        travel = dist3(state.grasp_xyz, state.pose[:3])
        if (
            travel >= GRIP_SLIP_MIN_TRAVEL_M
            and state.opening_m is not None
            and state.opening_m <= GRIP_SLIP_MAX_OPENING_M
            and (state.grasp_opening_m - state.opening_m) >= GRIP_SLIP_MIN_DROP_M
        ):
            state.holding = False
            grasp_xy = (state.grasp_xyz[0], state.grasp_xyz[1])
            state.grasp_xyz = None
            state.grasp_opening_m = None
            if slip_push is None:
                slip_push = ctrl._emit_push(
                    "grip_slip_pushes",
                    "grip_slip",
                    format_grip_slip_push(arm),
                )
            ctrl._record_region_failure(
                grasp_xy,
                is_grasp_fault=True,
                steps_used=steps_used,
                allow_trigger=False,
            )
            ctrl._note_open_loop_fault(weight=2)
    return slip_push


def _evaluate_unreachable_move(
    ctrl: WorkflowTelemetryController,
    *,
    targets: Mapping[str, Pose6],
    receipt: Mapping[str, Any],
    steps_used: int,
) -> dict[str, Any] | None:
    raw_unreach = receipt.get("unreachable_arms")
    if isinstance(raw_unreach, (list, tuple)):
        faulted_arms = [a for a in raw_unreach if isinstance(a, str) and a in targets]
    else:
        faulted_arms = []
    if not faulted_arms:
        faulted_arms = list(targets)
    for arm in targets:
        if arm not in faulted_arms:
            ctrl._arms[arm].consecutive_unreachable = 0

    single_arm = len(targets) == 1
    push: dict[str, Any] | None = None
    for arm in faulted_arms:
        target_pose = targets[arm]
        state = ctrl._arms[arm]
        is_repeat = (
            ctrl._config.motion_fault_guard
            and single_arm
            and _is_repeat_fault_target(state, target_pose, kind="unreachable")
        )
        state.consecutive_unreachable += 1
        state.consecutive_stalls = 0
        state.consecutive_severe_stalls = 0
        ctrl._note_open_loop_fault(weight=1)
        if single_arm and not is_near_home(state, target_pose[:3]):
            state.last_fault_pose = target_pose
            state.last_fault_kind = "unreachable"
            state.last_fault_age = 0
        defer = ctrl._record_region_failure(
            (target_pose[0], target_pose[1]),
            is_grasp_fault=False,
            steps_used=steps_used,
        )
        consec_cd_ok = (
            ctrl._robot_actions - ctrl._last_consec_unreach_action
            >= CONSEC_UNREACH_COOLDOWN_ACTIONS
            and steps_used - ctrl._last_consec_unreach_step >= CONSEC_UNREACH_COOLDOWN_STEPS
        )
        if defer is not None:
            push = defer
        elif is_repeat:
            push = ctrl._emit_push(
                "repeat_fault_pushes",
                "repeat_unreachable",
                format_repeat_unreachable_push(arm),
            )
        elif (
            ctrl._config.motion_fault_guard
            and single_arm
            and state.consecutive_unreachable >= 2
            and consec_cd_ok
            and push is None
        ):
            ctrl._last_consec_unreach_action = ctrl._robot_actions
            ctrl._last_consec_unreach_step = steps_used
            push = ctrl._emit_push(
                "consecutive_unreachable_pushes",
                "consecutive_unreachable",
                format_consecutive_unreachable_push(arm),
            )
    return push


def _evaluate_stalled_move(
    ctrl: WorkflowTelemetryController,
    *,
    targets: Mapping[str, Pose6],
    arms_block: Mapping[str, Any],
    pre_poses: Mapping[str, Pose6 | None],
    move_steps: Any,
    steps_used: int,
) -> dict[str, Any] | None:
    single_arm = len(targets) == 1
    defer_push: dict[str, Any] | None = None
    repeat_candidate: tuple[str, float] | None = None
    consec_candidate: tuple[str, float] | None = None
    recorded_stall_steps = False
    for arm, target_pose in targets.items():
        entry = arms_block.get(arm)
        if not isinstance(entry, Mapping):
            continue
        err = entry.get("position_error_m")
        if (
            isinstance(err, bool)
            or not isinstance(err, (int, float))
            or not math.isfinite(err)
            or err <= _STALL_POS_ERROR_M
        ):
            ctrl._arms[arm].consecutive_stalls = 0
            ctrl._arms[arm].consecutive_severe_stalls = 0
            continue
        state = ctrl._arms[arm]
        if _is_intentional_contact_press(state, pre_poses.get(arm), target_pose):
            # Expected contact stall during intentional pressing/pushing with a
            # non-holding closed/narrow gripper; do not count toward DEFER/stalls.
            state.consecutive_stalls = 0
            state.consecutive_severe_stalls = 0
            continue

        is_repeat = (
            ctrl._config.motion_fault_guard
            and single_arm
            and err > SEVERE_STALL_POS_ERROR_M
            and _is_repeat_fault_target(state, target_pose, kind="stalled")
        )
        state.consecutive_stalls += 1
        if err > SEVERE_STALL_POS_ERROR_M and not is_near_home(state, target_pose[:3]):
            state.consecutive_severe_stalls += 1
            state.last_severe_stall_step = steps_used
            ctrl._note_open_loop_fault(weight=1)
        else:
            state.consecutive_severe_stalls = 0
        if (
            not recorded_stall_steps
            and not isinstance(move_steps, bool)
            and isinstance(move_steps, (int, float))
            and math.isfinite(move_steps)
            and move_steps > 0
        ):
            ctrl._note_stall_steps(int(move_steps))
            recorded_stall_steps = True
        if (
            single_arm
            and err > SEVERE_STALL_POS_ERROR_M
            and not is_near_home(state, target_pose[:3])
        ):
            state.last_fault_pose = target_pose
            state.last_fault_kind = "stalled"
            state.last_fault_age = 0
        defer = ctrl._record_region_failure(
            (target_pose[0], target_pose[1]),
            is_grasp_fault=False,
            steps_used=steps_used,
            allow_trigger=defer_push is None,
        )
        if defer is not None:
            defer_push = defer
        elif is_repeat and repeat_candidate is None:
            repeat_candidate = (arm, float(err))
        elif (
            ctrl._config.motion_fault_guard
            and state.consecutive_stalls >= 2
            and consec_candidate is None
        ):
            consec_candidate = (arm, float(err))

    if defer_push is not None:
        return defer_push
    if repeat_candidate is not None:
        arm, err = repeat_candidate
        return ctrl._emit_push(
            "repeat_fault_pushes",
            "repeat_stalled",
            format_repeat_stalled_push(arm, err),
        )
    if consec_candidate is not None:
        arm, err = consec_candidate
        return ctrl._emit_push(
            "consecutive_stall_pushes",
            "consecutive_stall",
            format_consecutive_stall_push(arm, err),
        )
    return None


def _reset_progress_on_non_fault_move(
    ctrl: WorkflowTelemetryController,
    *,
    targets: Mapping[str, Pose6],
    pre_poses: Mapping[str, Pose6 | None],
    stop_reason: Any,
) -> None:
    for arm in targets:
        state = ctrl._arms[arm]
        state.consecutive_stalls = 0
        if stop_reason == "reached":
            pre = pre_poses.get(arm)
            if (
                pre is not None
                and state.pose is not None
                and dist3(pre[:3], state.pose[:3]) >= PROGRESS_RESET_TRAVEL_M
            ):
                state.consecutive_severe_stalls = 0
                state.clear_last_fault()


def _evaluate_empty_transit(
    ctrl: WorkflowTelemetryController,
    *,
    targets: Mapping[str, Pose6],
    pre_poses: Mapping[str, Pose6 | None],
    move_steps: Any,
    steps_used: int,
    remaining_steps: int | None,
    is_relayed: bool,
) -> dict[str, Any] | None:
    direct_hint_eligible = (
        ctrl._config.empty_transit_guard
        and not is_relayed
        and len(targets) == 1
        and ctrl._empty_transit_hints_sent < EMPTY_TRANSIT_MAX_HINTS
        and (remaining_steps is None or remaining_steps > EMPTY_TRANSIT_MIN_REMAINING_STEPS)
        and steps_used - ctrl._last_empty_transit_step >= EMPTY_TRANSIT_COOLDOWN_STEPS
    )
    if not direct_hint_eligible:
        for arm in targets:
            state = ctrl._arms[arm]
            if not state.holding and not state.holding_thin and state.released_recently:
                state.post_release_empty_moves += 1
        return None

    arm, target_pose = next(iter(targets.items()))
    state = ctrl._arms[arm]
    if state.holding or state.holding_thin or not state.released_recently:
        return None

    state.post_release_empty_moves += 1
    pre = pre_poses.get(arm)
    travel = dist3(pre[:3], target_pose[:3]) if pre is not None else 0.0
    if (
        state.post_release_empty_moves >= 2
        and travel >= EMPTY_TRANSIT_MIN_TRAVEL_M
        and not is_near_home(state, target_pose[:3])
    ):
        ctrl._last_empty_transit_step = steps_used
        ctrl._empty_transit_hints_sent += 1
        state.released_recently = False
        return ctrl._emit_push(
            "empty_transit_pushes",
            "empty_transit_overhead",
            format_empty_transit_overhead_push(arm, move_steps),
        )
    return None


def evaluate_after_move(
    ctrl: WorkflowTelemetryController,
    *,
    arguments: Mapping[str, Any],
    receipt: Mapping[str, Any],
    pre_poses: Mapping[str, Pose6 | None],
    steps_used: int,
    remaining_steps: int | None,
    is_relayed: bool,
) -> dict[str, Any] | None:
    """Run all post-move telemetry transitions and return at most one Push event."""

    stop_reason = receipt.get("stop_reason")
    move_steps = receipt.get("steps_used")
    arms_block = receipt.get("arms")
    targets = parse_move_targets(arguments, ctrl._arms)

    expire_arm_windows(ctrl._arms, robot_actions=ctrl._robot_actions, steps_used=steps_used)

    # 1. Conditional empty-grasp observation & in-transit rigid grip-slip Push (non-blocking).
    if ctrl._config.empty_carry_guard and not ctrl._soft_material_cue:
        carry_push = _evaluate_empty_grasp_carry(
            ctrl, targets=targets, pre_poses=pre_poses, stop_reason=stop_reason
        )
        if carry_push is not None:
            return carry_push
        slip_push = _evaluate_grip_slip(ctrl, steps_used=steps_used)
        if slip_push is not None:
            return slip_push

    # 2. Unreachable moves (non-blocking; uses unreachable_arms on bimanual calls).
    if stop_reason == "unreachable":
        return _evaluate_unreachable_move(
            ctrl, targets=targets, receipt=receipt, steps_used=steps_used
        )

    for arm in targets:
        ctrl._arms[arm].consecutive_unreachable = 0

    # 3. Stalled moves during grasp/place approach (excludes closed-jaw press/push contact).
    if stop_reason == "stalled" and isinstance(arms_block, Mapping):
        return _evaluate_stalled_move(
            ctrl,
            targets=targets,
            arms_block=arms_block,
            pre_poses=pre_poses,
            move_steps=move_steps,
            steps_used=steps_used,
        )

    # 4. Progress reset on reached moves + direct-only non-home 2nd-hop empty-transit Push.
    _reset_progress_on_non_fault_move(
        ctrl, targets=targets, pre_poses=pre_poses, stop_reason=stop_reason
    )
    if stop_reason == "reached":
        return _evaluate_empty_transit(
            ctrl,
            targets=targets,
            pre_poses=pre_poses,
            move_steps=move_steps,
            steps_used=steps_used,
            remaining_steps=remaining_steps,
            is_relayed=is_relayed,
        )
    return None
