# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Closed-loop orchestration planners (VLA escalation and empty-arm stall recovery)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.environment._workflow_control.capability import (
    PROFILE_OPENING_VLA,
    PROFILE_PRECISION_CONTACT_HYBRID,
)
from alphaapollo.domains.robotics.environment._workflow_control.config import (
    STALL_RECOVERY_COOLDOWN_STEPS,
    STALL_RECOVERY_HOME_RESET_WINDOW_STEPS,
    STALL_RECOVERY_MIN_REMAINING_STEPS,
    STALL_RECOVERY_SEVERE_STALL_TRIGGER,
    STALL_RECOVERY_STALL_RECENCY_STEPS,
    VLA_ESCALATION_MIN_RELEASE_CYCLES,
    VLA_ESCALATION_MIN_REMAINING_STEPS,
    handback_reserve_steps,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.environment._workflow_control.controller import (
        WorkflowTelemetryController,
    )


def plan_vla_escalation(
    ctrl: WorkflowTelemetryController,
    *,
    steps_used: int,
    remaining_steps: int | None,
    budget: int,
) -> dict[str, Any] | None:
    """Decide whether to trigger a bounded closed-loop ``vla_act`` escalation."""

    profile = ctrl._capability_profile
    reserve = (
        0
        if profile.allow_vla_completion
        else handback_reserve_steps(budget, has_step_budget=remaining_steps is not None)
    )
    min_remaining = max(VLA_ESCALATION_MIN_REMAINING_STEPS, reserve + 40)
    if (
        not profile.escalation_eligible
        or ctrl._escalations_used >= ctrl._config.max_escalations
        or ctrl._agent_called_vla
        or (remaining_steps is not None and remaining_steps < min_remaining)
        or (steps_used - ctrl._last_escalation_step) < 120
    ):
        return None

    stall_threshold = max(80, int(budget * profile.stall_step_fraction_trigger))
    trigger: str | None = None
    if (
        profile.profile == PROFILE_PRECISION_CONTACT_HYBRID
        and steps_used == 0
        and ctrl._robot_actions == 0
    ):
        trigger = "precision_contact_clean_opening_vla"
    elif (
        profile.profile == PROFILE_OPENING_VLA
        and ctrl._robot_actions >= 2
        and (
            ctrl._open_loop_fault_score >= profile.fault_trigger_threshold
            or ctrl._open_loop_stall_steps >= stall_threshold
            or (
                profile.budget_cycle_fraction_trigger is not None
                and steps_used >= int(budget * profile.budget_cycle_fraction_trigger)
            )
        )
    ):
        trigger = "opening_vla_open_loop_fallback"
    elif (
        profile.profile != PROFILE_OPENING_VLA
        and ctrl._open_loop_fault_score >= profile.fault_trigger_threshold
        and ctrl._open_loop_stall_steps >= stall_threshold
    ):
        trigger = "open_loop_fault_and_stall_lock"
    elif profile.profile == PROFILE_PRECISION_CONTACT_HYBRID and (
        ctrl._open_loop_fault_score >= profile.fault_trigger_threshold
        or ctrl._open_loop_stall_steps >= stall_threshold
    ):
        trigger = "precision_contact_fault_burst"
    elif (
        profile.budget_cycle_fraction_trigger is not None
        and steps_used >= int(budget * profile.budget_cycle_fraction_trigger)
        and ctrl._open_loop_release_cycles >= VLA_ESCALATION_MIN_RELEASE_CYCLES
    ):
        trigger = "precision_contact_budget_cycle_stall"

    if trigger is None:
        return None
    return {
        "kind": "vla_escalation",
        "trigger": trigger,
        "profile": profile.profile,
        "allow_vla_completion": profile.allow_vla_completion,
        "max_chunks": profile.max_escalation_chunks,
        "chunk_actions": ctrl._config.vla_chunk_actions,
        "episode_budget": budget,
        "open_loop_fault_score": ctrl._open_loop_fault_score,
        "open_loop_stall_steps": ctrl._open_loop_stall_steps,
        "open_loop_release_cycles": ctrl._open_loop_release_cycles,
    }


def plan_stall_recovery(
    ctrl: WorkflowTelemetryController,
    *,
    steps_used: int,
    remaining_steps: int | None,
) -> dict[str, Any] | None:
    """Decide whether an empty stalled arm needs a vertical lift or 6-DOF home reset."""

    if (
        ctrl._deformable_regime
        or ctrl._stall_recoveries_used >= ctrl._config.max_stall_recoveries
        or (remaining_steps is not None and remaining_steps < STALL_RECOVERY_MIN_REMAINING_STEPS)
    ):
        return None
    for arm_name in ("left", "right"):
        state = ctrl._arms[arm_name]
        # Never auto-lift an arm holding an object (e.g. tight placement or
        # covering contact stalls); only recover empty arms stuck in singularity.
        if state.holding or state.holding_thin:
            continue
        if state.consecutive_severe_stalls < STALL_RECOVERY_SEVERE_STALL_TRIGGER:
            continue
        if (steps_used - state.last_severe_stall_step) > STALL_RECOVERY_STALL_RECENCY_STEPS:
            continue
        if state.pose is None:
            continue
        if (steps_used - state.last_recovery_step) < STALL_RECOVERY_COOLDOWN_STEPS:
            continue
        recently_lifted = (
            steps_used - state.last_vertical_recovery_step <= STALL_RECOVERY_HOME_RESET_WINDOW_STEPS
        )
        has_home = state.home_pose is not None or state.home_xyz is not None
        mode = "home_reset" if (recently_lifted and has_home) else "vertical_lift"
        return {
            "kind": "stall_recovery",
            "arm": arm_name,
            "mode": mode,
            "current_pose": list(state.pose),
            "home_pose": list(state.home_pose) if state.home_pose is not None else None,
            "home_xyz": list(state.home_xyz) if state.home_xyz is not None else None,
            "holding": False,
        }
    return None


def plan_active_orchestration(
    ctrl: WorkflowTelemetryController,
    *,
    steps_used: int,
    remaining_steps: int | None,
    vla_available: bool,
) -> dict[str, Any] | None:
    """Return the next closed-loop action to execute after a turn, or ``None``."""

    if not ctrl._config.active_orchestration_enabled:
        return None
    budget = ctrl._effective_step_budget(steps_used, remaining_steps)
    if ctrl._config.vla_escalation and vla_available:
        plan = plan_vla_escalation(
            ctrl, steps_used=steps_used, remaining_steps=remaining_steps, budget=budget
        )
        if plan is not None:
            return plan
    if ctrl._config.active_stall_recovery:
        return plan_stall_recovery(ctrl, steps_used=steps_used, remaining_steps=remaining_steps)
    return None


def arm_handoff_state(ctrl: WorkflowTelemetryController) -> dict[str, dict[str, Any]]:
    """Expose current arm poses/holding/opening for safe closed-loop handoff preparation."""

    return {
        name: {
            "pose": list(state.pose) if state.pose is not None else None,
            "home_xyz": list(state.home_xyz) if state.home_xyz is not None else None,
            "opening_m": state.opening_m,
            "holding": state.holding or state.holding_thin,
        }
        for name, state in ctrl._arms.items()
    }


def record_vla_escalation(
    ctrl: WorkflowTelemetryController,
    *,
    steps_used: int,
    trigger: str,
    chunks: int,
    vla_steps: int,
    stop_reason: str,
    handed_back: bool,
) -> None:
    ctrl._escalations_used += 1
    ctrl._last_escalation_step = steps_used
    ctrl._open_loop_fault_score = 0
    ctrl._open_loop_stall_steps = 0
    ctrl._open_loop_release_cycles = 0
    ctrl._counts["vla_escalations"] += 1
    ctrl._counts["vla_escalation_chunks"] += max(0, int(chunks))
    if handed_back:
        ctrl._counts["vla_handbacks"] += 1
    ctrl._record_event(
        "vla_escalation",
        {
            "trigger": trigger,
            "profile": ctrl._capability_profile.profile,
            "chunks": chunks,
            "vla_steps": vla_steps,
            "stop_reason": stop_reason,
            "handed_back": handed_back,
        },
    )


def record_stall_recovery(
    ctrl: WorkflowTelemetryController,
    *,
    arm: str,
    mode: str,
    steps_used: int,
    stop_reason: str,
) -> None:
    ctrl._stall_recoveries_used += 1
    ctrl._counts["stall_recoveries"] += 1
    if mode == "home_reset":
        ctrl._counts["home_resets"] += 1
    state = ctrl._arms.get(arm)
    if state is not None:
        state.consecutive_severe_stalls = 0
        state.consecutive_stalls = 0
        state.clear_last_fault()
        state.last_recovery_step = steps_used
        if mode == "vertical_lift":
            state.last_vertical_recovery_step = steps_used
    ctrl._record_event(
        "stall_recovery",
        {"arm": arm, "mode": mode, "stop_reason": stop_reason},
    )
