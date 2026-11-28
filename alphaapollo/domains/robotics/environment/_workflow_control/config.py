# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Configuration, provenance digest, and tuned telemetry thresholds for workflow control."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.environment.robot_relay import STALL_TOLERANCE_M

WORKFLOW_HINTS_PROTOCOL = "workflow_control_hints"
WORKFLOW_CLOSED_LOOP_PROTOCOL = "workflow_control_closed_loop"


def _compute_implementation_sha256() -> str:
    """Hash all implementation modules in ``_workflow_control`` for provenance."""

    digest = hashlib.sha256()
    package_dir = Path(__file__).resolve().parent
    for path in sorted(package_dir.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


WORKFLOW_CONTROL_IMPLEMENTATION_SHA256 = _compute_implementation_sha256()

# Threshold provenance: workflow-hint thresholds tuned iteratively on RoboDojo layout 0-1
# episodes (400-1000 step budgets); closed-loop step thresholds scale proportionally with
# max_episode_steps when available.
GRASP_HOLD_MIN_OPENING_M = 0.008
GRIP_SLIP_MAX_OPENING_M = 0.003
GRIP_SLIP_MIN_DROP_M = 0.006
GRIP_SLIP_MIN_TRAVEL_M = 0.025
EMPTY_CARRY_LATERAL_M = 0.04
LIFT_CHECK_MIN_DZ_M = 0.02
EMPTY_CARRY_UPWARD_MAX_M = 0.12
EMPTY_GRASP_EXPIRE_ACTIONS = 3
EMPTY_GRASP_EXPIRE_STEPS = 40
CLOSED_JAW_PRESS_MAX_OPENING_M = 0.005
VERTICAL_PRESS_MAX_OPENING_M = 0.015
VERTICAL_PRESS_MAX_LATERAL_M = 0.02
VERTICAL_PRESS_MIN_DOWN_DZ_M = 0.005
_STALL_POS_ERROR_M = STALL_TOLERANCE_M
SEVERE_STALL_POS_ERROR_M = 0.03
REPEAT_FAULT_POS_M = 0.015
REPEAT_FAULT_ANGLE_RAD = 0.1745  # ~10 degrees
PROGRESS_RESET_TRAVEL_M = 0.02
CONSEC_UNREACH_COOLDOWN_ACTIONS = 4
CONSEC_UNREACH_COOLDOWN_STEPS = 30
DEFER_CLUSTER_RADIUS_M = 0.10
DEFER_RESET_RADIUS_M = 0.12
DEFER_MIN_FAILURES = 3
DEFER_CONSECUTIVE_GRASP_FAILURES = 2
DEFER_WINDOW_ACTIONS = 12
DEFER_WINDOW_STEPS = 150
DEFER_COOLDOWN_ACTIONS = 8
DEFER_COOLDOWN_STEPS = 60
RELEASED_RECENTLY_EXPIRE_ACTIONS = 4
RELEASED_RECENTLY_EXPIRE_STEPS = 60
EMPTY_TRANSIT_MIN_TRAVEL_M = 0.06
EMPTY_TRANSIT_MIN_REMAINING_STEPS = 150
EMPTY_TRANSIT_COOLDOWN_STEPS = 100
EMPTY_TRANSIT_MAX_HINTS = 3
HOME_PROXIMITY_M = 0.06

# Active closed-loop orchestration bounds.
CLOSED_LOOP_DEFAULT_EPISODE_STEP_BUDGET = 1000
VLA_ESCALATION_MIN_REMAINING_STEPS = 120
VLA_ESCALATION_MIN_RELEASE_CYCLES = 4
VLA_ESCALATION_HANDBACK_RESERVE_FRACTION = 0.15
VLA_ESCALATION_HANDBACK_RESERVE_MIN = 80
VLA_ESCALATION_HANDBACK_RESERVE_MAX = 150
VLA_ESCALATION_MIN_ACTION_BUDGET = 20
VLA_ESCALATION_LOW_MOTION_M = 0.025
VLA_ESCALATION_SAFE_CLEAR_DZ_M = 0.08
VLA_ESCALATION_SAFE_CLEAR_Z_FLOOR_M = 0.22
VLA_ESCALATION_CLOSED_OPENING_M = 0.015
STALL_RECOVERY_SEVERE_STALL_TRIGGER = 2
STALL_RECOVERY_STALL_RECENCY_STEPS = 10
STALL_RECOVERY_LIFT_DZ_M = 0.10
STALL_RECOVERY_COOLDOWN_STEPS = 45
STALL_RECOVERY_HOME_RESET_WINDOW_STEPS = 70
STALL_RECOVERY_MIN_REMAINING_STEPS = 40


def handback_reserve_steps(budget: int, *, has_step_budget: bool = True) -> int:
    """Compute steps reserved for P1 after a bounded closed-loop VLA escalation."""

    if not has_step_budget:
        return 0
    return max(
        VLA_ESCALATION_HANDBACK_RESERVE_MIN,
        min(
            VLA_ESCALATION_HANDBACK_RESERVE_MAX,
            int(budget * VLA_ESCALATION_HANDBACK_RESERVE_FRACTION),
        ),
    )


_GUARD_KEYS = (
    "empty_carry_guard",
    "motion_fault_guard",
    "defer_guard",
    "empty_transit_guard",
)
_CLOSED_LOOP_BOOL_KEYS = (
    "vla_escalation",
    "active_stall_recovery",
)
_CLOSED_LOOP_INT_BOUNDS: dict[str, tuple[int, int, int]] = {
    "vla_chunk_actions": (100, 10, 100),
    "max_escalations": (1, 1, 3),
    "max_stall_recoveries": (4, 1, 8),
}


@dataclass(frozen=True, slots=True)
class WorkflowControlConfig:
    """Validated opt-in configuration for deterministic workflow control (hints / closed loop)."""

    empty_carry_guard: bool = True
    motion_fault_guard: bool = True
    defer_guard: bool = True
    empty_transit_guard: bool = True
    vla_escalation: bool = False
    active_stall_recovery: bool = False
    vla_chunk_actions: int = 100
    max_escalations: int = 1
    max_stall_recoveries: int = 4

    @property
    def active_orchestration_enabled(self) -> bool:
        return self.vla_escalation or self.active_stall_recovery

    @property
    def protocol(self) -> str:
        return (
            WORKFLOW_CLOSED_LOOP_PROTOCOL
            if self.active_orchestration_enabled
            else WORKFLOW_HINTS_PROTOCOL
        )

    def identity(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "protocol": self.protocol,
            "implementation_sha256": WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
            "empty_carry_guard": self.empty_carry_guard,
            "motion_fault_guard": self.motion_fault_guard,
            "defer_guard": self.defer_guard,
            "empty_transit_guard": self.empty_transit_guard,
        }
        if self.active_orchestration_enabled:
            base.update(
                vla_escalation=self.vla_escalation,
                active_stall_recovery=self.active_stall_recovery,
                vla_chunk_actions=self.vla_chunk_actions,
                max_escalations=self.max_escalations,
                max_stall_recoveries=self.max_stall_recoveries,
            )
        return base


def parse_workflow_control_config(
    raw: Any, *, where: str = "driver.options.workflow_control"
) -> WorkflowControlConfig | None:
    """Validate ``driver.options.workflow_control``; return ``None`` when disabled."""

    if raw is None or raw is False:
        return None
    if raw is True:
        return WorkflowControlConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a boolean or mapping")
    allowed = {"enabled", *_GUARD_KEYS, *_CLOSED_LOOP_BOOL_KEYS, *_CLOSED_LOOP_INT_BOUNDS}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{where} has unsupported option(s): {', '.join(unknown)}")
    enabled = raw.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError(f"{where}.enabled must be a boolean")
    if not enabled:
        return None
    bool_flags: dict[str, bool] = {}
    for key in _GUARD_KEYS:
        value = raw.get(key, True)
        if type(value) is not bool:
            raise ValueError(f"{where}.{key} must be a boolean")
        bool_flags[key] = value
    for key in _CLOSED_LOOP_BOOL_KEYS:
        value = raw.get(key, False)
        if type(value) is not bool:
            raise ValueError(f"{where}.{key} must be a boolean")
        bool_flags[key] = value
    int_opts: dict[str, int] = {}
    for key, (default, lo, hi) in _CLOSED_LOOP_INT_BOUNDS.items():
        value = raw.get(key, default)
        if type(value) is not int or not (lo <= value <= hi):
            raise ValueError(f"{where}.{key} must be an integer in [{lo}, {hi}]")
        int_opts[key] = value
    if not any(bool_flags.values()):
        return None
    return WorkflowControlConfig(**bool_flags, **int_opts)
