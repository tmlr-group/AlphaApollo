# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Pure geometry helpers, receipt parsing, and per-arm telemetry state."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    EMPTY_GRASP_EXPIRE_ACTIONS,
    EMPTY_GRASP_EXPIRE_STEPS,
    HOME_PROXIMITY_M,
    RELEASED_RECENTLY_EXPIRE_ACTIONS,
    RELEASED_RECENTLY_EXPIRE_STEPS,
)

Pose6 = tuple[float, float, float, float, float, float]
Point3 = tuple[float, float, float]
Point2 = tuple[float, float]


def parse_xyz(pose: Any) -> Point3 | None:
    if not isinstance(pose, (list, tuple)) or len(pose) < 3:
        return None
    coords = pose[:3]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in coords):
        return None
    vals = (float(coords[0]), float(coords[1]), float(coords[2]))
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals


def parse_pose6(pose: Any) -> Pose6 | None:
    if not isinstance(pose, (list, tuple)) or len(pose) != 6:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pose):
        return None
    vals = tuple(float(v) for v in pose)
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals  # type: ignore[return-value]


def dist3(a: Point3, b: Point3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist_xy(a: Point2, b: Point2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_diff(a: float, b: float) -> float:
    diff = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(diff)


def max_rot_diff(a: Pose6, b: Pose6) -> float:
    return max(angle_diff(a[3], b[3]), angle_diff(a[4], b[4]), angle_diff(a[5], b[5]))


def receipt_not_executed(receipt: Mapping[str, Any], *, allow_unreachable: bool = False) -> bool:
    """Return True if a tool receipt indicates a rejected/failed/unexecuted call."""

    if receipt.get("ok") is False:
        return True
    if allow_unreachable and receipt.get("stop_reason") == "unreachable":
        return False
    err = receipt.get("error")
    if err is not None and err != "" and err is not False:
        return True
    return receipt.get("executed") is False


@dataclass
class ArmState:
    """Mutable per-arm telemetry and fault/carry tracking state."""

    pose: Pose6 | None = None
    home_pose: Pose6 | None = None
    home_xyz: Point3 | None = None
    opening_m: float | None = None
    holding: bool = False
    holding_thin: bool = False
    grasp_xyz: Point3 | None = None
    grasp_opening_m: float | None = None
    empty_grasp_pending: bool = False
    empty_grasp_action: int = -999
    empty_grasp_step: int = -999
    consecutive_unreachable: int = 0
    consecutive_stalls: int = 0
    consecutive_severe_stalls: int = 0
    last_severe_stall_step: int = -999
    last_fault_pose: Pose6 | None = None
    last_fault_kind: str | None = None
    last_fault_age: int = 999
    released_recently: bool = False
    release_action: int = -999
    release_step: int = -999
    post_release_empty_moves: int = 0
    last_recovery_step: int = -999
    last_vertical_recovery_step: int = -999

    def clear_last_fault(self) -> None:
        self.last_fault_pose = None
        self.last_fault_kind = None
        self.last_fault_age = 999

    def clear_faults(self) -> None:
        self.consecutive_unreachable = 0
        self.consecutive_stalls = 0
        self.consecutive_severe_stalls = 0
        self.last_severe_stall_step = -999
        self.clear_last_fault()

    def clear_empty_grasp(self) -> None:
        self.empty_grasp_pending = False
        self.empty_grasp_action = -999
        self.empty_grasp_step = -999

    def clear_release_window(self) -> None:
        self.released_recently = False
        self.release_action = -999
        self.release_step = -999
        self.post_release_empty_moves = 0

    def clear_holding(self) -> None:
        self.holding = False
        self.holding_thin = False
        self.grasp_xyz = None
        self.grasp_opening_m = None

    def reset_transient_flags(self) -> None:
        """Clear all rigid-grasp, fault, and post-release flags (e.g. after ``vla_act``)."""

        self.clear_holding()
        self.clear_empty_grasp()
        self.clear_faults()
        self.clear_release_window()


def is_near_home(state: ArmState, target_xyz: Point3) -> bool:
    return state.home_xyz is not None and dist3(state.home_xyz, target_xyz) <= HOME_PROXIMITY_M


def ingest_arms(
    arms_state: Mapping[str, ArmState],
    arms_block: Mapping[str, Any],
    *,
    record_home: bool = False,
) -> None:
    """Update tracked arm pose, home position, and gripper opening from public telemetry."""

    for arm_name, entry in arms_block.items():
        if arm_name not in arms_state or not isinstance(entry, Mapping):
            continue
        state = arms_state[arm_name]
        pose = parse_pose6(entry.get("pose"))
        if pose is not None:
            state.pose = pose
            if record_home and state.home_xyz is None:
                state.home_xyz = pose[:3]
                if state.home_pose is None:
                    state.home_pose = pose
        if record_home:
            home6 = parse_pose6(entry.get("home_pose"))
            if home6 is not None:
                state.home_pose = home6
                state.home_xyz = home6[:3]
            else:
                home = parse_xyz(entry.get("home_pose"))
                if home is not None:
                    state.home_xyz = home
        opening = entry.get("opening_m")
        if isinstance(opening, (int, float)) and not isinstance(opening, bool):
            if math.isfinite(opening):
                state.opening_m = float(opening)


def parse_move_targets(
    arguments: Mapping[str, Any],
    known_arms: Mapping[str, ArmState],
) -> dict[str, Pose6]:
    """Extract validated 6-DOF move targets keyed by arm name."""

    raw = arguments.get("targets")
    if not isinstance(raw, list):
        return {}
    targets: dict[str, Pose6] = {}
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        arm = item.get("arm")
        pose = parse_pose6(item.get("pose"))
        if arm in known_arms and pose is not None:
            targets[arm] = pose
    return targets


def parse_grasp_arms(
    arguments: Mapping[str, Any],
    known_arms: Mapping[str, ArmState],
) -> list[str]:
    """Extract arm names targeted by a ``grasp`` or ``release`` tool call."""

    arms = arguments.get("arms")
    if isinstance(arms, list):
        return [a for a in arms if a in known_arms]
    arm = arguments.get("arm")
    if arm in known_arms:
        return [arm]
    return []


def expire_arm_windows(
    arms_state: Mapping[str, ArmState],
    *,
    robot_actions: int,
    steps_used: int,
) -> None:
    """Expire stale ``empty_grasp_pending`` and ``released_recently`` flags before move rules."""

    for state in arms_state.values():
        if state.empty_grasp_pending and (
            (robot_actions - state.empty_grasp_action) > EMPTY_GRASP_EXPIRE_ACTIONS
            or (steps_used - state.empty_grasp_step) > EMPTY_GRASP_EXPIRE_STEPS
        ):
            state.empty_grasp_pending = False
        if state.released_recently and (
            (robot_actions - state.release_action) > RELEASED_RECENTLY_EXPIRE_ACTIONS
            or (steps_used - state.release_step) > RELEASED_RECENTLY_EXPIRE_STEPS
        ):
            state.released_recently = False
            state.post_release_empty_moves = 0
