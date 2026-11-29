# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Proprioceptive motion telemetry, lift detection, and stall-policy helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.runtime import PublicRobotObservation, RobotEpisode
from alphaapollo.domains.robotics.tools._vla.contracts import _positive_int

# Measured X5 pad gaps: below this the jaws met on nothing, above it they are open.
_HELD_GAP_MIN_M = 0.003
_HELD_GAP_MAX_M = 0.080
_LIFT_RISE_M = 0.04


def _lifted_arm(gaps: Any, observation: Any, closing_z: dict[str, float]) -> str | None:
    """Arm whose jaws hold something that has risen since they closed, if any.

    ``closing_z`` keeps, per arm, the lowest hand height seen while the jaws were
    closed on something; it is reset whenever they open or close on nothing.
    """

    for name, gap in sorted(gaps.items()):
        state = observation.arms.get(name) if hasattr(observation, "arms") else None
        if state is None:
            continue
        z = float(state.end_effector_position_m[2])
        if _HELD_GAP_MIN_M < gap < _HELD_GAP_MAX_M:
            closing_z[name] = min(closing_z.get(name, z), z)
            if z - closing_z[name] >= _LIFT_RISE_M:
                return name
        else:
            closing_z.pop(name, None)
    return None


def _measured_motion(
    start: PublicRobotObservation, end: PublicRobotObservation
) -> list[dict[str, Any]]:
    """Report same-arm, same-frame endpoint differences without observing again."""
    rows = []
    if start.arms or end.arms:
        pairs = [(name, arm, end.arms.get(name)) for name, arm in start.arms.items()]
    else:
        pairs = [(None, start.proprioception, end.proprioception)]
    for name, before, after in pairs:
        if before is None or after is None or before.end_effector_frame != after.end_effector_frame:
            continue
        p0, p1 = before.end_effector_position_m, after.end_effector_position_m
        row = {
            "arm": name,
            "frame": before.end_effector_frame,
            "eef_delta_m": None
            if p0 is None or p1 is None or len(p0) != len(p1)
            else [b - a for a, b in zip(p0, p1, strict=True)],
        }
        if name is None:
            row["gripper_joint_positions_m"] = [
                before.gripper_joint_positions_m,
                after.gripper_joint_positions_m,
            ]
        else:
            row["gripper_opening_normalized"] = [before.gripper_opening, after.gripper_opening]
        rows.append(row)
    return rows


@dataclass(frozen=True, slots=True)
class VLAStallPolicy:
    """Opt-in early stop when public end-effector positions stop moving.

    The check uses only proprioceptive end-effector positions from the
    observations the loop already holds. ``window_replans`` consecutive
    re-predictions in which every arm stays within ``min_ee_motion_m`` of
    its position at the start of the window end the call with
    ``stop_reason="no_motion"``.
    """

    window_replans: int
    min_ee_motion_m: float

    def __post_init__(self) -> None:
        _positive_int(self.window_replans, name="window_replans")
        value = self.min_ee_motion_m
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("min_ee_motion_m must be finite and positive")


def _ee_positions(observation: PublicRobotObservation) -> dict[str | None, Any]:
    """Map each arm (``None`` for single-arm) to ``(frame, position)`` or ``None``."""
    if observation.arms:
        items = observation.arms.items()
    else:
        items = [(None, observation.proprioception)]
    snapshot: dict[str | None, Any] = {}
    for name, arm in items:
        position = None if arm is None else arm.end_effector_position_m
        snapshot[name] = None if position is None else (arm.end_effector_frame, tuple(position))
    return snapshot


def _displacement_m(before: Any, after: Any) -> float | None:
    if before is None or after is None or before[0] != after[0]:
        return None
    return math.dist(before[1], after[1])


def detect_stall(snapshots: list[dict[str | None, Any]], policy: VLAStallPolicy) -> bool:
    """True when every arm stayed within the threshold across the last window.

    ``snapshots`` holds one end-effector snapshot per replan boundary (the
    first observation, then the end of each executed chunk). Unknown
    positions, frame changes or a changed arm set never count as a stall.
    """
    window = policy.window_replans
    if len(snapshots) < window + 1:
        return False
    recent = snapshots[-(window + 1) :]
    anchor = recent[0]
    if not anchor or any(set(s) != set(anchor) for s in recent):
        return False
    for arm, start in anchor.items():
        for snap in recent[1:]:
            moved = _displacement_m(start, snap[arm])
            if moved is None or moved >= policy.min_ee_motion_m:
                return False
    return True


def _gripper_closed(episode: RobotEpisode) -> dict[str | None, bool | None]:
    """Read last public gripper commands; empty when the episode exposes none."""
    try:
        named = getattr(episode, "gripper_commands", None)
        if callable(named):
            commands = named()
            if commands:
                return dict(commands)
        single = getattr(episode, "gripper_command", None)
        if callable(single):
            return {None: single()}
    except Exception:  # noqa: BLE001 - an unreadable command is reported as unknown
        pass
    return {}


# Trailing chunks listed in ``chunk_motion``; the Agent feedback stream is small.
CHUNK_MOTION_REPORTED = 6


def _chunk_motion_summary(
    chunks: list[tuple[int, dict[str | None, float | None], dict[str | None, int]]],
    grip_start: dict[str | None, bool | None],
    grip_end: dict[str | None, bool | None],
) -> dict[str, Any]:
    """Compact public per-chunk facts for the trailing chunks of one call.

    Per arm: net end-effector translation across each chunk (metres, 0.1 mm
    resolution), the commanded gripper state at call start/end and the number
    of command changes inside each chunk.
    """
    recent = chunks[-CHUNK_MOTION_REPORTED:]
    arms = dict.fromkeys(arm for _, moved, _ in recent for arm in moved)
    rows = []
    for arm in arms:
        row: dict[str, Any] = {
            "arm": arm,
            "eef_displacement_m": [
                None if moved.get(arm) is None else round(moved[arm], 4) for _, moved, _ in recent
            ],
        }
        if arm in grip_start or arm in grip_end:
            row["gripper_closed"] = [grip_start.get(arm), grip_end.get(arm)]
            row["gripper_changes"] = [changes.get(arm, 0) for _, _, changes in recent]
        rows.append(row)
    return {
        "chunks": len(chunks),
        "chunk_actions": [actions for actions, _, _ in recent],
        "arms": rows,
    }
