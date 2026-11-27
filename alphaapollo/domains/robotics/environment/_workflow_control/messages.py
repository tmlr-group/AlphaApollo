# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Token-bounded Push payload formatters for workflow control anomaly events.

Every formatted payload stays concise JSON (<= 50 tokens / <= 220 chars) and
uses non-blocking, non-imperative wording where appropriate.
"""

from __future__ import annotations

import math
from typing import Any


def format_defer_target_push(x: float, y: float) -> dict[str, Any]:
    return {
        "event": "defer_target",
        "region_xy": [round(x, 3), round(y, 3)],
        "hint": (
            f"Repeated faults near ({x:.2f},{y:.2f}); "
            "adjust approach/arm, or try another target first if one exists."
        ),
    }


def format_empty_grasp_carry_push(arm: str) -> dict[str, Any]:
    return {
        "event": "empty_grasp_carry",
        "arm": arm,
        "hint": (
            f"Note: {arm} grasp had contact=false; visually verify "
            "if holding (ignore for <4mm items or pushing)."
        ),
    }


def format_grip_slip_push(arm: str) -> dict[str, Any]:
    return {
        "event": "grip_slip",
        "arm": arm,
        "hint": (
            f"Object slipped from {arm} during motion (jaw closed); "
            "inspect scene and re-grasp before next target."
        ),
    }


def format_repeat_unreachable_push(arm: str) -> dict[str, Any]:
    return {
        "event": "repeat_unreachable",
        "arm": arm,
        "hint": (
            f"Identical 6-DOF target unreachable again on {arm}; "
            "change Z/yaw, switch arm, or adjust plan."
        ),
    }


def format_consecutive_unreachable_push(arm: str) -> dict[str, Any]:
    return {
        "event": "consecutive_unreachable",
        "arm": arm,
        "hint": (f"2+ unreachable moves on {arm}; switch arm, adjust Z/yaw, or change approach."),
    }


def format_repeat_stalled_push(arm: str, err_m: float) -> dict[str, Any]:
    return {
        "event": "repeat_stalled",
        "arm": arm,
        "hint": (
            f"Identical 6-DOF target stalled again on {arm} "
            f"({err_m * 100:.1f}cm short); lift +8cm clear, "
            "change pitch/yaw, or adjust approach."
        ),
    }


def format_consecutive_stall_push(arm: str, err_m: float) -> dict[str, Any]:
    return {
        "event": "consecutive_stall",
        "arm": arm,
        "hint": (
            f"2+ stalls on {arm} ({err_m * 100:.1f}cm short); "
            "lift clear +8cm vertically first, then re-plan pitch/path."
        ),
    }


def format_empty_transit_overhead_push(arm: str, move_steps: Any) -> dict[str, Any]:
    step_note = (
        f" ({int(move_steps)} steps)"
        if not isinstance(move_steps, bool)
        and isinstance(move_steps, (int, float))
        and math.isfinite(move_steps)
        and move_steps > 0
        else ""
    )
    return {
        "event": "empty_transit_overhead",
        "arm": arm,
        "hint": (
            f"2nd-hop empty move after release{step_note}. "
            "Fold retreat into next hover or bimanual move; "
            "skip separate camera-clear park."
        ),
    }
