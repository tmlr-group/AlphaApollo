"""Pure geometry helpers for centered, narrow-side top-down rigid grasps.

Standard-library only; no robot calls. Mounted read-only at
``/workspace/skills/centered_grasp/scripts/grasp_geom.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

TABLE_Z_M = 0.765
MIN_OBJ_HEIGHT_M = 0.01
MIN_GRASP_DEPTH_M = 0.008
MAX_GRASP_DEPTH_M = 0.025
TABLE_FLOOR_MARGIN_M = 0.004
DEFAULT_CLEARANCE_M = 0.08
DEFAULT_LIFT_M = 0.05
MIN_HELD_OPENING_M = 0.004
DOWN_PITCH = math.pi / 2
DONE = ("completed", "settled")


def _normalize_points(points: Sequence[object]) -> list[tuple[float, float, float]]:
    """Accept either a single ``[x, y, z]`` point or a sequence of ``[x, y, z]`` points."""

    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)) or not points:
        raise ValueError("points must be [x, y, z] or a non-empty list of [x, y, z] points")
    first = points[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        raw = [points]
    else:
        raw = list(points)
    parsed: list[tuple[float, float, float]] = []
    for pt in raw:
        if (
            not isinstance(pt, Sequence)
            or isinstance(pt, (str, bytes))
            or len(pt) < 3
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in pt[:3]
            )
        ):
            raise ValueError("each point must contain three finite numbers [x, y, z]")
        parsed.append((float(pt[0]), float(pt[1]), float(pt[2])))
    return parsed


def _narrow_side_yaw(pts: list[tuple[float, float, float]]) -> float:
    """Gripper yaw whose finger-closing axis (local +y) spans the object's narrow side.

    The gripper's local +y points along ``(-sin(yaw), cos(yaw))`` in world XY when
    ``roll=0, pitch=pi/2`` (with local +z along ``(cos(yaw), sin(yaw))`` and local +x
    straight down). Setting ``yaw = atan2(dy, dx)`` aligns local +z with the principal
    long axis ``(dx, dy)``, so the fingers close perpendicular to it (across the narrow side).
    """

    if len(pts) < 2:
        return 0.0
    if len(pts) == 2:
        dx = pts[1][0] - pts[0][0]
        dy = pts[1][1] - pts[0][1]
        if math.hypot(dx, dy) < 1e-6:
            return 0.0
        yaw = math.atan2(dy, dx)
    else:
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        sxx = sum((p[0] - cx) ** 2 for p in pts)
        syy = sum((p[1] - cy) ** 2 for p in pts)
        sxy = sum((p[0] - cx) * (p[1] - cy) for p in pts)
        if math.hypot(sxx - syy, 2.0 * sxy) < 1e-10:
            return 0.0
        # Principal major axis angle in (-pi/2, pi/2].
        yaw = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    # Canonicalize to (-pi/4, 3*pi/4] (parallel-jaw gripper is 180-deg symmetric;
    # centering around +pi/4 avoids wrist joint limits at large negative or >135-deg yaws).
    yaw = math.remainder(yaw - math.pi / 4, math.pi) + math.pi / 4
    if yaw <= -math.pi / 4:
        yaw += math.pi
    return yaw


def grasp_frame(
    points: Sequence[object],
    yaw: float | None = None,
    *,
    table_z: float = TABLE_Z_M,
    clearance: float = DEFAULT_CLEARANCE_M,
    lift: float = DEFAULT_LIFT_M,
    z_margin: float = 0.0,
) -> dict[str, object]:
    """Compute centered, narrow-side top-down grasp poses and object geometry.

    Args:
        points: Single ``[x, y, z]`` point or 2..N located points on the object's top face.
        yaw: Optional explicit gripper yaw in radians; inferred from ``points`` when omitted.
        table_z: Table surface z in metres (default 0.765).
        clearance: Approach height above the top surface in metres (default 0.08).
        lift: Verification lift height above the grasp height in metres (default 0.05).
        z_margin: Optional upward z offset in metres (e.g. +0.008 after a downward stall).

    Returns:
        Dict with ``center``, ``yaw``, ``obj_h``, ``depth``, ``approach``, ``grasp``, ``lift``.
    """

    pts = _normalize_points(points)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    top_z = sum(p[2] for p in pts) / len(pts)

    for name, val in (
        ("table_z", table_z),
        ("clearance", clearance),
        ("lift", lift),
        ("z_margin", z_margin),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if float(clearance) < 0.02 or float(lift) <= 0.0:
        raise ValueError("clearance must be >= 0.02 and lift must be > 0")
    if yaw is None:
        heading = _narrow_side_yaw(pts)
    else:
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
            raise ValueError("yaw must be finite")
        heading = float(yaw)

    obj_h = max(MIN_OBJ_HEIGHT_M, top_z - float(table_z))
    raw_depth = min(MAX_GRASP_DEPTH_M, max(MIN_GRASP_DEPTH_M, 0.45 * obj_h))
    floor_z = float(table_z) + TABLE_FLOOR_MARGIN_M
    grasp_z = max(floor_z, top_z - raw_depth + float(z_margin))
    effective_depth = max(0.0, top_z - grasp_z)

    def _pose(z: float) -> list[float]:
        return [
            round(cx, 4),
            round(cy, 4),
            round(z, 4),
            0.0,
            round(DOWN_PITCH, 4),
            round(heading, 4),
        ]

    return {
        "center": [round(cx, 4), round(cy, 4), round(top_z, 4)],
        "yaw": round(heading, 4),
        "obj_h": round(obj_h, 4),
        "depth": round(effective_depth, 4),
        "approach": _pose(top_z + float(clearance)),
        "grasp": _pose(grasp_z),
        "lift": _pose(grasp_z + float(lift)),
    }


def mv(arm: str, pose: Sequence[float]) -> list[dict[str, object]]:
    """Build a single-arm ``move(targets=...)`` payload."""

    return [{"arm": arm, "pose": [float(v) for v in pose]}]


def ok(result: dict, arm: str, stall_m: float = 0.0) -> bool:
    """Return True when a move reached its target or stalled within ``stall_m``."""

    reason = result.get("stop_reason")
    if reason == "reached":
        return True
    if stall_m > 0.0 and reason == "stalled":
        err = result.get("arms", {}).get(arm, {}).get("position_error_m")
        return err is not None and float(err) <= float(stall_m)
    return False


def is_held(result: dict, arm: str, min_opening: float = MIN_HELD_OPENING_M) -> bool:
    """Return True when the measured gripper opening proves an object is still held."""

    opening = result.get("arms", {}).get(arm, {}).get("opening_m")
    return opening is not None and float(opening) > float(min_opening)
