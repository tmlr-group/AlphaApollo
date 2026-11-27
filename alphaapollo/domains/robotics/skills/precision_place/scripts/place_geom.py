"""Pure geometry helpers for accurate surface/stack placement and vertical depart.

Standard-library only; no robot calls. Mounted read-only at
``/workspace/skills/precision_place/scripts/place_geom.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

DEFAULT_CLEARANCE_M = 0.08
SET_MARGIN_M = 0.004
DOWN_PITCH = math.pi / 2
DONE = ("completed", "settled")


def _centroid(points: Sequence[object]) -> tuple[float, float, float]:
    """Compute centroid of a single ``[x, y, z]`` point or a list of ``[x, y, z]`` points."""

    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)) or not points:
        raise ValueError("support_pts must be [x, y, z] or a non-empty list of [x, y, z] points")
    first = points[0]
    is_scalar = isinstance(first, (int, float)) and not isinstance(first, bool)
    raw = [points] if is_scalar else list(points)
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
            raise ValueError("each support point must contain three finite numbers [x, y, z]")
        parsed.append((float(pt[0]), float(pt[1]), float(pt[2])))
    n = len(parsed)
    return (
        sum(p[0] for p in parsed) / n,
        sum(p[1] for p in parsed) / n,
        sum(p[2] for p in parsed) / n,
    )


def place_poses(
    support_pts: Sequence[object],
    obj_h: float,
    depth: float = 0.02,
    yaw: float = 0.0,
    xy_offset: Sequence[float] | None = (0.0, 0.0),
    cur_pose: Sequence[float] | None = None,
    park: Sequence[float] | None = None,
    *,
    clearance: float = DEFAULT_CLEARANCE_M,
    set_margin: float = SET_MARGIN_M,
    cur: Sequence[float] | None = None,
    xy_off: Sequence[float] | None = None,
) -> dict[str, list[float]]:
    """Compute carry, centered set, vertical depart, and optional park poses.

    Args:
        support_pts: Single ``[x, y, z]`` or 2..N located points on the target support surface.
        obj_h: Held object height in metres (from ``grasp_frame``).
        depth: Grasp depth below object top in metres (from ``grasp_frame``).
        yaw: Target placement yaw in radians.
        xy_offset: ``(dx, dy)`` offset of held object center relative to grasp site, subtracted
            from target XY so the object center lands on the support centroid.
        cur_pose: Optional current arm 3D point or 6D pose; when given, emits ``carry_up``.
        park: Optional 3D point or 6D pose to move to immediately after vertical ``depart``.
        clearance: Vertical clearance above support height in metres (default 0.08).
        set_margin: Gentle release margin above exact contact height in metres (default 0.004).
        cur: Optional keyword alias for ``cur_pose``.
        xy_off: Optional keyword alias for ``xy_offset``.

    Returns:
        Dict with ``above``, ``set``, ``depart``, plus optional ``carry_up`` and ``park``.
    """

    sx, sy, sz = _centroid(support_pts)
    if cur_pose is None and cur is not None:
        cur_pose = cur
    if xy_off is not None and (xy_offset is None or tuple(xy_offset) == (0.0, 0.0)):
        xy_offset = xy_off
    if xy_offset is None:
        xy_offset = (0.0, 0.0)
    if (
        not isinstance(xy_offset, Sequence)
        or isinstance(xy_offset, (str, bytes))
        or len(xy_offset) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in xy_offset
        )
    ):
        raise ValueError("xy_offset must be two finite numbers (dx, dy)")
    for name, val in (
        ("obj_h", obj_h),
        ("depth", depth),
        ("yaw", yaw),
        ("clearance", clearance),
        ("set_margin", set_margin),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if (
        float(obj_h) <= 0.0
        or float(depth) < 0.0
        or float(clearance) < 0.02
        or float(set_margin) < 0.0
    ):
        raise ValueError("obj_h must be > 0, depth >= 0, clearance >= 0.02, set_margin >= 0")

    tx = sx - float(xy_offset[0])
    ty = sy - float(xy_offset[1])
    # Never target below the support surface even for thin objects (obj_h < depth).
    set_z = sz + max(0.0, float(obj_h) - float(depth)) + float(set_margin)
    poses: dict[str, list[float]] = {}

    def _to_pose6(vec: Sequence[float], default_yaw: float) -> list[float]:
        if (
            not isinstance(vec, Sequence)
            or isinstance(vec, (str, bytes))
            or len(vec) not in (3, 6)
            and len(vec) < 6
        ):
            raise ValueError("pose must have 3 or 6 finite numbers")
        vals = list(vec[:6]) if len(vec) >= 6 else list(vec)
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in vals
        ):
            raise ValueError("pose must have 3 or 6 finite numbers")
        if len(vals) == 3:
            return [float(vals[0]), float(vals[1]), float(vals[2]), 0.0, DOWN_PITCH, default_yaw]
        return [float(v) for v in vals]

    if cur_pose is not None:
        cur6 = _to_pose6(cur_pose, float(yaw))
        # Guarantee full clearance above support without overshooting IK ceiling when already high.
        carry_z = max(set_z + float(clearance), cur6[2] + 0.03)
        poses["carry_up"] = [
            round(cur6[0], 4),
            round(cur6[1], 4),
            round(carry_z, 4),
            round(cur6[3], 4),
            round(cur6[4], 4),
            round(cur6[5], 4),
        ]
    else:
        carry_z = set_z + float(clearance)

    def _pose(z: float) -> list[float]:
        return [
            round(tx, 4),
            round(ty, 4),
            round(z, 4),
            0.0,
            round(DOWN_PITCH, 4),
            round(float(yaw), 4),
        ]

    poses["above"] = _pose(carry_z)
    poses["set"] = _pose(set_z)
    poses["depart"] = _pose(set_z + float(clearance))
    if park is not None:
        pk = _to_pose6(park, float(yaw))
        poses["park"] = [round(v, 4) for v in pk]
    return poses


def mv(arm: str, pose: Sequence[float]) -> list[dict[str, object]]:
    """Build a single-arm ``move(targets=...)`` payload."""

    return [{"arm": arm, "pose": [float(v) for v in pose]}]


def ok(result: dict, allow_stall: bool = False) -> bool:
    """Return True when a move reached its target (or stalled on final set)."""

    reason = result.get("stop_reason")
    return reason == "reached" or (allow_stall and reason == "stalled")


def is_held(result: dict, arm: str, min_opening: float = 0.004) -> bool:
    """Return True when the measured gripper opening proves an object is still held."""

    opening = result.get("arms", {}).get(arm, {}).get("opening_m")
    return opening is not None and float(opening) > float(min_opening)
