"""Stateless pose math, motion budgeting, triangulation/outline geometry, and image encoding."""

from __future__ import annotations

import base64
import io
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    GRASP_SITE_LOCAL_M,
    LOCATE_AUTO_CORRECT_M,
    LOCATE_MAX_REPROJECTION_PX,
    LOCATE_MIN_RAY_ANGLE_DEG,
    MODEL_JPEG_QUALITY,
    MOVE_BUDGET_FACTOR,
    MOVE_DISTANCE_MAX_STEPS,
    MOVE_SLOW_ZONE_STEPS,
    PROFILES,
    STALL_WINDOW,
    VERTICAL_SNAP_RAD,
)

if TYPE_CHECKING:
    # scipy is not a base dependency: the functions that rotate import it when called,
    # so tool ids, specs and response types stay importable without it.
    from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Pose conventions
# ---------------------------------------------------------------------------


def _euler(rotation: Rotation) -> list[float]:
    """[roll, pitch, yaw] with R = Rz(yaw) Ry(pitch) Rx(roll).

    Near pitch = +-90 degrees the three angles are ill-conditioned: a tilt of a
    fraction of a degree swings roll and yaw together by large amounts, which
    reads as a large turn. When the fingers point within VERTICAL_SNAP_RAD of
    straight down or up (inside move's orientation tolerance), report the
    vertical pose exactly: roll = 0, pitch = +-90 degrees, and yaw = the heading
    of the closing direction, so yaw alone carries the turn about the vertical.
    """

    matrix = rotation.as_matrix()
    if abs(matrix[2, 0]) >= math.cos(VERTICAL_SNAP_RAD):
        pitch = math.copysign(math.pi / 2, -matrix[2, 0])
        return [0.0, pitch, math.atan2(-matrix[0, 1], matrix[1, 1])]
    pitch = math.asin(max(-1.0, min(1.0, -matrix[2, 0])))
    roll = math.atan2(matrix[2, 1], matrix[2, 2])
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return [roll, pitch, yaw]


def site_pose(position: Sequence[float], quaternion_xyzw: Sequence[float]) -> list[float]:
    """Grasp-site pose [x, y, z, roll, pitch, yaw] from the measured link6 pose."""

    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=float))
    site = np.asarray(position, dtype=float) + rotation.apply(GRASP_SITE_LOCAL_M)
    return [*map(float, site), *_euler(rotation)]


def site_rotation(pose: Sequence[float]) -> Rotation:
    from scipy.spatial.transform import Rotation

    roll, pitch, yaw = (float(v) for v in pose[3:6])
    return Rotation.from_euler("xyz", [roll, pitch, yaw])


def link_target(site_position: Sequence[float], rotation: Rotation) -> tuple[list, list]:
    """Link6 position and xyzw quaternion that put the grasp site at a pose."""

    position = np.asarray(site_position, dtype=float) - rotation.apply(GRASP_SITE_LOCAL_M)
    return position.tolist(), rotation.as_quat().tolist()


def _rounded(values: Sequence[float], digits: int = 3) -> list[float]:
    return [round(float(v), digits) + 0.0 for v in values]


# ---------------------------------------------------------------------------
# Motion step budgeting & slowdown
# ---------------------------------------------------------------------------


def _profile_steps(distance: float, step: float, near_step: float | None) -> int:
    """Steps to cover ``distance``; with ``near_step`` the last zone uses that step (M2)."""

    def count(length: float, size: float) -> int:
        return math.ceil(length / size - 1e-9)  # 0.15 / 0.05 is three steps, not four

    if near_step is None:
        return count(max(0.0, distance), step)
    zone = MOVE_SLOW_ZONE_STEPS * near_step
    far = max(0.0, distance - zone)
    return count(far, step) + count(min(max(0.0, distance), zone), near_step)


def _slowdown_step(remaining: float, step: float, near_step: float) -> float:
    """M2: the step for ``remaining`` (a distance or an angle) with the slow zone."""

    outside = remaining - MOVE_SLOW_ZONE_STEPS * near_step
    if outside <= 1e-9:
        return near_step
    return max(near_step, min(step, outside))


def move_budget(
    errors: Iterable[tuple[float, float]], profile: Mapping[str, float], *, slowdown: bool
) -> int:
    """M1: control steps for a move whose arms start (position, angle) errors away.

    MOVE_BUDGET_FACTOR times the steps the profile needs for the larger of the distance
    and the turn of any arm, plus STALL_WINDOW, at most MOVE_DISTANCE_MAX_STEPS.
    """

    near = PROFILES["precision"] if slowdown else None
    needed = 0
    for position_error, angle_error in errors:
        needed = max(
            needed,
            _profile_steps(position_error, profile["step_m"], near and near["step_m"]),
            _profile_steps(angle_error, profile["step_rad"], near and near["step_rad"]),
        )
    return min(MOVE_DISTANCE_MAX_STEPS, MOVE_BUDGET_FACTOR * needed + STALL_WINDOW)


# ---------------------------------------------------------------------------
# Image encoding & mark rendering
# ---------------------------------------------------------------------------


def _blocks(label: str, png: bytes, image_format: str = "png") -> tuple[Mapping[str, Any], ...]:
    if image_format == "jpeg" and png[:8] == b"\x89PNG\r\n\x1a\n":
        png = _jpeg(png)
    encoded = base64.b64encode(png).decode("ascii")
    media = "image/png" if png[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    return (
        {"type": "text", "text": label},
        {"type": "image_url", "image_url": {"url": f"data:{media};base64,{encoded}"}},
    )


def _jpeg(png: bytes) -> bytes:
    """The same image as a JPEG at MODEL_JPEG_QUALITY (alpha dropped)."""

    from PIL import Image

    out = io.BytesIO()
    with Image.open(io.BytesIO(png)) as image:
        image.convert("RGB").save(out, format="JPEG", quality=MODEL_JPEG_QUALITY)
    return out.getvalue()


def _visible_pixel(
    stored: Sequence[float], meta: Mapping[str, Any], orientation: Any
) -> tuple[int, int]:
    """Inverse of transform_stored_visible_pixel for the supported orientations."""

    from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

    x = int(round(min(max(stored[0], 0), meta["width"] - 1)))
    y = int(round(min(max(stored[1], 0), meta["height"] - 1)))
    # The orientation maps are involutions (identity, flips, 180 degree turn),
    # so applying the visible->stored map to a stored pixel inverts it.
    vx, vy = transform_stored_visible_pixel(
        pixel_x=x,
        pixel_y=y,
        image_width=meta["width"],
        image_height=meta["height"],
        orientation=orientation,
    )
    return int(vx), int(vy)


def _mark_image(png: bytes, pixel: tuple[int, int], suggestion: tuple[int, int] | None) -> bytes:
    """Draw the model's mark (red cross in a circle) and a suggestion (green ring)."""

    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(png)).convert("RGB")
    draw = ImageDraw.Draw(image)
    x, y = pixel
    draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(255, 0, 0), width=2)
    draw.line((x - 14, y, x - 4, y), fill=(255, 0, 0), width=2)
    draw.line((x + 4, y, x + 14, y), fill=(255, 0, 0), width=2)
    draw.line((x, y - 14, x, y - 4), fill=(255, 0, 0), width=2)
    draw.line((x, y + 4, x, y + 14), fill=(255, 0, 0), width=2)
    if suggestion is not None:
        sx, sy = suggestion
        draw.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), outline=(0, 255, 0), width=2)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _mark_image_many(png: bytes, items: Sequence[Any]) -> bytes:
    """Several numbered marks on one image: (pixel, suggestion or None, label) each."""

    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(_mark_image(png, items[0][0], items[0][1]))).convert("RGB")
    for pixel, suggestion, _ in items[1:]:
        image = Image.open(io.BytesIO(_mark_image(_png_bytes(image), pixel, suggestion)))
    draw = ImageDraw.Draw(image)
    for (x, y), _, label in items:
        draw.text((x + 11, y - 22), label, fill=(255, 0, 0))
    return _png_bytes(image)


def _png_bytes(image: Any) -> bytes:
    out = io.BytesIO()
    image.convert("RGB").save(out, format="PNG")
    return out.getvalue()


# ---------------------------------------------------------------------------
# Triangulation & top-face outline geometry
# ---------------------------------------------------------------------------


def triangulate_marks(calibrations: Any, pixels: Any, ray: Any, project: Any) -> dict[str, Any]:
    """Two-view midpoint triangulation with a per-camera reprojection check.

    On failure, ``suggestion`` is the point of the first mark's epipolar line in
    the second camera that is closest to the second mark (stored pixels).
    """

    first, second = calibrations
    a, u = ray(first, pixels[0])
    b, v = ray(second, pixels[1])
    sine = float(np.linalg.norm(np.cross(u, v)))
    result: dict[str, Any] = {"valid": False, "reprojection_error_px": [math.inf, math.inf]}
    if sine < math.sin(math.radians(LOCATE_MIN_RAY_ANGLE_DEG)):
        result["reason"] = "the two camera rays are almost parallel"
        return result
    distances = np.linalg.lstsq(np.column_stack((u, -v)), b - a, rcond=None)[0]
    point = None
    if min(distances) > 0:
        point = (a + distances[0] * u + b + distances[1] * v) / 2
        errors = []
        for calibration, pixel in ((first, pixels[0]), (second, pixels[1])):
            try:
                projected = project(calibration, point)
                errors.append(float(np.hypot(projected[0] - pixel[0], projected[1] - pixel[1])))
            except ValueError:
                errors.append(math.inf)
        result["reprojection_error_px"] = errors
        if max(errors) <= LOCATE_MAX_REPROJECTION_PX:
            result.update(valid=True, point=point.tolist())
            return result
        result["reason"] = "the two marks are not on the same physical point"
    else:
        result["reason"] = "the two rays meet behind a camera"
    result["suggestion"] = _epipolar_suggestion(first, a, u, second, pixels[1], project)
    return result


def auto_correct_marks(calibrations: Any, pixels: Any, suggestion: Any) -> dict[str, Any] | None:
    """L1: the triangulation with the second mark moved to its epipolar suggestion.

    Returns the valid result with ``mark`` (the stored second pixel used) and
    ``correction_m`` (how far the second camera's line of sight moved at the measured
    point), or None when that is more than LOCATE_AUTO_CORRECT_M or still not valid.
    """

    from alphaapollo.domains.robotics.runtime.locate_geometry import _ray, project_point

    second = calibrations[1]
    mark = (
        int(round(min(max(suggestion[0], 0), second.width - 1))),
        int(round(min(max(suggestion[1], 0), second.height - 1))),
    )
    result = triangulate_marks(calibrations, [pixels[0], mark], _ray, project_point)
    if not result["valid"]:
        return None
    origin, direction = _ray(second, pixels[1])
    offset = np.asarray(result["point"]) - origin
    correction = float(np.linalg.norm(offset - (offset @ direction) * direction))
    if correction > LOCATE_AUTO_CORRECT_M:
        return None
    return {**result, "mark": mark, "correction_m": correction}


def _epipolar_suggestion(
    first: Any, origin: Any, direction: Any, second: Any, pixel: Any, project: Any
) -> tuple[float, float] | None:
    """Closest pixel to ``pixel`` on the image of the first ray in the second camera."""

    samples = []
    for depth in np.geomspace(0.05, 5.0, 400):
        try:
            x, y = project(second, origin + depth * direction)
        except ValueError:
            continue
        if 0 <= x < second.width and 0 <= y < second.height:
            samples.append((x, y))
    if not samples:
        return None
    points = np.asarray(samples)
    # Refine on the segment between the two nearest samples (the line is straight).
    distances = np.hypot(points[:, 0] - pixel[0], points[:, 1] - pixel[1])
    best = int(np.argmin(distances))
    candidates = [points[best]]
    for neighbour in (best - 1, best + 1):
        if 0 <= neighbour < len(points):
            p, q = points[best], points[neighbour]
            segment = q - p
            length = float(segment @ segment)
            if length > 0:
                t = float(np.clip((np.asarray(pixel) - p) @ segment / length, 0, 1))
                candidates.append(p + t * segment)
    chosen = min(candidates, key=lambda c: math.hypot(c[0] - pixel[0], c[1] - pixel[1]))
    return float(chosen[0]), float(chosen[1])


def outline_from_points(points: Sequence[Sequence[float]]) -> dict[str, Any]:
    """v1.2.4: the outline of one top face from two to four measured points.

    Two points are the ends of a long object: center between them, long axis along them.
    Three points are corners: the fourth corner completes the parallelogram at the
    corner whose angle is closest to a right angle. Four corners give the smallest
    rectangle around them (its sides follow one of the corner-to-corner directions).
    z is the points' mean height (the top face). long_axis_yaw is in (-pi/2, pi/2].
    """

    pts = np.asarray(points, dtype=float)
    z = float(pts[:, 2].mean())
    xy = pts[:, :2]
    if len(xy) == 2:
        delta = xy[1] - xy[0]
        center, length, width = xy.mean(axis=0), float(np.linalg.norm(delta)), None
        yaw = math.atan2(delta[1], delta[0])
    else:
        if len(xy) == 3:
            e1, e2 = xy[1] - xy[0], xy[2] - xy[0]
            if abs(float(e1[0] * e2[1] - e1[1] * e2[0])) > 1e-9:

                def _cos(i: int) -> float:
                    a, b = xy[(i + 1) % 3] - xy[i], xy[(i + 2) % 3] - xy[i]
                    return abs(float(a @ b)) / max(
                        float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9
                    )

                corner = min(range(3), key=_cos)
                xy = np.vstack([xy, xy[(corner + 1) % 3] + xy[(corner + 2) % 3] - xy[corner]])
        best = None
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                d = xy[j] - xy[i]
                if np.linalg.norm(d) < 1e-9:
                    continue
                u = d / np.linalg.norm(d)
                v = np.asarray([-u[1], u[0]])
                a, b = xy @ u, xy @ v
                area = (a.max() - a.min()) * (b.max() - b.min())
                if best is None or area < best[0] - 1e-12:
                    best = (area, u, v, a, b)
        if best is None:
            center, length, width, yaw = xy.mean(axis=0), 0.0, 0.0, 0.0
        else:
            _, u, v, a, b = best
            extent_u, extent_v = float(a.max() - a.min()), float(b.max() - b.min())
            mid_u, mid_v = (a.max() + a.min()) / 2, (b.max() + b.min()) / 2
            center = mid_u * u + mid_v * v
            axis = u if extent_u >= extent_v else v
            length, width = max(extent_u, extent_v), min(extent_u, extent_v)
            yaw = math.atan2(axis[1], axis[0])
    if yaw <= -math.pi / 2:
        yaw += math.pi
    elif yaw > math.pi / 2:
        yaw -= math.pi
    outline: dict[str, Any] = {
        "center": _rounded([float(center[0]), float(center[1]), z], 4),
        "long_axis_yaw": round(yaw, 3),
        "length_m": round(length, 4),
    }
    if width is not None:
        outline["width_m"] = round(width, 4)
    return outline
