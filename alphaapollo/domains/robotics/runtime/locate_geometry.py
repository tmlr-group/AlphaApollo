"""Task-independent visible-surface depth grounding and two-view geometry.

All pixels are integer pixel centers in the supplied calibration image frame.
Callers must transform planner-visible pixels through the existing orientation
contract before using raw stored depth. Depth is optical z in metres, not range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from alphacore.environments.robotics.geometry import ground_metric_depth


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    camera: str
    width: int
    height: int
    intrinsics: Any
    camera_to_world: Any
    frame: str
    depth_unit: str = "m"
    depth_noise_m: float = 0.002
    pixel_noise_px: float = 0.5
    max_depth_m: float = 20.0

    def __post_init__(self) -> None:
        if any(not isinstance(v, str) or not v.strip() for v in (self.camera, self.frame)):
            raise ValueError("camera and output frame must be explicit")
        if (
            type(self.width) is not int
            or type(self.height) is not int
            or min(self.width, self.height) < 1
        ):
            raise ValueError("camera dimensions must be positive integers")
        if self.depth_unit != "m":
            raise ValueError("depth_unit must be m; convert other units explicitly at acquisition")
        for name in ("depth_noise_m", "pixel_noise_px", "max_depth_m"):
            v = getattr(self, name)
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.max_depth_m <= 0:
            raise ValueError("max_depth_m must be positive")
        k = np.asarray(self.intrinsics, dtype=float)
        t = np.asarray(self.camera_to_world, dtype=float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError("intrinsics must be a finite pinhole 3x3 matrix")
        if min(k[0, 0], k[1, 1]) <= 0 or abs(np.linalg.det(k)) < 1e-12:
            raise ValueError("intrinsics must be nonsingular with positive focal lengths")
        if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]):
            raise ValueError("camera_to_world must be finite homogeneous 4x4")
        r = t[:3, :3]
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or not np.isclose(
            np.linalg.det(r), 1, atol=1e-6
        ):
            raise ValueError("camera_to_world must be rigid, without scale or reflection")
        object.__setattr__(self, "intrinsics", tuple(tuple(float(v) for v in row) for row in k))
        object.__setattr__(
            self, "camera_to_world", tuple(tuple(float(v) for v in row) for row in t)
        )

    def pixel(self, pixel: tuple[int, int]) -> tuple[int, int]:
        if len(pixel) != 2 or any(type(v) is not int for v in pixel):
            raise ValueError("pixel must contain integer x/y centers")
        x, y = pixel
        if not 0 <= x < self.width or not 0 <= y < self.height:
            raise ValueError("pixel outside calibrated image")
        return x, y


@dataclass(frozen=True, slots=True)
class SurfaceEstimate:
    point_m: tuple[float, float, float]
    uncertainty_m: float
    frame: str
    method: str
    sample_count: int
    valid_count: int
    invalid_count: int
    ray_gap_m: float | None = None
    reprojection_error_px: float | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def _pixel_ray_allowance(calibration: CameraCalibration) -> float:
    """Bound both pixel axes, including skew; noise_px is a per-axis allowance."""
    inverse = np.linalg.inv(np.asarray(calibration.intrinsics))
    s = calibration.pixel_noise_px
    return max(float(np.linalg.norm(inverse @ [x, y, 0.0])) for x in (-s, s) for y in (-s, s))


def depth_point(
    calibration: CameraCalibration, depth_m: Any, pixel: tuple[int, int]
) -> SurfaceEstimate:
    """Back-project an actual depth sample through Core's canonical primitive."""
    x, y = calibration.pixel(pixel)
    if isinstance(depth_m, bool) or not isinstance(depth_m, (int, float, np.floating)):
        raise ValueError("depth must be numeric optical z in metres")
    z = float(depth_m)
    if not math.isfinite(z) or not 0 < z <= calibration.max_depth_m:
        raise ValueError("invalid or out-of-range metric depth")
    p = ground_metric_depth(
        camera=calibration.camera,
        pixel_x=x,
        pixel_y=y,
        image_width=calibration.width,
        image_height=calibration.height,
        depth_m=z,
        intrinsics=calibration.intrinsics,
        camera_to_world=calibration.camera_to_world,
        steps_used=0,
        observation_timestamp="component-geometry",
    )
    ray = np.linalg.solve(np.asarray(calibration.intrinsics), [x, y, 1.0])
    # A disclosed sensitivity allowance, not a calibrated confidence interval.
    uncertainty = float(
        np.linalg.norm(ray) * calibration.depth_noise_m + z * _pixel_ray_allowance(calibration)
    )
    return SurfaceEstimate(
        tuple(p.world_xyz), uncertainty, calibration.frame, "point_depth", 1, 1, 0
    )


def depth_region(
    calibration: CameraCalibration,
    depth: Any,
    *,
    box: tuple[int, int, int, int] | None = None,
    mask: Any = None,
    max_samples: int = 64,
) -> SurfaceEstimate:
    """Median sampled visible surface. A box is never described as segmentation."""
    d = np.asarray(depth)
    if d.shape != (calibration.height, calibration.width):
        raise ValueError("depth shape disagrees with calibrated image")
    if (box is None) == (mask is None):
        raise ValueError("provide exactly one of box or a provider-produced boolean mask")
    if type(max_samples) is not int or not 3 <= max_samples <= 64:
        raise ValueError("max_samples must be between 3 and 64")
    if mask is not None:
        selected = np.asarray(mask)
        if selected.dtype != np.bool_ or selected.shape != d.shape:
            raise ValueError("mask must be boolean and match the calibrated depth image")
        method = "mask_surface"
    else:
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("box requires integer x0,y0,x1,y1")
        x0, y0, x1, y1 = box
        calibration.pixel((x0, y0))
        calibration.pixel((x1, y1))
        if x0 >= x1 or y0 >= y1:
            raise ValueError("box must have positive area")
        selected = np.zeros(d.shape, dtype=bool)
        selected[y0 : y1 + 1, x0 : x1 + 1] = True
        method = "box_surface"
    pixels = np.argwhere(selected)
    if not len(pixels):
        raise ValueError("region has no selected pixels")
    pixels = pixels[np.linspace(0, len(pixels) - 1, min(max_samples, len(pixels)), dtype=int)]
    estimates = []
    for y, x in pixels:
        try:
            estimates.append(depth_point(calibration, d[y, x], (int(x), int(y))))
        except ValueError:
            continue
    if len(estimates) < 3:
        raise ValueError(f"insufficient valid region depth: {len(estimates)}/{len(pixels)}")
    points = np.asarray([p.point_m for p in estimates])
    center = np.median(points, axis=0)
    # Surface spread is reported as ambiguity, never hidden by a high sample count.
    spread = float(np.max(np.linalg.norm(points - center, axis=1)))
    return SurfaceEstimate(
        tuple(float(v) for v in center),
        spread + max(p.uncertainty_m for p in estimates),
        calibration.frame,
        method,
        len(pixels),
        len(estimates),
        len(pixels) - len(estimates),
    )


def _ray(calibration: CameraCalibration, pixel: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    x, y = calibration.pixel(pixel)
    t = np.asarray(calibration.camera_to_world)
    direction = t[:3, :3] @ np.linalg.solve(np.asarray(calibration.intrinsics), [x, y, 1.0])
    return t[:3, 3], direction / np.linalg.norm(direction)


def project_point(calibration: CameraCalibration, point_m: Any) -> tuple[float, float]:
    point = np.asarray(point_m, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("point_m must contain three finite coordinates")
    t = np.asarray(calibration.camera_to_world)
    local = t[:3, :3].T @ (point - t[:3, 3])
    if local[2] <= 0:
        raise ValueError("point is behind camera")
    p = np.asarray(calibration.intrinsics) @ local
    return float(p[0] / p[2]), float(p[1] / p[2])


def triangulate(
    first: CameraCalibration,
    first_pixel: tuple[int, int],
    second: CameraCalibration,
    second_pixel: tuple[int, int],
    *,
    min_angle_deg: float = 1.0,
    max_ray_gap_m: float = 0.02,
    max_reprojection_px: float = 2.0,
) -> SurfaceEstimate:
    """Triangulate explicitly corresponding visible points, without inventing a matcher."""
    if first.frame != second.frame or first.camera == second.camera:
        raise ValueError("two distinct calibrated cameras must share an explicit frame")
    for name, value in [
        ("min_angle_deg", min_angle_deg),
        ("max_ray_gap_m", max_ray_gap_m),
        ("max_reprojection_px", max_reprojection_px),
    ]:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    if min_angle_deg >= 90:
        raise ValueError("min_angle_deg must be below 90")
    a, u = _ray(first, first_pixel)
    b, v = _ray(second, second_pixel)
    sine = float(np.linalg.norm(np.cross(u, v)))
    if sine < math.sin(math.radians(min_angle_deg)):
        raise ValueError("uncertain triangulation: baseline or ray angle is too small")
    distances = np.linalg.lstsq(np.column_stack((u, -v)), b - a, rcond=None)[0]
    if min(distances) <= 0:
        raise ValueError("triangulated intersection lies behind a camera")
    left, right = a + distances[0] * u, b + distances[1] * v
    point = (left + right) / 2
    gap = float(np.linalg.norm(left - right))
    error = max(
        float(np.linalg.norm(np.asarray(project_point(c, point)) - p))
        for c, p in [(first, first_pixel), (second, second_pixel)]
    )
    if gap > max_ray_gap_m or error > max_reprojection_px:
        raise ValueError("inconsistent correspondence: ray gap or reprojection error exceeds bound")
    # Each view can vary on both pixel axes; their worst-case ray allowances add.
    pixel_angle = sum(_pixel_ray_allowance(c) for c in [first, second])
    uncertainty = gap / 2 + float(max(distances)) * pixel_angle / sine
    return SurfaceEstimate(
        tuple(float(v) for v in point), uncertainty, first.frame, "two_view", 2, 2, 0, gap, error
    )
