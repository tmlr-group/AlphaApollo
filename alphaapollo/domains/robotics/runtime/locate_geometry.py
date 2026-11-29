"""Calibrated camera rays and projections for two-view ``locate``.

All pixels are integer pixel centers in the supplied calibration image frame.
Callers must transform planner-visible pixels through the existing orientation
contract first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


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
