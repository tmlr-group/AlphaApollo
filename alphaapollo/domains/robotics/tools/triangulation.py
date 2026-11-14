"""Triangulate a visible point from a single calibrated RoboDojo observation."""

import itertools
import math

import numpy as np

from alphaapollo.domains.robotics.tools._shared import ToolArgumentError


def triangulate_pixels(cameras, marks):
    """Least-squares intersection of optical rays, checked in every original view."""
    if len(marks) not in (2, 3) or len({m["camera"] for m in marks}) != len(marks):
        raise ToolArgumentError("mark the same point in two or three distinct cameras")
    rays, origins, projections = [], [], []
    for mark in marks:
        camera = cameras.get(mark["camera"])
        if camera is None:
            raise ToolArgumentError(f"missing current calibration for {mark['camera']}")
        x, y = mark["pixel"]["x"], mark["pixel"]["y"]
        if not (0 <= x < camera["width"] and 0 <= y < camera["height"]):
            raise ToolArgumentError("pixel outside the calibrated image")
        k = np.asarray(camera["intrinsics"], dtype=float)
        pose = np.asarray(camera["extrinsics"], dtype=float)
        rotation, origin = pose[:3, :3], pose[:3, 3]
        ray = rotation @ np.linalg.solve(k, [x, y, 1.0])
        rays.append(ray / np.linalg.norm(ray))
        origins.append(origin)
        projections.append((k, rotation, np.array([x, y])))
    # Near-parallel and anti-parallel rays both give ill-conditioned depth.
    angle = max(
        math.degrees(math.acos(min(1, abs(float(a @ b)))))
        for a, b in itertools.combinations(rays, 2)
    )
    if angle < 1:
        raise ToolArgumentError("insufficient parallax; use views at least one degree apart")
    planes = [np.eye(3) - np.outer(ray, ray) for ray in rays]
    point = np.linalg.solve(sum(planes), sum(p @ o for p, o in zip(planes, origins, strict=True)))
    errors = []
    for origin, (k, rotation, pixel) in zip(origins, projections, strict=True):
        optical = rotation.T @ (point - origin)
        if optical[2] <= 0:
            raise ToolArgumentError("triangulated point is behind a selected camera")
        uvw = k @ optical
        errors.append(float(np.linalg.norm(uvw[:2] / uvw[2] - pixel)))
    if not np.isfinite(point).all() or not all(math.isfinite(e) and e <= 3 for e in errors):
        raise ToolArgumentError("marks disagree by more than three pixels in reprojection")
    return {
        "world_xyz": point.tolist(),
        "frame": "world",
        "max_ray_angle_deg": angle,
        "reprojection_errors_px": errors,
    }
