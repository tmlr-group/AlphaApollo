"""Pose geometry: vectors, xyzw quaternions, rotation errors and frame changes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def vector(value: Any, size: int, name: str) -> np.ndarray:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a finite numeric vector of length {size}")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise ValueError(f"{name} must contain numbers, not booleans")
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite numeric vector of length {size}")
    return result


def quaternion(value: Any) -> np.ndarray:
    result = vector(value, 4, "quaternion_xyzw")
    norm = float(np.linalg.norm(result))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("quaternion_xyzw must be a unit quaternion")
    return result / norm


def rotation_error(target: Any, current: Any) -> np.ndarray:
    """Shortest world-frame axis-angle of target * inverse(current), xyzw."""
    a, b = quaternion(target), quaternion(current)
    xyz = -a[3] * b[:3] + b[3] * a[:3] - np.cross(a[:3], b[:3])
    w = a[3] * b[3] + np.dot(a[:3], b[:3])
    if w < 0:
        xyz, w = -xyz, -w
    length = float(np.linalg.norm(xyz))
    return np.zeros(3) if length < 1e-12 else xyz / length * (2 * math.atan2(length, w))


def x5_orientation(approach, jaw):
    """Build the X5 link6 orientation from its +X approach and +Y jaw axes."""
    from scipy.spatial.transform import Rotation

    x = np.asarray(approach, dtype=float)
    y = np.asarray(jaw, dtype=float)
    if min(np.linalg.norm(x), np.linalg.norm(y)) < 1e-6:
        raise ValueError("approach and jaw directions must be non-zero")
    x = x / np.linalg.norm(x)
    y = y / np.linalg.norm(y)
    if abs(np.dot(x, y)) > 0.05:
        raise ValueError("approach and jaw directions must be perpendicular")
    y = y - x * np.dot(x, y)
    y /= np.linalg.norm(y)
    return Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y)))).as_quat().tolist()


def local_to_world(displacement: Sequence[float], orientation: Sequence[float]) -> np.ndarray:
    """Rotate a local displacement into the axes of its measured pose frame."""
    q = quaternion(orientation)
    local = np.asarray(displacement, dtype=float)
    return local + 2 * np.cross(q[:3], np.cross(q[:3], local) + q[3] * local)


def rotate_quaternion(current: Sequence[float], rotation: Sequence[float]) -> list[float]:
    """Apply a world-frame axis-angle increment to an xyzw quaternion."""
    q = quaternion(current)
    angle = float(np.linalg.norm(rotation))
    xyz = np.asarray(rotation) * (math.sin(angle / 2) / angle) if angle else np.zeros(3)
    w = math.cos(angle / 2)
    result = np.concatenate(
        (w * q[:3] + q[3] * xyz + np.cross(xyz, q[:3]), [w * q[3] - np.dot(xyz, q[:3])])
    )
    return (result / np.linalg.norm(result)).tolist()
