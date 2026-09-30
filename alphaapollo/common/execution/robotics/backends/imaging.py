"""Shared RoboCasa/LIBERO observation encoding and camera/depth helpers.

Scope is strictly robosuite image/depth/camera work. Simulator JSON projection
lives at the robotics record boundary in schemas.py.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

ImageEncoder = Callable[[Any], bytes]
DepthConverter = Callable[[Any, Any], Any]


def encode_png(image: Any, *, source: str = "benchmark") -> bytes:
    """Encode an RGB observation without importing robotics extras at load."""

    try:
        import imageio.v3 as iio
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            f"{source} image encoding requires the optional robotics dependencies"
        ) from exc
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{source} RGB image must have HxWx3 shape, got {array.shape}")
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    return iio.imwrite("<bytes>", array, extension=".png")


def depth_pixel(depth: Any, *, pixel_x: int, pixel_y: int) -> float:
    try:
        value = depth[pixel_y][pixel_x]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("depth buffer does not match the advertised camera size") from exc
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) != 1:
            raise ValueError("depth pixels must be scalar or single-channel")
        value = value[0]
    depth_m = float(value)
    if not math.isfinite(depth_m) or depth_m <= 0:
        raise ValueError(f"invalid metric depth {depth_m!r} at pixel ({pixel_x}, {pixel_y})")
    return depth_m


def metric_depth(environment: Any, depth: Any) -> Any:
    """Convert a robosuite depth buffer using the live simulator's scale."""

    try:
        from robosuite.utils import camera_utils
    except ImportError as exc:
        raise RuntimeError("metric depth conversion requires robosuite") from exc
    sim = getattr(environment, "sim", None)
    if sim is None:
        raise RuntimeError("metric depth conversion requires a simulator")
    return camera_utils.get_real_depth_map(sim, depth)


def camera_metadata(environment: Any, raw: Any) -> dict[str, Any]:
    """Best-effort intrinsics/extrinsics per observed camera for geometric tools.

    Camera names and render sizes derive from the observation's image keys, so
    this tracks whatever camera set the scene exposes. Absent metadata is not
    an error: inspection tools report it as unavailable.
    """

    try:
        from robosuite.utils import camera_utils
    except ImportError:
        return {}
    sim = getattr(environment, "sim", None)
    if sim is None or not isinstance(raw, Mapping):
        return {}
    cameras: dict[str, Any] = {}
    for key, value in raw.items():
        name = str(key)
        if not (name.endswith("_image") or name.endswith("_rgb")):
            continue
        shape = getattr(value, "shape", None)
        if not shape or len(shape) < 2:
            continue
        camera_name = name.rsplit("_", 1)[0]
        height, width = int(shape[0]), int(shape[1])
        try:
            intrinsics = camera_utils.get_camera_intrinsic_matrix(sim, camera_name, height, width)
            extrinsics = camera_utils.get_camera_extrinsic_matrix(sim, camera_name)
        except Exception:  # noqa: BLE001 - a missing camera only skips its metadata
            continue
        cameras[name] = {
            "name": camera_name,
            "height": height,
            "width": width,
            "intrinsics": [[float(v) for v in row] for row in intrinsics],
            "extrinsics": [[float(v) for v in row] for row in extrinsics],
        }
    return cameras


def refresh_depth_maps(
    raw: Mapping[str, Any],
    *,
    environment: Any,
    cameras: Mapping[str, Any],
    enabled: bool,
    converter: DepthConverter,
) -> tuple[dict[str, Any], list[str]]:
    """Recompute the grounding depth maps, degrading instead of raising.

    Depth is an opt-in grounding side channel. A conversion fault costs the
    episode its ``back_project`` support for that camera, never the camera
    images, the proprio state, or the terminal transition; failures are
    returned as warnings and the camera is simply left ungrounded.
    """

    if not enabled:
        return {}, []
    maps: dict[str, Any] = {}
    warnings: list[str] = []
    for key, value in raw.items():
        name = str(key)
        if not name.endswith("_depth") or value is None:
            continue
        base = name[: -len("_depth")]
        camera = next(
            (
                candidate
                for candidate in (f"{base}_image", f"{base}_rgb", base)
                if candidate in cameras
            ),
            None,
        )
        if camera is None:
            continue
        if environment is None:
            warnings.append(f"{camera}: environment is unavailable for depth conversion")
            continue
        try:
            maps[camera] = converter(environment, value)
        except Exception as exc:  # noqa: BLE001 - optional grounding data degrades
            warnings.append(f"{camera}: {type(exc).__name__}: {exc}")
    for warning in warnings:
        logger.warning("depth unavailable (%s)", warning)
    return maps, warnings
