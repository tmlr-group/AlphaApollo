"""LIBERO image, calibration, depth and optional evidence projection."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.robotics.geometry import ground_metric_depth
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError
from alphaapollo.common.execution.robotics.schemas import (
    RobotGroundedPoint,
    RobotObservation,
)

logger = logging.getLogger(__name__)

_IMAGE_ROLES = {
    "agentview_image": "fixed_camera",
    "robot0_eye_in_hand_image": "wrist_camera",
}

_DEPTH_ROLES = {
    "agentview_depth": "fixed_camera",
    "robot0_eye_in_hand_depth": "wrist_camera",
}

_PROPRIO_KEYS = (
    "robot0_joint_pos",
    "robot0_gripper_qpos",
    "robot0_eef_pos",
    "robot0_eef_quat",
)

_LIBERO_IMAGE_ORIENTATION = "raw"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _encode_png(image: Any) -> bytes:
    """Encode an RGB observation without importing robotics extras at module load."""

    try:
        import imageio.v3 as iio
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "LIBERO image encoding requires the optional robotics dependencies"
        ) from exc
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"LIBERO RGB image must have HxWx3 shape, got {array.shape}")
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    return iio.imwrite("<bytes>", array, extension=".png")


def _default_depth_converter(env: Any, depth: Any) -> Any:
    """Convert MuJoCo's normalized depth buffer into metric z-depth."""

    try:
        from robosuite.utils import camera_utils
    except ImportError as exc:
        raise RuntimeError(
            "LIBERO depth conversion requires the optional robosuite dependency"
        ) from exc
    sim = getattr(env, "sim", None)
    if sim is None:
        sim = getattr(getattr(env, "env", None), "sim", None)
    if sim is None:
        raise RuntimeError("LIBERO environment exposes no simulator for depth conversion")
    return camera_utils.get_real_depth_map(sim, depth)


def _resolve_success_oracle(env: Any) -> Callable[[], Any]:
    """Find the env's ``check_success`` oracle, walking one wrapper level.

    Fails closed: robosuite's ``done`` is also True on horizon timeout, so an
    env without the oracle cannot distinguish success from running out of
    time — falling back to ``done`` would fabricate positives into the
    reward signal.
    """

    for candidate in (env, getattr(env, "env", None)):
        if candidate is None:
            continue
        check = getattr(candidate, "check_success", None)
        if callable(check):
            return check
    raise RobotEvidenceError(
        "LIBERO env exposes no check_success oracle (checked env and env.env); "
        "refusing to run with a fail-open success signal"
    )


def _native_episode_done(env: Any) -> bool:
    """Read robosuite's native terminal state hidden by LIBERO's step result.

    The pinned ``OffScreenRenderEnv`` stores the underlying BDDL environment at
    ``env.env``.  ``BDDLBaseDomain.step`` overwrites the returned ``done`` with
    task success, while the underlying robosuite environment keeps its horizon
    state in ``done``.  Both signals are needed to stop before a post-horizon
    ``step`` raises ``ValueError``.
    """

    native = getattr(env, "env", None)
    done = getattr(native, "done", None)
    if not isinstance(done, bool):
        raise RuntimeError(
            "LIBERO env exposes no boolean native terminal state at env.env.done; "
            "refusing to continue past an unverifiable simulator horizon"
        )
    return done


def _camera_metadata(
    env: Any,
    *,
    names: Sequence[tuple[str, str]],
    height: int,
    width: int,
) -> dict[str, Any]:
    """Best-effort intrinsics/extrinsics per camera role for geometric tools.

    Absent metadata is not an error: simulators without a reachable ``sim``
    handle (or older robosuite APIs) simply omit it, and inspection tools
    report it as unavailable.
    """

    try:
        from robosuite.utils import camera_utils
    except ImportError:
        return {}
    sim = getattr(env, "sim", None)
    if sim is None:
        sim = getattr(getattr(env, "env", None), "sim", None)
    if sim is None:
        return {}
    cameras: dict[str, Any] = {}
    for camera_name, role in names:
        try:
            intrinsics = camera_utils.get_camera_intrinsic_matrix(sim, camera_name, height, width)
            extrinsics = camera_utils.get_camera_extrinsic_matrix(sim, camera_name)
        except Exception:  # noqa: BLE001 - a missing camera only skips its metadata
            continue
        cameras[role] = {
            "name": camera_name,
            "height": height,
            "width": width,
            "intrinsics": [[float(v) for v in row] for row in intrinsics],
            "extrinsics": [[float(v) for v in row] for row in extrinsics],
        }
    return cameras


def _to_json(value: Any, *, path: str) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    elif hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _to_json(item, path=f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(item, path=f"{path}[]") for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        return value
    raise TypeError(f"{path} has non-JSON type {type(value).__name__}")


def _transition_info(
    native_info: Any,
    reward: Any,
) -> tuple[float | None, dict[str, Any]]:
    if not isinstance(native_info, Mapping):
        raise TypeError("LIBERO env.step info must be a mapping")
    info: dict[str, Any] = {}
    warnings: list[str] = []
    for key, value in native_info.items():
        name = str(key)
        try:
            info[name] = _to_json(value, path=f"$.info.{name}")
        except Exception as exc:
            warnings.append(f"info.{name}: {type(exc).__name__}: {exc}")
    if reward is None:
        if warnings:
            info["transition_warnings"] = warnings
        return None, info
    try:
        value = float(reward)
        encoded = _to_json(value, path="$.reward")
    except Exception as exc:
        warnings.append(f"reward: {type(exc).__name__}: {exc}")
        value = None
    else:
        info["reward"] = encoded
    if warnings:
        info["transition_warnings"] = warnings
    return value, info


def _upright_video_frame(frame: Any) -> Any:
    """Turn one raw render buffer the right way up for the episode video.

    The video is the one artifact a person actually watches when deciding
    whether a run did what it claims, and it was written straight from the
    raw buffer: upside down. The correction is the shared stored-to-visible
    decision, driven by the same orientation constant the observation
    metadata declares -- a single-axis flip. Turning it 180 degrees instead
    would land the scene right way up and mirrored, so a reviewer watching
    the arm reach left would be watching an arm that reached right.

    The stored artifacts and the VLA path stay raw on purpose: the policy
    is pinned to its training-time transform, and the model-visible
    projection corrects its own copy. Only the human-facing video is
    corrected here.
    """

    import numpy as np

    from alphaapollo.common.execution.robotics.orientation import (
        PlannerImageTransform,
        planner_image_transform,
    )

    array = np.asarray(frame)
    if array.ndim < 2:
        raise ValueError("a video frame must have at least two dimensions")
    transform = planner_image_transform(_LIBERO_IMAGE_ORIENTATION)
    if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
        array = array[::-1]
    elif transform is PlannerImageTransform.FLIP_LEFT_RIGHT:
        array = array[:, ::-1]
    # A flipped view has negative strides some encoders reject; hand the
    # sink ordinary contiguous storage.
    return np.ascontiguousarray(array)


class View:
    """Current observation and private metric depth, with no simulator lifecycle."""

    def __init__(self, store, *, enabled, encoder, converter, clock):
        self._artifact_store = store
        self._enable_depth = enabled
        self._image_encoder = encoder
        self._depth_converter = converter
        self._clock = clock
        self._depth_maps = {}
        self._observation = None

    def clear(self):
        self._depth_maps = {}
        self._observation = None

    def convert(self, raw, *, task, environment, steps, simulator, strict):
        """Encode once; optional evidence failures after a step preserve its state."""
        if not isinstance(raw, Mapping):
            raise TypeError("LIBERO observation must be a mapping")
        metadata = {
            "backend": "harness",
            "task_id": task.task_id,
            "environment": dict(environment),
            "artifact_roles": {},
            "steps_used": steps,
        }
        depth_warnings = self._update_depth_maps(raw, environment=simulator)
        if depth_warnings:
            metadata["depth_warnings"] = depth_warnings
        refs, proprio = [], {}
        try:
            refs, metadata["artifact_roles"] = self._encode_images(raw)
            proprio = {
                key: _to_json(raw[key], path=f"$.state.{key}")
                for key in _PROPRIO_KEYS
                if key in raw
            }
        except Exception as exc:
            if strict:
                raise
            # A failed frame must never hide the physical action or terminal result.
            refs, metadata["artifact_roles"] = [], {}
            metadata.pop("depth_warnings", None)
            metadata["observation_warning"] = (
                f"observation conversion failed: {type(exc).__name__}: {exc}"
            )
            dropped = []
            for key in _PROPRIO_KEYS:
                if key in raw:
                    try:
                        proprio[key] = _to_json(raw[key], path=f"$.state.{key}")
                    except Exception:
                        dropped.append(key)
            if dropped:
                metadata["dropped_state_fields"] = dropped
        self._observation = RobotObservation(
            state={"proprio": proprio},
            artifact_refs=tuple(refs),
            timestamp=self._clock(),
            backend_metadata=metadata,
        )
        return self._observation

    def _encode_images(self, raw: Mapping[str, Any]) -> tuple[list[ArtifactRef], dict[str, str]]:
        refs: list[ArtifactRef] = []
        roles: dict[str, str] = {}
        for source, role in _IMAGE_ROLES.items():
            image = raw.get(source)
            if image is None or getattr(image, "size", None) == 0:
                continue
            if isinstance(image, Sequence) and not image:
                continue
            if self._artifact_store is None:
                raise RuntimeError(
                    f"LIBERO observation contains {source!r}, but no artifact_store was configured"
                )
            encoded = self._image_encoder(image)
            if not isinstance(encoded, bytes):
                raise TypeError("image_encoder must return bytes")
            ref = self._artifact_store.ref(
                self._artifact_store.put(encoded, type_="image/png", created_by="libero-backend")
            )
            refs.append(ref)
            roles[role] = ref.id
        return refs, roles

    @staticmethod
    def _depth_value(depth: Any, *, pixel_x: int, pixel_y: int) -> float:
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

    def _update_depth_maps(self, raw: Mapping[str, Any], *, environment: Any) -> list[str]:
        """Refresh the backend-private depth maps, degrading instead of raising.

        Depth is an opt-in grounding side channel. A conversion fault must cost
        the episode its ``back_project`` support for that camera, never the
        camera images, the proprio state, or the terminal transition that the
        observation carries, so failures are reported and the camera is simply
        left ungrounded.
        """

        self._depth_maps = {}
        if not self._enable_depth:
            return []
        maps: dict[str, Any] = {}
        warnings: list[str] = []
        for source, role in _DEPTH_ROLES.items():
            value = raw.get(source)
            if value is None or getattr(value, "size", None) == 0:
                continue
            if environment is None:
                warnings.append(f"{role}: LIBERO environment is unavailable for depth conversion")
                continue
            try:
                maps[role] = self._depth_converter(environment, value)
            except Exception as exc:  # noqa: BLE001 - optional grounding data degrades
                warnings.append(f"{role}: {type(exc).__name__}: {exc}")
        self._depth_maps = maps
        for warning in warnings:
            logger.warning("LIBERO depth unavailable (%s)", warning)
        return warnings

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        """Ground one raw camera pixel against the current metric depth."""

        if not self._enable_depth:
            raise RuntimeError("LIBERO metric depth is disabled; set enable_depth=true")
        depth = self._depth_maps.get(camera)
        if depth is None:
            raise RuntimeError(f"current LIBERO observation has no depth for camera {camera!r}")
        observation = self._observation
        cameras = observation.backend_metadata["environment"].get("cameras", {})
        camera_meta = cameras.get(camera) if isinstance(cameras, Mapping) else None
        if not isinstance(camera_meta, Mapping):
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(self._depth_maps)}")
        width = int(camera_meta["width"])
        height = int(camera_meta["height"])
        if not 0 <= pixel_x < width or not 0 <= pixel_y < height:
            raise ValueError(
                f"pixel ({pixel_x}, {pixel_y}) is outside camera {camera!r} image {width}x{height}"
            )
        depth_m = self._depth_value(depth, pixel_x=pixel_x, pixel_y=pixel_y)
        return ground_metric_depth(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            # The MuJoCo buffers are bottom-up, so the depth sample is indexed
            # by the raw row.  robosuite's intrinsics pair with an extrinsic
            # whose y axis points down the *upright* image, so calibration
            # counts rows from the top instead.  The two rows are mirror
            # images and using one for both puts the point on the wrong side
            # of the optical axis.
            calibration_pixel_x=pixel_x,
            calibration_pixel_y=height - 1 - pixel_y,
            image_width=width,
            image_height=height,
            depth_m=depth_m,
            intrinsics=camera_meta["intrinsics"],
            camera_to_world=camera_meta["extrinsics"],
            steps_used=observation.backend_metadata["steps_used"],
            observation_timestamp=observation.timestamp,
        )
