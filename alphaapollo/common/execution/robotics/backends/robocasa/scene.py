# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Official RoboCasa source verification, upright observations, and metric geometry."""

from __future__ import annotations

import importlib
import logging
import math
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef, require_json_value
from alphaapollo.common.execution.robotics.geometry import ground_metric_depth
from alphaapollo.common.execution.robotics.protocol import (
    RobotEvidenceError,
    RobotProtocolError,
)
from alphaapollo.common.execution.robotics.schemas import (
    RobotGroundedPoint,
    RobotObservation,
    RobotTask,
)
from alphaapollo.common.execution.robotics.sources import source as _source

logger = logging.getLogger(__name__)


class _RoboCasaProtocolValueError(RobotProtocolError, ValueError):
    """Protocol error that preserves direct-backend ``ValueError`` catches."""


class _RoboCasaEvidenceValueError(RobotEvidenceError, ValueError):
    """Evidence error that preserves direct-backend ``ValueError`` catches."""


ImageEncoder = Callable[[Any], bytes]
DepthConverter = Callable[[Any, Any], Any]
Clock = Callable[[], str]

ROBOCASA_REVISION = "b4684e6ee37d377cc392e98302a6b916d588b415"
_OFFICIAL_ROBOCASA_CHECKOUT = _source("robocasa")
ROBOSUITE_REVISION = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
_OFFICIAL_ROBOSUITE_CHECKOUT = _source("robosuite")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _camera_metadata(environment: Any, raw: Any) -> dict[str, Any]:
    """Best-effort intrinsics/extrinsics per observed camera for geometric tools.

    Camera names and render sizes are derived from the observation's image
    keys, so this tracks whatever camera set the RoboCasa scene exposes.
    Absent metadata is not an error: inspection tools report it as unavailable.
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


def _encode_png(image: Any) -> bytes:
    """Encode an RGB observation without importing robotics extras at module load."""

    try:
        import imageio.v3 as iio
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "RoboCasa image encoding requires the optional robotics dependencies"
        ) from exc
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"RoboCasa RGB image must have HxWx3 shape, got {array.shape}")
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    return iio.imwrite("<bytes>", array, extension=".png")


def _json_value(value: Any, *, path: str) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    elif hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, Mapping):
        value = {str(key): _json_value(item, path=f"{path}.{key}") for key, item in value.items()}
    elif isinstance(value, tuple):
        value = [_json_value(item, path=f"{path}[]") for item in value]
    elif isinstance(value, list):
        value = [_json_value(item, path=f"{path}[]") for item in value]
    require_json_value(value, path=path)
    return value


def _git_output(checkout: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ("git", "-C", str(checkout), *args),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(
            f"cannot verify the pinned official RoboCasa checkout at {checkout}: {detail.strip()}"
        ) from exc
    return completed.stdout.strip()


def _preflight_official_robocasa_runtime(task: RobotTask) -> dict[str, Any]:
    """Fail closed unless the official third_party checkouts serve this reset.

    The RoboCasa365 runtime is the pinned submodule pair under
    ``third_party/`` — the same contract LIBERO uses. A prepared task's
    ``environment_version`` names the exact pair, so this preflight refuses
    an uninitialized submodule, a moved pin, tracked modifications, a
    prepared task minted on another pair, or an imported runtime resolving
    outside the official checkouts (for example a PYTHONPATH entry left
    from a pre-submodule deployment). Untracked files are tolerated: the
    runtime-downloaded asset pool legitimately lands inside the checkout
    and is never committed.
    """

    expected = re.fullmatch(
        r"robocasa-([0-9a-f]{40})\+robosuite-([0-9a-f]{40})", task.environment_version
    )
    if expected is None:
        raise _RoboCasaProtocolValueError(
            "RoboCasa environment_version must be 'robocasa-<40-hex>+robosuite-<40-hex>' "
            f"to run against the official checkouts; got {task.environment_version!r}"
        )
    checkouts = (
        (
            "robocasa",
            _OFFICIAL_ROBOCASA_CHECKOUT,
            ROBOCASA_REVISION,
            expected.group(1),
        ),
        (
            "robosuite",
            _OFFICIAL_ROBOSUITE_CHECKOUT,
            ROBOSUITE_REVISION,
            expected.group(2),
        ),
    )
    revisions: dict[str, str] = {}
    for name, checkout, official_revision, declared_revision in checkouts:
        if not (checkout / ".git").exists():
            raise RuntimeError(
                f"official {name} source is missing; run "
                "python -m alphaapollo.common.execution.robotics.containers exec; "
                "the launcher sets ALPHAAPOLLO_ROBOTICS_SOURCES"
            )
        measured = _git_output(checkout, "rev-parse", "HEAD")
        if measured != official_revision:
            raise RobotProtocolError(
                f"official {name} checkout revision mismatch: expected "
                f"{official_revision}, got {measured}"
            )
        if measured != declared_revision:
            raise _RoboCasaProtocolValueError(
                f"the prepared task requires the {name}-{declared_revision} runtime; "
                f"this repository pins {official_revision}. Rebuild the prepared "
                "dataset from the pinned official checkout."
            )
        if _git_output(checkout, "status", "--porcelain", "--untracked-files=no"):
            raise RobotProtocolError(
                f"official {name} checkout has tracked modifications; refusing "
                "non-reproducible runtime"
            )
        revisions[name] = measured
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            raise RuntimeError(
                f"the official {name} checkout is pinned but does not import; create "
                "the robotics environment with 'bash requirements/install.sh robotics "
                "--env robocasa'"
            ) from exc
        source = getattr(module, "__file__", None)
        if not isinstance(source, str) or not source:
            raise _RoboCasaEvidenceValueError(
                f"imported {name} exposes no source file; refusing foreign RoboCasa runtime"
            )
        resolved = Path(source).resolve()
        try:
            resolved.relative_to(checkout)
        except ValueError:
            raise RobotProtocolError(
                f"imported {name} from {resolved}, outside the official checkout "
                f"{checkout}; remove other robocasa/robosuite entries from PYTHONPATH"
            ) from None
    if revisions["robocasa"] != task.backend_metadata.get("source_revision"):
        raise _RoboCasaProtocolValueError(
            "RoboCasa runtime disagrees with prepared source_revision"
        )
    return {
        "benchmark": "robocasa",
        "revision": revisions["robocasa"],
        "robosuite_revision": revisions["robosuite"],
    }


def _default_depth_converter(environment: Any, depth: Any) -> Any:
    try:
        from robosuite.utils import camera_utils
    except ImportError as exc:
        raise RuntimeError(
            "RoboCasa depth conversion requires the official robosuite runtime; "
            "create it with 'bash requirements/install.sh robotics --env robocasa'"
        ) from exc
    sim = getattr(environment, "sim", None)
    if sim is None:
        raise RuntimeError("RoboCasa environment exposes no simulator for depth conversion")
    return camera_utils.get_real_depth_map(sim, depth)


class Scene:
    """Observation and geometry support; no simulator lifecycle or episode loop."""

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        """Ground one raw camera pixel against the current metric depth."""
        self._require_active("back_project")
        if not self._enable_depth:
            raise RuntimeError("RoboCasa metric depth is disabled; set enable_depth=true")
        depth = self._depth_maps.get(camera)
        if depth is None:
            raise RuntimeError(f"current RoboCasa observation has no depth for camera {camera!r}")
        camera_meta = self._cameras.get(camera)
        if not isinstance(camera_meta, Mapping):
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(self._depth_maps)}")
        width = int(camera_meta["width"])
        height = int(camera_meta["height"])
        if not 0 <= pixel_x < width or not 0 <= pixel_y < height:
            raise ValueError(
                f"pixel ({pixel_x}, {pixel_y}) is outside camera {camera!r} image {width}x{height}"
            )
        depth_m = self._depth_value(depth, pixel_x=pixel_x, pixel_y=pixel_y)
        observation = self.observe()
        return ground_metric_depth(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            # Official Gym has already made both RGB and depth upright.
            calibration_pixel_x=pixel_x,
            calibration_pixel_y=pixel_y,
            image_width=width,
            image_height=height,
            depth_m=depth_m,
            intrinsics=camera_meta["intrinsics"],
            camera_to_world=camera_meta["extrinsics"],
            steps_used=self._steps_used,
            observation_timestamp=observation.timestamp,
        )

    def _convert_observation(
        self,
        raw: Any,
        *,
        task: RobotTask | None,
        cameras: Mapping[str, Any] | None = None,
        environment: Any | None = None,
        environment_metadata: Mapping[str, Any] | None = None,
    ) -> RobotObservation:
        if not isinstance(raw, Mapping):
            raise TypeError("RoboCasa observation must be a mapping")
        resolved_cameras = self._cameras if cameras is None else cameras
        depth_warnings = self._update_depth_maps(
            raw,
            environment=environment or self._native,
            cameras=resolved_cameras,
        )
        state: dict[str, Any] = {}
        artifact_refs: list[ArtifactRef] = []
        artifact_roles: dict[str, str] = {}
        for key, value in raw.items():
            name = str(key)
            if name.endswith("_depth"):
                continue
            if name.endswith("_image") or name.endswith("_rgb"):
                if value is None:
                    continue
                if self._artifact_store is None:
                    raise RuntimeError(
                        f"RoboCasa observation contains {name!r}, but no artifact_store "
                        "was configured"
                    )
                encoded = self._image_encoder(value)
                if not isinstance(encoded, bytes):
                    raise TypeError("image_encoder must return bytes")
                artifact = self._artifact_store.put(
                    encoded,
                    type_="image/png",
                    created_by="robocasa-backend",
                )
                ref = self._artifact_store.ref(artifact)
                artifact_refs.append(ref)
                artifact_roles[name] = ref.id
                continue
            state[name] = _json_value(value, path=f"$.state.{name}")
        metadata: dict[str, Any] = {
            "backend": "harness",
            "artifact_roles": artifact_roles,
        }
        # The per-episode environment block (orientation, identity, scene)
        # rides every observation; on later steps it is the stored episode
        # metadata from reset.
        episode_environment = environment_metadata or self._native_metadata
        if episode_environment is not None:
            metadata["environment"] = dict(episode_environment)
        # Pin the contract shape both in-process backends publish: robot state
        # nests under state.proprio (matching LIBERO), so consumers never need
        # to guess between nested and flat layouts.
        state = {"proprio": state}
        if resolved_cameras:
            metadata["cameras"] = dict(resolved_cameras)
        if depth_warnings:
            metadata["depth_warnings"] = depth_warnings
        if task is not None:
            metadata["task_id"] = task.task_id
        return RobotObservation(
            state=state,
            artifact_refs=tuple(artifact_refs),
            timestamp=self._clock(),
            backend_metadata=metadata,
        )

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

    def _update_depth_maps(
        self,
        raw: Mapping[str, Any],
        *,
        environment: Any,
        cameras: Mapping[str, Any],
    ) -> list[str]:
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
                warnings.append(
                    f"{camera}: RoboCasa environment is unavailable for depth conversion"
                )
                continue
            try:
                maps[camera] = self._depth_converter(environment, value)
            except Exception as exc:  # noqa: BLE001 - optional grounding data degrades
                warnings.append(f"{camera}: {type(exc).__name__}: {exc}")
        self._depth_maps = maps
        for warning in warnings:
            logger.warning("RoboCasa depth unavailable (%s)", warning)
        return warnings

    def _convert_observation_after_step(
        self, raw: Any, *, task: RobotTask | None
    ) -> RobotObservation:
        """Publish the post-step state even when optional image storage fails."""

        try:
            return self._convert_observation(raw, task=task)
        except Exception as exc:
            if not isinstance(raw, Mapping):
                raise
            # A failed artifact encoder must not roll back the simulator step
            # or leave observe() returning the pre-step frame.  Preserve all
            # non-image state and annotate the degraded observation.
            state: dict[str, Any] = {}
            dropped: list[str] = []
            for key, value in raw.items():
                name = str(key)
                if name.endswith("_image") or name.endswith("_rgb") or name.endswith("_depth"):
                    continue
                try:
                    state[name] = _json_value(value, path=f"$.state.{name}")
                except Exception:
                    dropped.append(name)
            metadata: dict[str, Any] = {
                "backend": "harness",
                "artifact_roles": {},
                "observation_warning": (
                    f"observation conversion failed: {type(exc).__name__}: {exc}"
                ),
            }
            if self._native_metadata is not None:
                metadata["environment"] = dict(self._native_metadata)
            if self._cameras:
                metadata["cameras"] = self._cameras
            if task is not None:
                metadata["task_id"] = task.task_id
            if dropped:
                metadata["dropped_state_fields"] = dropped
            return RobotObservation(
                state={"proprio": state},
                artifact_refs=(),
                timestamp=self._clock(),
                backend_metadata=metadata,
            )
