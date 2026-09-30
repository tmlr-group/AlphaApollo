# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""LIBERO observation, image and optional metric-depth projection."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.robotics.backends import imaging
from alphaapollo.common.execution.robotics.geometry import ground_metric_depth
from alphaapollo.common.execution.robotics.schemas import (
    RobotGroundedPoint,
    RobotObservation,
    RobotTask,
)
from alphaapollo.common.execution.robotics.schemas import (
    simulator_json_value as json_value,
)
from alphaapollo.common.execution.workspace import ArtifactStore

ImageEncoder = imaging.ImageEncoder
DepthConverter = imaging.DepthConverter
Clock = Callable[[], str]
IMAGE_ORIENTATION = "raw"

_IMAGES = {
    "agentview_image": "fixed_camera",
    "robot0_eye_in_hand_image": "wrist_camera",
}
_DEPTHS = {
    "agentview_depth": "fixed_camera",
    "robot0_eye_in_hand_depth": "wrist_camera",
}
_PROPRIO = (
    "robot0_joint_pos",
    "robot0_gripper_qpos",
    "robot0_eef_pos",
    "robot0_eef_quat",
)


def upright_video_frame(frame: Any) -> Any:
    """Project a raw LIBERO render into the human-visible video orientation."""

    import numpy as np

    from alphaapollo.common.execution.robotics.orientation import (
        PlannerImageTransform,
        planner_image_transform,
    )

    array = np.asarray(frame)
    if array.ndim < 2:
        raise ValueError("a LIBERO video frame must have at least two dimensions")
    transform = planner_image_transform(IMAGE_ORIENTATION)
    if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
        array = array[::-1]
    elif transform is PlannerImageTransform.FLIP_LEFT_RIGHT:
        array = array[:, ::-1]
    return np.ascontiguousarray(array)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_utc_now = utc_now


def _encode_png(image: Any) -> bytes:
    return imaging.encode_png(image, source="LIBERO")


_default_depth_converter = imaging.metric_depth


def _render_depth(environment: Any, camera: Mapping[str, Any]) -> Any:
    """Match robosuite's camera-depth observable without advancing physics."""

    from robosuite import macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    _, depth = environment.sim.render(
        camera_name=camera["name"],
        width=camera["width"],
        height=camera["height"],
        depth=True,
    )
    return depth[:: IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]]


class Observation:
    """Own observation conversion and geometry caches, independent of a session."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore | None,
        enable_depth: bool,
        image_encoder: ImageEncoder,
        depth_converter: DepthConverter,
        clock: Clock,
    ) -> None:
        self._artifact_store = artifact_store
        self._enable_depth = enable_depth
        self._image_encoder = image_encoder
        self._depth_converter = depth_converter
        self._clock = clock
        self.clear()

    def clear(self) -> None:
        self._cameras: dict[str, Any] = {}
        self._depth_maps: dict[str, Any] = {}

    def _refresh_geometry(self, raw: Mapping[str, Any], environment: Any) -> list[str]:
        native_cameras = imaging.camera_metadata(environment, raw)
        self._cameras = {
            role: native_cameras[source]
            for source, role in _IMAGES.items()
            if source in native_cameras
        }
        depth_input = {
            source.replace("_depth", "_image"): raw.get(source.replace("_depth", "_image"))
            for source in _DEPTHS
        }
        depth_input.update({source: raw.get(source) for source in _DEPTHS})
        warnings = []
        if self._enable_depth:
            # The pinned harness creates RGB-only environments. Render missing
            # depth from the same live state through the public simulator API;
            # retain upstream reset/step ownership and its RGB observations.
            for source in _DEPTHS:
                camera = native_cameras.get(source.replace("_depth", "_image"))
                if depth_input[source] is not None or camera is None:
                    continue
                try:
                    depth_input[source] = _render_depth(environment, camera)
                except Exception as exc:
                    warnings.append(
                        f"{source}: depth rendering failed: {type(exc).__name__}: {exc}"
                    )
        native_depths, conversion_warnings = imaging.refresh_depth_maps(
            depth_input,
            environment=environment,
            cameras={
                source: native_cameras[source] for source in _IMAGES if source in native_cameras
            },
            enabled=self._enable_depth,
            converter=self._depth_converter,
        )
        self._depth_maps = {
            _IMAGES[source]: depth for source, depth in native_depths.items() if source in _IMAGES
        }
        return warnings + conversion_warnings

    def convert(
        self,
        raw: Any,
        *,
        task: RobotTask,
        environment: Any,
        environment_metadata: Mapping[str, Any],
        steps_used: int,
        after_step: bool,
    ) -> RobotObservation:
        if not isinstance(raw, Mapping):
            raise TypeError("LIBERO observation must be a mapping")
        warnings = self._refresh_geometry(raw, environment)
        proprio = {
            key: json_value(raw[key], path=f"$.state.{key}") for key in _PROPRIO if key in raw
        }
        refs: list[ArtifactRef] = []
        roles: dict[str, str] = {}
        try:
            for source, role in _IMAGES.items():
                image = raw.get(source)
                if image is None:
                    continue
                if self._artifact_store is None:
                    raise RuntimeError(
                        f"LIBERO observation contains {source!r}, but no artifact_store "
                        "was configured"
                    )
                encoded = self._image_encoder(image)
                if not isinstance(encoded, bytes):
                    raise TypeError("image_encoder must return bytes")
                artifact = self._artifact_store.put(
                    encoded, type_="image/png", created_by="libero-backend"
                )
                ref = self._artifact_store.ref(artifact)
                refs.append(ref)
                roles[role] = ref.id
        except Exception as exc:
            if not after_step:
                raise
            warnings.append(f"observation conversion failed: {type(exc).__name__}: {exc}")
            refs, roles = [], {}
        metadata: dict[str, Any] = {
            "backend": "harness",
            "runtime": "harness",
            "task_id": task.task_id,
            "artifact_roles": roles,
            "environment": dict(environment_metadata),
            "steps_used": steps_used,
        }
        if self._cameras:
            metadata["cameras"] = dict(self._cameras)
        if warnings:
            metadata["depth_warnings"] = warnings
        return RobotObservation(
            state={"proprio": proprio, "instruction": task.instruction},
            artifact_refs=tuple(refs),
            timestamp=self._clock(),
            backend_metadata=metadata,
        )

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
        steps_used: int,
        observation_timestamp: str,
    ) -> RobotGroundedPoint:
        if not self._enable_depth:
            raise RuntimeError("LIBERO metric depth is disabled; set enable_depth=true")
        depth = self._depth_maps.get(camera)
        camera_meta = self._cameras.get(camera)
        if depth is None:
            raise RuntimeError(f"current LIBERO observation has no depth for camera {camera!r}")
        if not isinstance(camera_meta, Mapping):
            raise ValueError(f"unknown LIBERO camera {camera!r}")
        width, height = int(camera_meta["width"]), int(camera_meta["height"])
        if not 0 <= pixel_x < width or not 0 <= pixel_y < height:
            raise ValueError(f"pixel ({pixel_x}, {pixel_y}) is outside {camera} {width}x{height}")
        depth_m = imaging.depth_pixel(depth, pixel_x=pixel_x, pixel_y=pixel_y)
        return ground_metric_depth(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            calibration_pixel_x=pixel_x,
            calibration_pixel_y=height - 1 - pixel_y,
            image_width=width,
            image_height=height,
            depth_m=depth_m,
            intrinsics=camera_meta["intrinsics"],
            camera_to_world=camera_meta["extrinsics"],
            steps_used=steps_used,
            observation_timestamp=observation_timestamp,
        )


__all__ = ["IMAGE_ORIENTATION", "Observation", "json_value", "upright_video_frame"]
