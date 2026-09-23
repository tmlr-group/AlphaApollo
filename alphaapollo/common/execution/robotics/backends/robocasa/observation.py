# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Convert RoboCasa images, robot state and metric depth for Apollo.

Encoding, depth-pixel reading, camera calibration and depth-map refresh live
in the shared :mod:`backends.imaging` kit; this module keeps only what is
RoboCasa-specific: the field projection (``_CAMERAS``/``_STATE`` mirror the
pinned upstream wrapper schema -- a harness key rename breaks here), the
world-frame EEF composition, and the Observation owner of the per-episode
camera and depth caches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef, require_json_value
from alphaapollo.common.execution.robotics.backends import imaging
from alphaapollo.common.execution.robotics.geometry import ground_metric_depth
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError
from alphaapollo.common.execution.robotics.schemas import (
    RobotGroundedPoint,
    RobotObservation,
    RobotTask,
)

ImageEncoder = imaging.ImageEncoder
DepthConverter = imaging.DepthConverter
Clock = Callable[[], str]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def json_value(value: Any, *, path: str) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    elif hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, Mapping):
        value = {str(key): json_value(item, path=f"{path}.{key}") for key, item in value.items()}
    elif isinstance(value, (tuple, list)):
        value = [json_value(item, path=f"{path}[]") for item in value]
    require_json_value(value, path=path)
    return value


# Binding points: the adapter's defaults (``_utc_now``/``_encode_png``) and
# the tests' ``_camera_metadata`` monkeypatch seam.
_utc_now = utc_now
_encode_png = imaging.encode_png
_camera_metadata = imaging.camera_metadata

# Official Gym wrapper field names -> Apollo observation roles.
_CAMERAS = (
    ("video.robot0_agentview_left", "robot0_agentview_left_image"),
    ("video.robot0_agentview_right", "robot0_agentview_right_image"),
    ("video.robot0_eye_in_hand", "robot0_eye_in_hand_image"),
)
_STATE = (
    ("state.end_effector_position_relative", "robot0_base_to_eef_pos"),
    ("state.end_effector_rotation_relative", "robot0_base_to_eef_quat"),
    ("state.gripper_qpos", "robot0_gripper_qpos"),
    ("state.base_position", "robot0_base_pos"),
    ("state.base_rotation", "robot0_base_quat"),
)


def project(raw: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Project one official wrapper observation onto Apollo roles.

    Returns the projected fields (including the composed world-frame EEF
    pose) and the wrapper's live-sampled task instruction.
    """
    instruction = raw.get("annotation.human.task_description")
    if not isinstance(instruction, str) or not instruction.strip():
        raise RobotEvidenceError("RoboCasa wrapper observation lacks its sampled instruction")
    projected: dict[str, Any] = {}
    for source, role in _CAMERAS:
        if raw.get(source) is None:
            raise RobotEvidenceError(f"RoboCasa wrapper observation is missing {source}")
        projected[role] = raw[source]
        depth = raw.get(f"{source}_depth")
        if depth is not None:
            projected[role.removesuffix("_image") + "_depth"] = depth
    for source, target in _STATE:
        if source not in raw:
            raise RobotEvidenceError(f"RoboCasa wrapper observation is missing {source}")
        projected[target] = raw[source]
    add_world_eef_pose(projected)
    return projected, instruction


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


class Observation:
    """Observation and geometry support; no simulator lifecycle or episode loop."""

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        """Ground one raw camera pixel against the current metric depth."""
        self._active("back_project")
        if not self._enable_depth:
            raise RuntimeError("RoboCasa metric depth is disabled; set enable_depth=true")
        depth = self._depth_maps.get(camera)
        if depth is None:
            raise RuntimeError(f"current RoboCasa observation has no depth for camera {camera!r}")
        camera_meta = self._cameras.get(camera)
        if not isinstance(camera_meta, Mapping):
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(self._cameras)}")
        width = int(camera_meta["width"])
        height = int(camera_meta["height"])
        if not 0 <= pixel_x < width or not 0 <= pixel_y < height:
            raise ValueError(
                f"pixel ({pixel_x}, {pixel_y}) is outside camera {camera!r} image {width}x{height}"
            )
        depth_m = imaging.depth_pixel(depth, pixel_x=pixel_x, pixel_y=pixel_y)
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
            steps_used=self.steps_used,
            observation_timestamp=observation.timestamp,
        )

    def _convert_observation(
        self,
        raw: Any,
        *,
        task: RobotTask | None,
        cameras: Mapping[str, Any],
        environment: Any,
        environment_metadata: Mapping[str, Any],
    ) -> RobotObservation:
        if not isinstance(raw, Mapping):
            raise TypeError("RoboCasa observation must be a mapping")
        maps, depth_warnings = imaging.refresh_depth_maps(
            raw,
            environment=environment,
            cameras=cameras,
            enabled=self._enable_depth,
            converter=self._depth_converter,
        )
        self._depth_maps = maps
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
            state[name] = json_value(value, path=f"$.state.{name}")
        metadata: dict[str, Any] = {
            "backend": "harness",
            "artifact_roles": artifact_roles,
        }
        # The per-episode environment block (orientation, identity, scene)
        # rides every observation; on later steps it is the stored episode
        # metadata from reset.
        metadata["environment"] = dict(environment_metadata)
        # Pin the contract shape both in-process backends publish: robot state
        # nests under state.proprio (matching LIBERO), so consumers never need
        # to guess between nested and flat layouts.
        state = {"proprio": state}
        if cameras:
            metadata["cameras"] = dict(cameras)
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

    def _refresh_cameras(self, environment: Any, projected: Mapping[str, Any]) -> None:
        """Refresh the calibration cache this mixin owns."""
        self._cameras = _camera_metadata(environment, projected)

    def _convert_observation_after_step(
        self,
        raw: Any,
        *,
        task: RobotTask | None,
        cameras: Mapping[str, Any],
        environment: Any,
        environment_metadata: Mapping[str, Any],
    ) -> RobotObservation:
        """Publish the post-step state even when optional image storage fails."""

        try:
            return self._convert_observation(
                raw,
                task=task,
                cameras=cameras,
                environment=environment,
                environment_metadata=environment_metadata,
            )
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
                    state[name] = json_value(value, path=f"$.state.{name}")
                except Exception:
                    dropped.append(name)
            metadata: dict[str, Any] = {
                "backend": "harness",
                "artifact_roles": {},
                "observation_warning": (
                    f"observation conversion failed: {type(exc).__name__}: {exc}"
                ),
            }
            metadata["environment"] = dict(environment_metadata)
            if cameras:
                metadata["cameras"] = dict(cameras)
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


def add_world_eef_pose(projected: dict[str, Any]) -> None:
    """Compose measured base and relative EEF poses without changing policy inputs.

    The pinned Gym wrapper retains robosuite's EEF body orientation and grip-site
    position. Composing them restores the same world-frame fields the native
    backend exposed; it does not reinterpret the policy's relative orientation.
    """
    import numpy as np

    from alphaapollo.common.execution.robotics.pose import quaternion, vector

    base = quaternion(np.asarray(projected["robot0_base_quat"]).tolist())
    relative = quaternion(np.asarray(projected["robot0_base_to_eef_quat"]).tolist())
    offset = vector(
        np.asarray(projected["robot0_base_to_eef_pos"]).tolist(), 3, "relative EEF position"
    )
    position = vector(np.asarray(projected["robot0_base_pos"]).tolist(), 3, "base position")
    rotated = offset + 2 * np.cross(base[:3], np.cross(base[:3], offset) + base[3] * offset)
    orientation = np.concatenate(
        (
            base[3] * relative[:3] + relative[3] * base[:3] + np.cross(base[:3], relative[:3]),
            [base[3] * relative[3] - np.dot(base[:3], relative[:3])],
        )
    )
    projected["robot0_eef_pos"] = position + rotated
    projected["robot0_eef_quat"] = orientation
