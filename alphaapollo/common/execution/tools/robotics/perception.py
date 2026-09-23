# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Provider-neutral perception contracts and semantic tool handlers."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from statistics import median
from typing import Any, Literal, Protocol, runtime_checkable

from alphaapollo.common.artifacts import ArtifactRef
from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    RobotEpisode,
    is_robot_episode,
    is_robot_inspection_episode,
)
from alphaapollo.common.execution.robotics.evidence import occurrence, record_handler
from alphaapollo.common.execution.robotics.orientation import planner_image_transform
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.robotics._shared import (
    json_mapping,
    object_schema,
    public_observation_payload,
    runtime_failure,
    thaw_json,
)

PERCEPTION_TOOL_SOURCE = "AlphaApollo robotics semantic perception tools"


_MIN_SCORE = {
    "type": "number",
    "minimum": 0.0,
    "maximum": 1.0,
    "description": "Minimum provider confidence included in the result.",
}
_CAMERA = {
    "type": "string",
    "description": "Existing public camera name from rgb_views; defaults to fixed_camera.",
}

SEGMENT_SPEC = ToolSpec(
    tool_id="segment",
    description=(
        "Locate one object you can already name in the current camera frame from a text query; "
        "read-only, never moves the robot and does not change what the policy does. Returns "
        "instances with label, score, pixel bounding box, centroid_pixel and mask_area_fraction, "
        "all in pixel units of that camera's image, not normalized. world_xyz and depth_m are "
        "filled only when the episode exposes metric depth; otherwise they are null and "
        "grounding_valid is false, so plan on image coordinates. Phrase the query as visible "
        "attributes plus one spatial relation to something else in view, in the form 'the [color] "
        "[object] on the [surface]', and avoid dataset-internal or brand names, which ground "
        "poorly. Try another existing camera when the object is occluded. Check that the top "
        "instance is plausible before acting on it; it tells you where something is, not whether "
        "the task is done."
        " Select camera to inspect another existing view. Numbered overlays identify instances. "
        "Mask-based world_xyz is a median visible-surface estimate, not a grasp pose or object "
        "center; inspect grounding_valid_count and grounding_error before trusting it."
    ),
    parameters=object_schema(
        {
            "query": {
                "type": "string",
                "description": "Semantic description of the object to segment.",
            },
            "point": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": (
                    "Optional normalized [x, y] point in the planner-visible camera frame."
                ),
            },
            "min_score": _MIN_SCORE,
            "camera": _CAMERA,
        },
        required=("query",),
    ),
    source=PERCEPTION_TOOL_SOURCE,
)

DETECT_OBJECTS_SPEC = ToolSpec(
    tool_id="detect_objects",
    description=(
        "Find instances matching a category or visual query in a selected camera; read-only, "
        "never moves the "
        "robot and does not change what the policy does. Returns per-instance label, score and "
        "pixel bounding box in pixel units of that camera's image, not normalized, optionally "
        "filtered by a short visual query -- attributes plus a spatial relation, not "
        "dataset-internal names. With SAM3 the label echoes the query; it is not an independently "
        "recognized object category. An omitted query searches for 'object', which can miss "
        "small objects; an empty result does not establish absence. Use segment for depth "
        "grounding. Neither tool establishes task completion."
    ),
    parameters=object_schema(
        {
            "query": {
                "type": "string",
                "description": "Optional semantic filter for returned objects.",
            },
            "min_score": _MIN_SCORE,
            "camera": _CAMERA,
        }
    ),
    source=PERCEPTION_TOOL_SOURCE,
)

PerceptionOperation = Literal["segment", "detect_objects"]


@dataclass(frozen=True, slots=True)
class PerceptionCapabilities:
    """Declared capabilities of one provider binding, not a server attestation.

    ``cameras=None`` permits any existing public camera. A finite tuple narrows
    that selection; the default must belong to it. The general tool contract
    accepts point prompts, while evaluation supplies its legacy text-only
    default explicitly when no declaration was configured.
    """

    point_prompts: bool = True
    cameras: tuple[str, ...] | None = None
    default_camera: str = "fixed_camera"
    metric_depth: bool = True
    camera_calibration: bool = True

    def __post_init__(self) -> None:
        if type(self.point_prompts) is not bool:
            raise TypeError("point_prompts must be a bool")
        if type(self.metric_depth) is not bool:
            raise TypeError("metric_depth must be a bool")
        if type(self.camera_calibration) is not bool:
            raise TypeError("camera_calibration must be a bool")
        if not isinstance(self.default_camera, str) or not self.default_camera.strip():
            raise ValueError("default_camera must be a non-empty public camera name")
        if self.cameras is not None:
            if isinstance(self.cameras, (str, bytes)) or not isinstance(self.cameras, Sequence):
                raise TypeError("cameras must be a sequence of public camera names or null")
            cameras = tuple(self.cameras)
            if not cameras or any(
                not isinstance(name, str) or not name.strip() for name in cameras
            ):
                raise ValueError("cameras must contain non-empty public camera names")
            if len(set(cameras)) != len(cameras):
                raise ValueError("cameras must not contain duplicate names")
            if self.default_camera not in cameras:
                raise ValueError("default_camera must belong to cameras")
            object.__setattr__(self, "cameras", cameras)

    def validate_selection(self, *, point: object, camera: object) -> None:
        """Reject an unavailable request before observation or provider work."""

        if point is not None and not self.point_prompts:
            raise ValueError("perception binding does not support point prompts")
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError("camera must be a non-empty public camera name")
        if self.cameras is not None and camera not in self.cameras:
            raise ValueError(f"perception binding does not support camera {camera!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_prompts": self.point_prompts,
            "cameras": None if self.cameras is None else list(self.cameras),
            "default_camera": self.default_camera,
            "metric_depth": self.metric_depth,
            "camera_calibration": self.camera_calibration,
        }


def perception_tool_spec(spec: ToolSpec, capabilities: PerceptionCapabilities) -> ToolSpec:
    """Publish the same declared limits enforced by the bound perception tools."""

    if not isinstance(capabilities, PerceptionCapabilities):
        raise TypeError("capabilities must be PerceptionCapabilities")
    if spec.tool_id not in {SEGMENT_SPEC.tool_id, DETECT_OBJECTS_SPEC.tool_id}:
        return spec
    if capabilities == PerceptionCapabilities():
        return spec
    parameters = thaw_json(spec.parameters)
    properties = parameters["properties"]
    if not capabilities.point_prompts:
        properties.pop("point", None)
    properties["camera"]["description"] = (
        f"Existing public camera name from rgb_views; defaults to {capabilities.default_camera}."
    )
    if capabilities.cameras is not None:
        properties["camera"]["enum"] = list(capabilities.cameras)
    return replace(spec, parameters=parameters)


@dataclass(frozen=True, slots=True)
class PerceptionRequest:
    """Inspect stored observation handles in the planner-visible image frame.

    A provider resolves each stored artifact and applies its declared
    orientation before inference. ``point`` and every coordinate returned in a
    :class:`PerceptionResult` use that same planner-visible frame.
    """

    operation: PerceptionOperation
    observation: PublicRobotObservation
    query: str | None = None
    point: tuple[float, float] | None = None
    min_score: float = 0.2
    timeout_s: float | None = None
    camera: str = "fixed_camera"

    def __post_init__(self) -> None:
        if self.operation not in ("segment", "detect_objects"):
            raise ValueError("unsupported perception operation")
        if not isinstance(self.observation, PublicRobotObservation):
            raise TypeError("observation must be a PublicRobotObservation")
        if not isinstance(self.camera, str) or not self.camera.strip():
            raise ValueError("camera must be a non-empty public camera name")
        if self.query is not None and (not isinstance(self.query, str) or not self.query.strip()):
            raise ValueError("query must be non-empty when provided")
        if self.operation == "segment" and self.query is None:
            raise ValueError("segment requires a query")
        if self.point is not None:
            point = tuple(self.point)
            if len(point) != 2 or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in point
            ):
                raise ValueError("point must contain two finite numbers")
            object.__setattr__(self, "point", (float(point[0]), float(point[1])))
        if (
            isinstance(self.min_score, bool)
            or not isinstance(self.min_score, (int, float))
            or not math.isfinite(self.min_score)
            or not 0.0 <= self.min_score <= 1.0
        ):
            raise ValueError("min_score must be between zero and one")
        if self.timeout_s is not None and (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive when provided")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "observation": public_observation_payload(self.observation),
            "min_score": self.min_score,
        }
        if self.query is not None:
            payload["query"] = self.query
        if self.point is not None:
            payload["point"] = list(self.point)
        # Preserve the default wire contract for older providers. Non-default
        # selection requires an explicit source acknowledgment in the response.
        if self.camera != "fixed_camera":
            payload["camera"] = self.camera
        return payload


@dataclass(frozen=True, slots=True)
class PerceptionResult:
    """Provider result whose pixel geometry uses the planner-visible frame."""

    items: tuple[Mapping[str, Any], ...]
    provider: str
    model: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "items",
            tuple(
                json_mapping(item, path=f"$.items[{index}]")
                for index, item in enumerate(self.items)
            ),
        )
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be non-empty")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("model must be non-empty when provided")
        object.__setattr__(self, "metadata", json_mapping(self.metadata, path="$.metadata"))


@runtime_checkable
class PerceptionProvider(Protocol):
    """Resolve stored views and inspect them in planner-visible orientation."""

    def inspect(self, request: PerceptionRequest) -> PerceptionResult: ...


@dataclass(slots=True)
class PerceptionTools:
    provider: PerceptionProvider
    episode: RobotEpisode
    default_min_score: float = 0.2
    capabilities: PerceptionCapabilities = PerceptionCapabilities()
    provider_config_identity: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.capabilities, PerceptionCapabilities):
            raise TypeError("capabilities must be PerceptionCapabilities")
        if self.provider_config_identity is not None:
            self.provider_config_identity = json_mapping(
                self.provider_config_identity,
                path="$.provider_config_identity",
            )
        if not isinstance(self.provider, PerceptionProvider):
            raise TypeError("provider must implement PerceptionProvider")
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")
        if (
            isinstance(self.default_min_score, bool)
            or not isinstance(self.default_min_score, (int, float))
            or not 0.0 <= self.default_min_score <= 1.0
        ):
            raise ValueError("default_min_score must be between zero and one")

    @staticmethod
    def _centroid_pixel(item: Mapping[str, Any]) -> tuple[int, int]:
        raw = item.get("centroid_pixel", item.get("centroid"))
        if isinstance(raw, Mapping):
            raw = (raw.get("x"), raw.get("y"))
        if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
            raise ValueError("segment item has no centroid_pixel")
        values = tuple(raw)
        if len(values) != 2 or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("segment centroid_pixel must contain finite x/y values")
        return int(round(float(values[0]))), int(round(float(values[1])))

    def _ground_segment_items(
        self,
        items: tuple[Mapping[str, Any], ...],
    ) -> list[dict[str, Any]]:
        grounded: list[dict[str, Any]] = []
        for raw_item in items:
            item = deepcopy(dict(raw_item))
            item["world_xyz"] = None
            item["depth_m"] = None
            item["grounding_valid"] = False
            item["grounding_error"] = None
            item["grounding_episode_steps_used"] = None
            item["grounding_observation_timestamp"] = None
            camera = item.get("camera", "fixed_camera")
            has_samples = "grounding_pixels" in item
            samples = item.pop("grounding_pixels", None)
            item["grounding_method"] = "mask_median" if has_samples else "centroid_pixel"
            item["grounding_sample_count"] = 0
            item["grounding_valid_count"] = 0
            try:
                if not isinstance(camera, str) or not camera.strip():
                    raise ValueError("segment item camera must be a non-empty string")
                pixel_x, pixel_y = self._centroid_pixel(item)
                item["camera"] = camera
                item["centroid_pixel"] = {"x": pixel_x, "y": pixel_y}
                if not self.capabilities.metric_depth:
                    raise PermissionError("perception binding does not authorize metric depth")
                if not self.capabilities.camera_calibration:
                    raise PermissionError(
                        "perception binding does not authorize camera calibration"
                    )
                if not is_robot_inspection_episode(self.episode):
                    raise RuntimeError("episode does not expose live metric depth")
                if not has_samples:
                    samples = [[pixel_x, pixel_y]]
                if not isinstance(samples, list) or len(samples) > 64:
                    raise ValueError("grounding_pixels must contain at most 64 mask pixels")
                pixels = []
                for sample in samples:
                    if (
                        not isinstance(sample, list)
                        or len(sample) != 2
                        or any(
                            isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in sample
                        )
                    ):
                        raise ValueError("grounding_pixels must contain non-negative integer x/y")
                    if tuple(sample) in pixels:
                        raise ValueError("grounding_pixels must be distinct")
                    pixels.append(tuple(sample))
                item["grounding_sample_count"] = len(pixels)
                points = []
                first_error = None
                for x, y in pixels:
                    try:
                        candidate = self.episode.back_project(camera=camera, pixel_x=x, pixel_y=y)
                    except Exception as exc:  # noqa: BLE001 - invalid depth samples are counted
                        if first_error is None:
                            first_error = exc
                        continue
                    if candidate.depth_m > 0 and all(
                        math.isfinite(v) for v in (*candidate.world_xyz, candidate.depth_m)
                    ):
                        points.append(candidate)
                item["grounding_valid_count"] = len(points)
                # Require multiple independent pixels for mask estimates. Tiny
                # masks with fewer than three valid samples remain explicitly ungrounded.
                required = 1 if item["grounding_method"] == "centroid_pixel" else 3
                if len(points) < required:
                    detail = "" if first_error is None else f"; {first_error}"
                    raise ValueError(
                        f"insufficient valid depth samples: {len(points)}/{required}{detail}"
                    )
                point = points[0]
                if any(
                    (p.steps_used, p.observation_timestamp)
                    != (point.steps_used, point.observation_timestamp)
                    for p in points
                ):
                    raise ValueError("observation changed during mask grounding")
                item.update(
                    {
                        "world_xyz": [median(p.world_xyz[i] for p in points) for i in range(3)],
                        "depth_m": median(p.depth_m for p in points),
                        "grounding_valid": True,
                        "grounding_error": None,
                        "grounding_episode_steps_used": point.steps_used,
                        "grounding_observation_timestamp": point.observation_timestamp,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - partial perception remains useful
                item["grounding_error"] = f"{type(exc).__name__}: {exc}"
            grounded.append(item)
        return grounded

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if request.tool_id not in (SEGMENT_SPEC.tool_id, DETECT_OBJECTS_SPEC.tool_id):
            raise ValueError(f"PerceptionTools cannot execute {request.tool_id!r}")
        try:
            raw_point = request.arguments.get("point")
            camera = request.arguments.get("camera", self.capabilities.default_camera)
            self.capabilities.validate_selection(point=raw_point, camera=camera)
            point = None if raw_point is None else tuple(raw_point)
            observation = self.episode.observe()
            source_steps = self.episode.status().episode_steps_used
            view = next((v for v in observation.rgb_views if v.name == camera), None)
            if camera != "fixed_camera" and view is None:
                raise ValueError(f"observation has no camera {camera!r}")
            provider_request = PerceptionRequest(
                operation=request.tool_id,
                observation=observation,
                query=request.arguments.get("query"),
                point=point,
                min_score=request.arguments.get("min_score", self.default_min_score),
                timeout_s=context.effective_timeout_s(),
                camera=camera,
            )
            with occurrence(
                "provider", input=provider_request.to_payload(), remote_model_evidence="unavailable"
            ):
                result = self.provider.inspect(provider_request)
            has_mask = any("grounding_pixels" in item for item in result.items)
            overlay_id = result.metadata.get("overlay_artifact_id")
            if camera != "fixed_camera" or has_mask or overlay_id is not None:
                if (
                    view is None
                    or result.metadata.get("camera") != camera
                    or (result.metadata.get("source_artifact_id") != view.artifact_ref.id)
                    or result.metadata.get("pixel_frame") != "planner_visible"
                ):
                    raise ValueError("perception did not acknowledge the selected camera frame")
                if any(item.get("camera") != camera for item in result.items):
                    raise ValueError("perception item camera differs from selected camera")
                current = self.episode.observe()
                if (
                    current != observation
                    or self.episode.status().episode_steps_used != source_steps
                ):
                    raise ValueError("observation changed during perception inference")
            artifacts = ()
            if overlay_id is not None:
                if not isinstance(overlay_id, str) or not re.fullmatch(r"[0-9a-f]{64}", overlay_id):
                    raise ValueError("overlay artifact must be a sha256 digest")
                artifacts = (ArtifactRef(id=overlay_id, hash=overlay_id, type="image/png"),)
        except Exception as exc:  # noqa: BLE001 - provider faults are episode data
            return runtime_failure(request, exc)
        items = (
            self._ground_segment_items(result.items)
            if request.tool_id == SEGMENT_SPEC.tool_id
            else [
                deepcopy({k: v for k, v in item.items() if k != "grounding_pixels"})
                for item in result.items
            ]
        )
        payload: dict[str, Any] = {
            "operation": request.tool_id,
            "query": request.arguments.get("query"),
            "items": items,
            "count": len(result.items),
            "source": {
                "observation": {
                    "episode_steps_used": source_steps,
                    "timestamp": observation.observation_timestamp or None,
                },
                "camera": (
                    None
                    if view is None
                    else {
                        "name": view.name,
                        "role": view.role.value,
                        "artifact_id": view.artifact_ref.id,
                        "stored_orientation": (
                            None if view.orientation is None else view.orientation.value
                        ),
                        "declared_stored_to_planner_transform": planner_image_transform(
                            view.orientation
                        ).value,
                        "provider_pixel_frame": result.metadata.get("pixel_frame"),
                        "provider_input_transform": result.metadata.get("input_transform"),
                        "frame": result.metadata.get("frame"),
                    }
                ),
                "provider": {
                    "name": result.provider,
                    "model": result.model,
                    "config_identity": self.provider_config_identity,
                    "reported_config_identity": result.metadata.get("config_identity"),
                    "identity_verified": False,
                    "declared_capabilities": self.capabilities.to_dict(),
                },
            },
        }
        if artifacts:
            payload["overlay"] = {
                "camera": camera,
                "source_artifact_id": view.artifact_ref.id,
                "artifact_id": artifacts[0].id,
            }
            payload["instances_omitted"] = result.metadata.get("instances_omitted", 0)
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(payload, sort_keys=True),
            artifacts=artifacts,
        )

    def close(self) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()


__all__ = [
    "DETECT_OBJECTS_SPEC",
    "PERCEPTION_TOOL_SOURCE",
    "PerceptionCapabilities",
    "PerceptionOperation",
    "PerceptionProvider",
    "PerceptionRequest",
    "PerceptionResult",
    "PerceptionTools",
    "perception_tool_spec",
    "SEGMENT_SPEC",
]
