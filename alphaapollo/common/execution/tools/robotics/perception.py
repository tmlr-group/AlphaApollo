# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Provider-neutral perception contracts and semantic tool handlers."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    RobotEpisode,
    is_robot_episode,
    is_robot_inspection_episode,
)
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
)

PERCEPTION_TOOL_SOURCE = "AlphaApollo robotics semantic perception tools"


_MIN_SCORE = {
    "type": "number",
    "minimum": 0.0,
    "maximum": 1.0,
    "description": "Minimum provider confidence included in the result.",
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
        "poorly. Use detect_objects instead when you cannot name the object. Check that the top "
        "instance is plausible before acting on it; it tells you where something is, not whether "
        "the task is done."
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
        },
        required=("query",),
    ),
    source=PERCEPTION_TOOL_SOURCE,
)

DETECT_OBJECTS_SPEC = ToolSpec(
    tool_id="detect_objects",
    description=(
        "List the object instances visible in the current camera frame; read-only, never moves the "
        "robot and does not change what the policy does. Returns per-instance label, score and "
        "pixel bounding box in pixel units of that camera's image, not normalized, optionally "
        "filtered by a short visual query -- attributes plus a spatial relation, not "
        "dataset-internal names. Use it when you cannot name the thing you need or want an "
        "inventory of what is in view; use segment instead to locate one object you can already "
        "name. Like segment, it says where things are and nothing about task completion."
    ),
    parameters=object_schema(
        {
            "query": {
                "type": "string",
                "description": "Optional semantic filter for returned objects.",
            },
            "min_score": _MIN_SCORE,
        }
    ),
    source=PERCEPTION_TOOL_SOURCE,
)

PerceptionOperation = Literal["segment", "detect_objects"]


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

    def __post_init__(self) -> None:
        if self.operation not in ("segment", "detect_objects"):
            raise ValueError("unsupported perception operation")
        if not isinstance(self.observation, PublicRobotObservation):
            raise TypeError("observation must be a PublicRobotObservation")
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

    def __post_init__(self) -> None:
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
            camera = item.get("camera", "fixed_camera")
            try:
                if not isinstance(camera, str) or not camera.strip():
                    raise ValueError("segment item camera must be a non-empty string")
                pixel_x, pixel_y = self._centroid_pixel(item)
                item["camera"] = camera
                item["centroid_pixel"] = {"x": pixel_x, "y": pixel_y}
                if not is_robot_inspection_episode(self.episode):
                    raise RuntimeError("episode does not expose live metric depth")
                point = self.episode.back_project(
                    camera=camera,
                    pixel_x=pixel_x,
                    pixel_y=pixel_y,
                )
                item.update(
                    {
                        "world_xyz": list(point.world_xyz),
                        "depth_m": point.depth_m,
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

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if request.tool_id not in (SEGMENT_SPEC.tool_id, DETECT_OBJECTS_SPEC.tool_id):
            raise ValueError(f"PerceptionTools cannot execute {request.tool_id!r}")
        raw_point = request.arguments.get("point")
        point = None if raw_point is None else tuple(raw_point)
        try:
            observation = self.episode.observe()
            result = self.provider.inspect(
                PerceptionRequest(
                    operation=request.tool_id,
                    observation=observation,
                    query=request.arguments.get("query"),
                    point=point,
                    min_score=request.arguments.get("min_score", self.default_min_score),
                    timeout_s=context.effective_timeout_s(),
                )
            )
        except Exception as exc:  # noqa: BLE001 - provider faults are episode data
            return runtime_failure(request, exc)
        items = (
            self._ground_segment_items(result.items)
            if request.tool_id == SEGMENT_SPEC.tool_id
            else [deepcopy(dict(item)) for item in result.items]
        )
        payload: dict[str, Any] = {
            "operation": request.tool_id,
            "query": request.arguments.get("query"),
            "items": items,
            "count": len(result.items),
        }
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(payload, sort_keys=True),
        )

    def close(self) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()


__all__ = [
    "DETECT_OBJECTS_SPEC",
    "PERCEPTION_TOOL_SOURCE",
    "PerceptionOperation",
    "PerceptionProvider",
    "PerceptionRequest",
    "PerceptionResult",
    "PerceptionTools",
    "SEGMENT_SPEC",
]
