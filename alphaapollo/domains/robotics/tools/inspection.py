# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Read-only robot state, camera, and geometry inspection tools.

These tools inspect the backend's current observation and never produce robot
actions, mirroring the perception tools' read-only contract. Camera metadata
comes from the observation's environment metadata, where the in-process
backends publish best-effort intrinsics/extrinsics per camera role.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.runtime import (
    RobotEpisode,
    is_robot_episode,
    is_robot_inspection_episode,
)
from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.tools._shared import (
    ToolArgumentError,
    object_schema,
    public_proprioception_payload,
    runtime_failure,
    thaw_json,
)
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)

INSPECTION_TOOL_SOURCE = "AlphaApollo robotics inspection tools"


VIEW_ENV_STATE_SPEC = ToolSpec(
    tool_id="view_env_state",
    description=(
        "Read the robot's own state without acting: end-effector position and orientation, gripper "
        "opening, joint angles, and episode_steps_used. Read-only, costs a turn and no simulator "
        "steps, and does not change what the policy does. It returns no images and no object "
        "positions, and every tool result is already followed by fresh camera images, so use it "
        "only for what the images cannot settle, such as whether the gripper is open or closed or "
        "exactly where the hand is; it says nothing about task completion."
    ),
    parameters=object_schema({}),
    source=INSPECTION_TOOL_SOURCE,
)

VIEW_CAMERA_META_SPEC = ToolSpec(
    tool_id="view_camera_meta",
    description=(
        "Read the calibrated camera metadata (intrinsics, extrinsics, "
        "resolution) per camera role. Read-only; use it for pixel-to-geometry "
        "reasoning alongside segment results."
    ),
    parameters=object_schema(
        {
            "camera": {
                "type": "string",
                "description": "Optional camera role to select; omit for all cameras.",
            },
        }
    ),
    source=INSPECTION_TOOL_SOURCE,
)

_PIXEL = object_schema(
    {axis: {"type": "integer", "minimum": 0} for axis in ("x", "y")},
    required=("x", "y"),
)


TRIANGULATE_SPEC = ToolSpec(
    tool_id="triangulate",
    description=(
        "Locate the same visible point marked in two or three current upright RoboDojo RGB "
        "views. Pixel x is the column and y the row in the full image. Returns world XYZ "
        "in metres and reprojection errors in mark order. Use the current native step. "
        "Requires calibrated views, parallax of at least one degree and errors at most "
        "three pixels. Read-only, one turn, zero native steps."
    ),
    parameters=object_schema(
        {
            "episode_steps_used": {"type": "integer", "minimum": 0},
            "marks": {
                "type": "array",
                "minItems": 2,
                "maxItems": 3,
                "items": object_schema(
                    {"camera": {"type": "string"}, "pixel": _PIXEL},
                    required=("camera", "pixel"),
                ),
            },
        },
        required=("episode_steps_used", "marks"),
    ),
    source=INSPECTION_TOOL_SOURCE,
)


BACK_PROJECT_SPEC = ToolSpec(
    tool_id="back_project",
    description=(
        "Measure the visible surface at one pixel in the current camera image. Returns a "
        "world-frame XYZ point using the backend's live metric depth and "
        "calibration. Read-only. Pixel coordinates use image x (column) and "
        "y (row) of the full upright image. Returns a fresh target_ref for move_to plus "
        "XYZ offsets. Set offset_m to calculate a proposed target point without motion. "
        "One tool turn, zero native steps. A surface sample does not establish object "
        "centre or grasp pose."
    ),
    parameters=object_schema(
        {
            "camera": {
                "type": "string",
                "description": "Camera role (default: fixed_camera).",
            },
            "pixel": _PIXEL,
            "offset_m": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": "World XYZ offset from the measured surface, in metres.",
            },
            "second_pixel": {
                **_PIXEL,
                "description": (
                    "Optional second visible surface in the same image. Measure span, "
                    "midpoint and direction from the first sample to the second in world "
                    "metres."
                ),
            },
        },
        required=("pixel",),
    ),
    source=INSPECTION_TOOL_SOURCE,
)


LOCATE_OBJECTS_SPEC = ToolSpec(
    tool_id="locate_objects",
    description=(
        "Measure every surface that stands above the table in the current camera image, from "
        "live metric depth and calibration. Use when you need positions or sizes before a "
        "manual action. Read-only: one tool turn, zero simulator steps. Returns the table "
        "height and a list of regions, each with id, centre pixel [x, y] and bbox "
        "[left, top, right, bottom] in the full upright image, centre_xyz in world metres "
        "(z is the region's top), size_m [length, width, height] and, for elongated regions, "
        "long_axis_yaw_deg: the direction of the longest horizontal extent, counter-clockwise "
        "from world +x (towards the right arm's side) seen from above, with 90 pointing away "
        "from the arms' bases; an axis has no head, so 0 and 180 are the same. A turn of the "
        "object changes it by the same angle. Anything raised at least 3 mm is a region, including thin pads "
        "and mats; marks flush with the table are not, so measure those with back_project. "
        "Regions are measured shapes, not recognised objects: match them to what "
        "you see by pixel position. Touching or stacked things merge into one region and "
        "a container and its contents are one region; when something clearly higher "
        "rests on a low flat region (an object on a pad or mat), the region also lists it "
        "under on_top with its own centre_xyz, size and offset_from_region_centre_m, so "
        "you can check how centred it is. Anything hidden by an arm is missing. Regions that "
        "are the robot's own fixed parts (its two arm bases and the front panel between "
        "them) are marked robot_part: they are not objects. Ids are valid only for this "
        "observation."
    ),
    parameters=object_schema(
        {
            "camera": {
                "type": "string",
                "description": "Camera role (default: fixed_camera).",
            },
        }
    ),
    source=INSPECTION_TOOL_SOURCE,
)


# Parts of the bimanual X5 robot that the fixed camera measures as raised regions in
# every scene: (centre xy, size [length, width, height]) of the two arm bases and of
# the front panel between them, as measured in T1, T3, T5 and T6.
_X5_ROBOT_PARTS = (
    ((-0.273, -0.441), (0.083, 0.052, 0.118)),
    ((0.272, -0.441), (0.083, 0.052, 0.118)),
    ((0.0, -0.463), (0.289, 0.074, 0.027)),
)
_ROBOT_PART_RADIUS_M = 0.03


def _robot_part(region: dict[str, Any]) -> bool:
    """Whether a measured region is one of the robot's own fixed parts (by place and size)."""

    x, y = (float(v) for v in region["centre_xyz"][:2])
    size = (float(region["length_m"]), float(region["width_m"]), float(region["height_m"]))
    return any(
        math.hypot(x - px, y - py) <= _ROBOT_PART_RADIUS_M
        and abs(size[0] - known[0]) <= 0.3 * known[0]
        and abs(size[2] - known[2]) <= 0.02
        for (px, py), known in _X5_ROBOT_PARTS
    )


def _region_payload(region: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": region["id"],
        "pixel": region["pixel"],
        "bbox": region["bbox"],
        "centre_xyz": [round(float(v), 3) for v in region["centre_xyz"]],
        "size_m": [round(float(region[k]), 3) for k in ("length_m", "width_m", "height_m")],
        # A long axis is only meaningful for an elongated footprint.
        **(
            {"long_axis_yaw_deg": round(math.degrees(float(region["long_axis_yaw_rad"])), 0)}
            if region["length_m"] >= 1.2 * max(region["width_m"], 1e-6)
            else {}
        ),
        **(
            {"on_top": [_resting_payload(item) for item in region["on_top"]]}
            if region.get("on_top")
            else {}
        ),
        **({"touches_image_edge": True} if region.get("touches_image_edge") else {}),
        **({"robot_part": True} if _robot_part(region) else {}),
    }


def _resting_payload(item: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "centre_xyz": [round(float(v), 3) for v in item["centre_xyz"]],
        "offset_from_region_centre_m": [round(float(v), 3) for v in item["offset_xy_m"]],
        "size_m": [
            round(float(item[k]), 3) for k in ("length_m", "width_m", "height_above_support_m")
        ],
    }
    if item["length_m"] >= 1.2 * max(item["width_m"], 1e-6):
        payload["long_axis_yaw_deg"] = round(math.degrees(float(item["long_axis_yaw_rad"])), 0)
    return payload


@dataclass
class InspectionTools:
    episode: RobotEpisode
    # Camera -> (episode step, region ids) of the last locate_objects result shown to
    # the planner, shared with pick_place so it honours only ids it handed out.
    published_maps: dict[str, tuple[int, frozenset]] | None = None

    def __post_init__(self) -> None:
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        del context
        if request.tool_id not in (
            VIEW_ENV_STATE_SPEC.tool_id,
            VIEW_CAMERA_META_SPEC.tool_id,
            BACK_PROJECT_SPEC.tool_id,
            LOCATE_OBJECTS_SPEC.tool_id,
            TRIANGULATE_SPEC.tool_id,
        ):
            raise ValueError(f"InspectionTools cannot execute {request.tool_id!r}")
        try:
            if request.tool_id == VIEW_ENV_STATE_SPEC.tool_id:
                public_observation = self.episode.observe()
                status = self.episode.status()
                payload: dict[str, Any] = {
                    "proprio": public_proprioception_payload(public_observation.proprioception)
                    or {},
                    "episode_steps_used": status.episode_steps_used,
                    "terminated": status.terminated,
                    "truncated": status.truncated,
                    "success": status.success,
                    "termination_reason": status.termination_reason,
                }
            elif request.tool_id == LOCATE_OBJECTS_SPEC.tool_id:
                measure = getattr(self.episode, "surface_objects", None)
                if not callable(measure):
                    raise RuntimeError("this episode does not expose a metric surface map")
                selected = request.arguments.get("camera", "fixed_camera")
                measured = measure(camera=selected)
                payload = {
                    "camera": selected,
                    "episode_steps_used": measured["episode_steps_used"],
                    "table_z_m": round(float(measured["support_plane_z_m"]), 3),
                    "image_size": measured["image_size"],
                    "regions": [_region_payload(region) for region in measured["regions"]],
                }
                if self.published_maps is not None:
                    self.published_maps[selected] = (
                        int(measured["episode_steps_used"]),
                        frozenset(region["id"] for region in measured["regions"]),
                    )
            elif request.tool_id == TRIANGULATE_SPEC.tool_id:
                from alphaapollo.domains.robotics.tools.triangulation import triangulate_pixels

                step = self.episode.status().episode_steps_used
                if request.arguments["episode_steps_used"] != step:
                    raise ToolArgumentError("marks must refer to the current episode step")
                observation = self.episode.observe()
                payload = triangulate_pixels(
                    self.episode.camera_metadata(), request.arguments["marks"]
                )
                if (
                    self.episode.status().episode_steps_used != step
                    or self.episode.observe().observation_timestamp
                    != observation.observation_timestamp
                ):
                    raise ToolArgumentError("observation changed during triangulation")
                payload["episode_steps_used"] = step
            elif request.tool_id == VIEW_CAMERA_META_SPEC.tool_id:
                if not is_robot_inspection_episode(self.episode):
                    raise RuntimeError("this episode does not publish camera metadata")
                cameras = thaw_json(self.episode.camera_metadata())
                if not cameras:
                    raise RuntimeError(
                        "this backend does not publish camera metadata for the current scene"
                    )
                # The episode adapter already keys calibration by public
                # camera names; Backend-owned keys never reach this layer.
                selected = request.arguments.get("camera")
                if selected is not None:
                    if selected not in cameras:
                        raise ToolArgumentError(
                            f"unknown camera {selected!r}; available: {sorted(cameras)}"
                        )
                    cameras = {selected: cameras[selected]}
                payload = {"cameras": cameras}
            else:
                if not is_robot_inspection_episode(self.episode):
                    raise RuntimeError(
                        "this episode does not expose live metric depth for back_project"
                    )
                selected = request.arguments.get("camera", "fixed_camera")
                names = self.episode.camera_names()
                # An empty name set means the episode publishes no cameras at
                # all; let back_project surface the capability error instead
                # of blaming the camera argument.
                if names and selected not in names:
                    raise ToolArgumentError(
                        f"unknown camera {selected!r}; available: {sorted(names)}"
                    )
                pixel = request.arguments["pixel"]
                first = self.episode.back_project(
                    camera=selected,
                    pixel_x=int(pixel["x"]),
                    pixel_y=int(pixel["y"]),
                )
                payload = first.to_dict()
                payload["camera"] = selected
                payload["target_ref"] = {
                    key: payload[key] for key in ("camera", "pixel", "episode_steps_used")
                }
                if "offset_m" in request.arguments:
                    payload["offset_target_world_xyz"] = [
                        a + b
                        for a, b in zip(first.world_xyz, request.arguments["offset_m"], strict=True)
                    ]
                if "second_pixel" in request.arguments:
                    other = request.arguments["second_pixel"]
                    second = self.episode.back_project(
                        camera=selected, pixel_x=other["x"], pixel_y=other["y"]
                    )
                    if (second.steps_used, second.observation_timestamp) != (
                        first.steps_used,
                        first.observation_timestamp,
                    ):
                        raise ToolArgumentError("observation changed between surface samples")
                    pairs = list(zip(first.world_xyz, second.world_xyz, strict=True))
                    delta = [b - a for a, b in pairs]
                    span = math.hypot(*delta)
                    payload["surface_pair"] = {
                        "second_pixel": {"x": second.pixel_x, "y": second.pixel_y},
                        "second_world_xyz": list(second.world_xyz),
                        "midpoint_world_xyz": [(a + b) / 2 for a, b in pairs],
                        "span_m": span,
                        "unit_direction_world": [v / span for v in delta] if span else None,
                    }
            stdout = json.dumps(payload, sort_keys=True)
        except Exception as exc:  # noqa: BLE001 - inspection faults are episode data
            return runtime_failure(request, exc)
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
        )

    def close(self) -> None:
        """Nothing owned: ``RobotEnvironment`` owns backend cleanup."""


__all__ = [
    "BACK_PROJECT_SPEC",
    "INSPECTION_TOOL_SOURCE",
    "InspectionTools",
    "LOCATE_OBJECTS_SPEC",
    "TRIANGULATE_SPEC",
    "VIEW_CAMERA_META_SPEC",
    "VIEW_ENV_STATE_SPEC",
]
