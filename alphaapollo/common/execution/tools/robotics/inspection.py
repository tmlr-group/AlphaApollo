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
from dataclasses import dataclass
from typing import Any

from alphaapollo.common.execution.robotics import (
    RobotEpisode,
    is_robot_episode,
    is_robot_inspection_episode,
)
from alphaapollo.common.execution.robotics.evidence import record_handler
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.robotics._shared import (
    ToolArgumentError,
    object_schema,
    public_proprioception_payload,
    runtime_failure,
    thaw_json,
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

BACK_PROJECT_SPEC = ToolSpec(
    tool_id="back_project",
    description=(
        "Convert one pixel from the current camera image into a verified "
        "world-frame XYZ point using the backend's live metric depth and "
        "calibration. Read-only. Pixel coordinates use image x (column) and "
        "y (row); use the centroid_pixel returned by segment."
    ),
    parameters=object_schema(
        {
            "camera": {
                "type": "string",
                "description": "Camera role (default: fixed_camera).",
            },
            "pixel": object_schema(
                {
                    "x": {"type": "integer", "minimum": 0},
                    "y": {"type": "integer", "minimum": 0},
                },
                required=("x", "y"),
            ),
        },
        required=("pixel",),
    ),
    source=INSPECTION_TOOL_SOURCE,
)


@dataclass
class InspectionTools:
    episode: RobotEpisode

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
                payload = self.episode.back_project(
                    camera=selected,
                    pixel_x=int(pixel["x"]),
                    pixel_y=int(pixel["y"]),
                ).to_dict()
                payload["camera"] = selected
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
    "VIEW_CAMERA_META_SPEC",
    "VIEW_ENV_STATE_SPEC",
]
