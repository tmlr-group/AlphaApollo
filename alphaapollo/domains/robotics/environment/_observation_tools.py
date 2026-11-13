"""Bounded episode-local public snapshots, queried without touching the backend."""

import json
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from alphacore.media import MAX_MODEL_PROJECTED_CONTENT_CHARS

from alphaapollo.domains.robotics.environment.projection import load_observation_image_blocks
from alphaapollo.domains.robotics.runtime import PublicRobotObservation
from alphaapollo.domains.robotics.tools._shared import ToolArgumentError, runtime_failure
from alphaapollo.tool_execution.tools.base import ToolRequest, ToolResponse


@dataclass(frozen=True)
class _Snapshot:
    id: int
    steps: int
    observation: PublicRobotObservation
    tool: str | None


class ObservationTools:
    """Keep immutable artifact references, not decoded images or backend state."""

    def __init__(self, load_artifact: Callable[[Any], bytes] | None) -> None:
        self._load_artifact = load_artifact
        self._snapshots: deque[_Snapshot] = deque(maxlen=32)
        self._next_id = 0

    def record(
        self, observation: PublicRobotObservation, steps: int, request: ToolRequest | None = None
    ) -> int:
        # Read-only tools, rejected calls and planner prose cannot evict action history.
        if not self._snapshots or self._snapshots[-1].steps != steps:
            self._snapshots.append(
                _Snapshot(
                    self._next_id,
                    steps,
                    observation,
                    request.tool_id if request else None,
                )
            )
            self._next_id += 1
        return self._snapshots[-1].id

    def action_views(self, observation, request, response, steps):
        """Attach comparable fixed views and the acting wrist after a single-arm action."""
        if not self._snapshots or self._snapshots[-1].steps == steps:
            return None
        if request.tool_id not in {
            "vla_act",
            "control_arm",
            "execute_grasp",
            "move_to",
            "set_gripper",
            "rotate_wrist",
            "retreat",
        }:
            return None
        arm = request.arguments.get("arm")
        if request.tool_id == "execute_grasp":
            arm = json.loads(response.stdout).get("arm")
        if request.tool_id == "control_arm" and len(request.arguments.get("targets", {})) == 1:
            arm = next(iter(request.arguments["targets"]))
        if arm not in ("left", "right") and request.tool_id not in {"control_arm", "vla_act"}:
            return None
        previous = self._snapshots[-1]
        after_cameras = {"fixed_camera"}
        if arm in ("left", "right"):
            after_cameras.add(f"{arm}_wrist_camera")
        else:
            after_cameras.update(v.name for v in observation.rgb_views if "wrist" in v.name)
        result = []
        for label, frame, names in (
            (f"BEFORE step {previous.steps}", previous.observation, {"fixed_camera"}),
            (f"AFTER step {steps}", observation, after_cameras),
        ):
            views = tuple(v for v in frame.rgb_views if v.name in names)
            if len(views) != len(names):
                return None
            result.append({"type": "text", "text": label})
            try:
                blocks = load_observation_image_blocks(
                    replace(frame, rgb_views=views), self._load_artifact, compact_action_view=True
                )
            except (OSError, KeyError, ValueError):
                if frame is previous.observation:
                    return None
                raise
            result.extend(blocks)
        if len(json.dumps(result)) > MAX_MODEL_PROJECTED_CONTENT_CHARS:
            return None
        return tuple(result)

    def live_request(self, request: ToolRequest) -> ToolRequest:
        args = request.arguments
        if not self._snapshots or args["observation_id"] != self._snapshots[-1].id:
            raise ToolArgumentError("live inspection requires the current observation_id")
        operation = args["operation"]
        field = "pixel" if operation == "back_project" else "query"
        if set(args) != {"operation", "observation_id", "camera", field}:
            raise ToolArgumentError(f"{operation} requires camera and {field} on the full view")
        if args["camera"] not in {view.name for view in self._snapshots[-1].observation.rgb_views}:
            raise ToolArgumentError("camera is absent from this observation")
        return ToolRequest(
            call_id=request.call_id,
            tool_id=operation,
            arguments={"camera": args["camera"], field: args[field]},
        )

    def close(self) -> None:
        self._snapshots.clear()

    def execute(self, request: ToolRequest) -> tuple[ToolResponse, tuple[Mapping[str, Any], ...]]:
        try:
            available = {item.id: item for item in self._snapshots}
            args = request.arguments
            inspecting = request.tool_id == "inspect_image"
            ids = [args["observation_id"]] if inspecting else args.get("observation_ids", [])
            if inspecting and "compare_to" in args:
                earlier = args["compare_to"]
                if type(earlier) is not int or earlier >= ids[0]:
                    raise ToolArgumentError("compare_to must be an earlier observation ID")
                ids.insert(0, earlier)
            if "observation_ids" in args and not ids:
                raise ToolArgumentError("observation_ids must contain 1..4 IDs")
            if (
                not isinstance(ids, list)
                or len(ids) > 4
                or any(type(id_) is not int or id_ not in available for id_ in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ToolArgumentError(
                    f"request 1..4 unique retained IDs; available: {list(available)}"
                )
            camera = args.get("camera")
            if ids and (not isinstance(camera, str) or not camera):
                raise ToolArgumentError("camera is required when requesting images")
            if not ids and camera is not None:
                raise ToolArgumentError("camera requires observation_ids")
            frames = []
            blocks: list[Mapping[str, Any]] = []
            for id_ in ids:
                item = available[id_]
                views = tuple(view for view in item.observation.rgb_views if view.name == camera)
                if len(views) != 1:
                    raise ToolArgumentError(
                        f"unknown camera {camera!r} for observation {id_}; available: "
                        f"{[v.name for v in item.observation.rgb_views]}"
                    )
                frames.append(
                    {
                        "observation_id": id_,
                        "episode_steps_used": item.steps,
                        "preceding_tool": item.tool,
                    }
                )
                blocks.append(
                    {
                        "type": "text",
                        "text": (
                            f"OBSERVATION {id_}, episode step {item.steps}, "
                            f"after {item.tool or 'reset'}"
                        ),
                    }
                )
                blocks.extend(
                    load_observation_image_blocks(
                        replace(item.observation, rgb_views=views),
                        self._load_artifact,
                        bbox=args.get("bbox") if inspecting else None,
                    )
                )
                if len(json.dumps(blocks)) > MAX_MODEL_PROJECTED_CONTENT_CHARS:
                    raise ToolArgumentError(
                        "requested images exceed the message size limit; request fewer frames"
                    )
            payload = {"available_ids": list(available), "frames": frames}
            if ids:
                payload["camera"] = camera
            if inspecting and "bbox" in args:
                payload["bbox"] = args["bbox"]
            response = ToolResponse(
                call_id=request.call_id, tool_id=request.tool_id, stdout=json.dumps(payload)
            )
            return response, tuple(blocks)
        except Exception as exc:
            return runtime_failure(request, exc), ()
