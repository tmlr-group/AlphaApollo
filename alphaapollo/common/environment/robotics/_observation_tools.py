"""Bounded episode-local public snapshots, queried without touching the backend."""

import json
from collections import deque
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from alphaapollo.common.environment.model_content import MAX_MODEL_PROJECTED_CONTENT_CHARS
from alphaapollo.common.environment.robotics.projection import load_observation_image_blocks
from alphaapollo.common.execution.robotics import PublicRobotObservation
from alphaapollo.common.execution.robotics.history import Prefix
from alphaapollo.common.execution.tools.base import ToolRequest, ToolResponse
from alphaapollo.common.execution.tools.robotics._shared import ToolArgumentError, runtime_failure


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
        self._history: list[_Snapshot] = []
        self._prefix: Prefix | None = None
        self._start: int | None = None
        self._episode_id: str | None = None

    def record(
        self, observation: PublicRobotObservation, steps: int, request: ToolRequest | None = None
    ) -> int:
        if observation.history:
            if self._episode_id is not None and self._episode_id != observation.episode_id:
                raise ValueError("public history cannot cross an Agent episode")
            history = observation.history
            trusted = type(history) is Prefix and history.public
            retained = len(self._history)
            if self._start is not None and self._start != observation.exec_start_idx:
                raise ValueError("public history changed its execution start")
            if trusted and self._prefix is not None:
                if (
                    len(history) < retained
                    or history.prefix(retained).digest != self._prefix.digest
                ):
                    raise ValueError("public history changed an already observed frame")
            else:
                # Ordinary tuples can contain mutable ArtifactRefs. Never trust
                # a caller-supplied digest to bypass comparing their old frames.
                old = tuple(item.observation for item in self._history)
                if tuple(history[:retained]) != old:
                    raise ValueError("public history changed an already observed frame")
            self._history.extend(
                _Snapshot(
                    index,
                    max(0, index - observation.exec_start_idx),
                    history[index] if trusted else deepcopy(history[index]),
                    "conditioning" if index < observation.exec_start_idx else None,
                )
                for index in range(retained, len(history))
            )
            self._episode_id = observation.episode_id
            self._start = observation.exec_start_idx
            self._prefix = history if trusted else None
            return len(self._history) - 1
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

    def close(self) -> None:
        self._snapshots.clear()
        self._history.clear()
        self._prefix = None
        self._start = None
        self._episode_id = None

    def execute(self, request: ToolRequest) -> tuple[ToolResponse, tuple[Mapping[str, Any], ...]]:
        try:
            available = {item.id: item for item in (self._history or self._snapshots)}
            args = request.arguments
            inspecting = request.tool_id == "inspect_image"
            ids = [args["observation_id"]] if inspecting else args.get("observation_ids", [])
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
