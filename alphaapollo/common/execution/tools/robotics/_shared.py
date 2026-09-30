# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Helpers shared by the robotics semantic tool modules.

These existed as per-module copies until review caught them drifting;
downstream slices copy whatever is here, so there is exactly one version.
"""

from __future__ import annotations

import json
import traceback
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from alphaapollo.common.artifacts.schemas import require_json_value
from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    PublicRobotProprioception,
    RobotObservation,
)
from alphaapollo.common.execution.tools.base import ToolRequest, ToolResponse

_EXECUTION_COUNTER_KEYS = (
    "actions_executed",
    "simulator_steps_executed",
    "episode_steps_used",
)

__all__ = [
    "ToolArgumentError",
    "json_mapping",
    "object_schema",
    "public_observation_payload",
    "public_proprioception_payload",
    "proprio_value",
    "proprio_view",
    "runtime_failure",
    "thaw_json",
]


class ToolArgumentError(ValueError):
    """The Agent-supplied arguments were rejected by the tool itself.

    Catalog schema validation happens before execution, but some argument
    checks (value ranges, camera names) only the handler can perform. Raising
    this type is the explicit marker that selects RPent's ``bad arguments``
    envelope; any other exception — including a ``TypeError`` raised inside a
    provider or backend — is a runtime fault and keeps its traceback.
    """


def public_observation_payload(observation: PublicRobotObservation) -> dict[str, Any]:
    """Serialize only the public semantic-provider contract.

    Image handles are consumed by the provider-side artifact resolver. The
    resolver applies each stored view's declared orientation so the actual
    model and all provider pixel results use the planner-visible frame. The
    model receives decoded RGB arrays, never this transport record.
    """

    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    return {
        "rgb_views": [
            {
                "name": view.name,
                "role": view.role.value,
                "orientation": view.orientation.value if view.orientation is not None else None,
                "image_handle": {
                    "artifact_id": view.artifact_ref.id,
                    "media_type": view.artifact_ref.type,
                },
            }
            for view in observation.rgb_views
        ],
        "proprioception": public_proprioception_payload(observation.proprioception),
        **(
            {
                "arms": {
                    name: {
                        "joint_positions_rad": list(arm.joint_positions_rad),
                        "end_effector_position_m": list(arm.end_effector_position_m),
                        "end_effector_quaternion_xyzw": list(arm.end_effector_quaternion_xyzw),
                        "end_effector_frame": arm.end_effector_frame,
                        "gripper_opening": arm.gripper_opening,
                    }
                    for name, arm in observation.arms.items()
                }
            }
            if observation.arms
            else {}
        ),
    }


def public_proprioception_payload(
    proprioception: PublicRobotProprioception | None,
) -> dict[str, Any] | None:
    """Serialize the selected public proprioception without Backend field names."""

    if proprioception is None:
        return None
    if not isinstance(proprioception, PublicRobotProprioception):
        raise TypeError("proprioception must be PublicRobotProprioception or None")
    payload = {
        name: list(value)
        for name in (
            "joint_positions_rad",
            "gripper_joint_positions_m",
            "end_effector_position_m",
            "end_effector_quaternion_xyzw",
            "base_position_m",
            "base_quaternion_xyzw",
            "torso_joint_positions_m",
            "torso_joint_limits_m",
            "end_effector_position_in_base_m",
            "end_effector_quaternion_in_base_xyzw",
        )
        if (value := getattr(proprioception, name)) is not None
    }
    payload["end_effector_frame"] = proprioception.end_effector_frame
    return payload


def object_schema(
    properties: dict[str, dict[str, Any]],
    *,
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Closed-object parameter schema: unknown arguments are rejected."""

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    return schema


def runtime_failure(
    request: ToolRequest,
    exc: Exception,
    *,
    executed: Mapping[str, Any] | None = None,
    progress_uncertain: bool = False,
) -> ToolResponse:
    """Convert a provider or backend fault into a failed, recoverable tool result.

    A flaky provider service or a refused robot action is episode data the
    planner must see and react to within the same episode (#252 demonstration
    point 4), not an environment-internal error that kills the episode.  The
    payload deliberately follows RPent's debugging contract: argument failures
    echo the rejected public tool arguments, while execution failures include
    the exception message and traceback.  Backend observations and provider
    responses are never attached here.

    ``executed`` carries exact partial-execution counters only while the tool can
    still validate its Backend snapshot. ``progress_uncertain`` is the
    fail-closed alternative for an in-flight action whose response was lost or
    any other failure that made the snapshot unusable; exact execution counters
    must be omitted in that case.
    """

    if isinstance(exc, ToolArgumentError):
        payload = {
            "error": f"bad arguments for {request.tool_id}: {exc}",
            "got": deepcopy(request.arguments),
        }
    else:
        payload = {
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    if executed:
        payload.update(deepcopy(dict(executed)))
    if progress_uncertain:
        for key in _EXECUTION_COUNTER_KEYS:
            payload.pop(key, None)
        payload["progress_uncertain"] = True
    return ToolResponse(
        call_id=request.call_id,
        tool_id=request.tool_id,
        stdout=json.dumps(payload, sort_keys=True),
        stderr="",
        exit_code=1,
    )


def json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = deepcopy(dict(value))
    require_json_value(copied, path=path)
    return copied


def thaw_json(value: Any) -> Any:
    """Deep-convert frozen record values (MappingProxyType/tuple) to plain JSON.

    Frozen records nest ``MappingProxyType``, which neither ``deepcopy`` nor
    ``json.dumps`` accepts; tool payloads must thaw before serializing.
    """

    if isinstance(value, Mapping):
        return {str(key): thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json(item) for item in value]
    return value


def proprio_view(observation: RobotObservation) -> dict[str, Any]:
    """Return the proprioceptive mapping from a nested or flat observation state.

    Backends either nest robot state under ``state.proprio`` or publish it
    flat; every consumer (inspection and primitives alike) must resolve both
    shapes the same way, or one tool reports a backend the other rejects.
    """

    state = observation.state
    if isinstance(state, Mapping):
        proprio = state.get("proprio")
        if isinstance(proprio, Mapping):
            return dict(proprio)
        return {
            str(key): value
            for key, value in state.items()
            if any(marker in str(key) for marker in ("eef", "gripper", "joint", "base"))
        }
    return {}


def proprio_value(proprio: Mapping[str, Any], key: str) -> Any:
    """Look up one proprioception field, tolerating an unprefixed key name."""

    if key in proprio:
        return proprio[key]
    prefix = "robot0_"
    if key.startswith(prefix):
        return proprio.get(key[len(prefix) :])
    return None
