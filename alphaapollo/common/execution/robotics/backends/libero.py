# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""LIBERO adapter for an RPent-compatible remote environment service."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef, require_json_value
from alphaapollo.common.execution.robotics.backends.remote import RobotRpcTransport
from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore

ImageEncoder = Callable[[Any], bytes]
Clock = Callable[[], str]

_IMAGE_ROLES = {
    "main_images": "fixed_camera",
    "wrist_images": "wrist_camera",
    "extra_view_images": "extra_camera",
}
_TASK_FIELDS = ("suite", "task", "seed")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _encode_png(image: Any) -> bytes:
    """Encode an RGB observation without importing robotics extras at module load."""

    try:
        import imageio.v2 as imageio
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "LIBERO image encoding requires the optional robotics dependencies"
        ) from exc
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"LIBERO RGB image must have HxWx3 shape, got {array.shape}")
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    return imageio.imwrite("<bytes>", array, extension=".png")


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


def _signal(value: Any, *, name: str) -> bool:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    elif hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_signal(item, name=name) for item in value)
    if not isinstance(value, (bool, int)):
        raise TypeError(f"LIBERO {name} must be bool-like")
    return bool(value)


def _task_metadata(task: RobotTask) -> dict[str, Any]:
    if task.benchmark.lower() != "libero":
        raise ValueError(f"LiberoBackend cannot reset benchmark {task.benchmark!r}")
    metadata = dict(task.backend_metadata)
    missing = [field for field in _TASK_FIELDS if field not in metadata]
    if missing:
        raise ValueError(f"LIBERO task metadata is missing {missing}")
    suite = metadata["suite"]
    if not isinstance(suite, str) or not suite.strip():
        raise ValueError("LIBERO suite must be a non-empty string")
    normalized: dict[str, Any] = {"suite": suite.strip()}
    for field in ("task", "seed"):
        value = metadata[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"LIBERO {field} must be an integer")
        if value < 0:
            raise ValueError(f"LIBERO {field} must be non-negative")
        normalized[field] = value
    if "max_episode_steps" in metadata:
        normalized["max_episode_steps"] = _positive_limit(
            metadata["max_episode_steps"], name="max_episode_steps"
        )
    return normalized


def _positive_limit(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"LIBERO {name} must be a positive integer")
    return value


class LiberoBackend:
    """Execute prepared LIBERO tasks using only environment-owned success signals."""

    def __init__(
        self,
        transport: RobotRpcTransport,
        *,
        artifact_store: ArtifactStore | None = None,
        image_encoder: ImageEncoder = _encode_png,
        clock: Clock = _utc_now,
        timeout_s: float | None = None,
    ) -> None:
        if not isinstance(transport, RobotRpcTransport):
            raise TypeError("transport must implement RobotRpcTransport")
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore")
        if not callable(image_encoder):
            raise TypeError("image_encoder must be callable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive when provided")
        self._transport = transport
        self._artifact_store = artifact_store
        self._image_encoder = image_encoder
        self._clock = clock
        self._timeout_s = None if timeout_s is None else float(timeout_s)
        self._task: RobotTask | None = None
        self._observation: RobotObservation | None = None
        self._environment_metadata: dict[str, Any] | None = None
        self._terminated = False
        self._truncated = False
        self._success: bool | None = None
        self._termination_reason: str | None = None
        self._steps_used = 0
        self._max_episode_steps: int | None = None
        self._closed = False

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def success(self) -> bool | None:
        return self._success

    @property
    def termination_reason(self) -> str | None:
        return self._termination_reason

    @property
    def steps_used(self) -> int:
        return self._steps_used

    def reset(self, task: RobotTask) -> RobotResetResult:
        self._require_open()
        if not isinstance(task, RobotTask):
            raise TypeError("task must be a RobotTask")
        expected = _task_metadata(task)
        actual = self._environment_meta()
        self._validate_environment(expected, actual)
        result = self._transport.call("env.reset", timeout_s=self._timeout_s)
        if isinstance(result, (str, bytes, bytearray)) or not isinstance(result, Sequence):
            raise TypeError("LIBERO env.reset must return (observation, info)")
        if len(result) != 2:
            raise ValueError("LIBERO env.reset must return (observation, info)")
        raw_observation, raw_info = result
        instruction = self._transport.call("env.get_task_language", timeout_s=self._timeout_s)
        self._validate_instruction(task, instruction)
        observation = self._convert_observation(raw_observation, task=task, env_meta=actual)

        self._task = task
        self._observation = observation
        self._environment_metadata = actual
        self._terminated = False
        self._truncated = False
        self._success = None
        self._termination_reason = None
        self._steps_used = 0
        configured_limit = expected.get("max_episode_steps", actual.get("max_episode_steps"))
        self._max_episode_steps = (
            None
            if configured_limit is None
            else _positive_limit(configured_limit, name="max_episode_steps")
        )
        return RobotResetResult(
            observation=observation,
            info={
                "environment": actual,
                "reset": self._info(raw_info, path="$.reset_info"),
            },
        )

    def observe(self) -> RobotObservation:
        self._require_active("observe")
        assert self._observation is not None
        return self._observation

    def execute(self, action: RobotAction) -> RobotTransition:
        self._require_active("execute")
        if not isinstance(action, RobotAction):
            raise TypeError("action must be a RobotAction")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot execute an action after the LIBERO episode is terminal")
        result = self._transport.call(
            "env.step",
            args=(self._action_values(action),),
            timeout_s=self._timeout_s,
        )
        if isinstance(result, (str, bytes, bytearray)) or not isinstance(result, Sequence):
            raise TypeError("LIBERO env.step must return five values")
        if len(result) != 5:
            raise ValueError("LIBERO env.step must return five values")
        raw_observation, reward, terminated, truncated, raw_info = result

        self._steps_used += 1
        self._terminated = self._terminated or _signal(terminated, name="terminated")
        self._truncated = self._truncated or _signal(truncated, name="truncated")
        if (
            not self._terminated
            and self._max_episode_steps is not None
            and self._steps_used >= self._max_episode_steps
        ):
            self._truncated = True
        if self._terminated:
            self._success = True
            self._termination_reason = "task_success"
        elif self._truncated:
            self._success = False
            self._termination_reason = "time_limit"
        else:
            self._success = None
            self._termination_reason = None
        assert self._task is not None
        assert self._environment_metadata is not None
        self._observation = self._convert_observation(
            raw_observation,
            task=self._task,
            env_meta=self._environment_metadata,
        )
        return RobotTransition(
            observation=self._observation,
            steps_used=1,
            terminated=self._terminated,
            truncated=self._truncated,
            success=self._success,
            termination_reason=self._termination_reason,
            info={
                "reward": _json_value(reward, path="$.reward"),
                "environment": self._info(raw_info, path="$.info"),
            },
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._transport.close()

    def _environment_meta(self) -> dict[str, Any]:
        raw = self._transport.call("env.get_env_meta", timeout_s=self._timeout_s)
        if not isinstance(raw, Mapping):
            raise TypeError("LIBERO env.get_env_meta must return a mapping")
        return _json_value(dict(raw), path="$.environment_metadata")

    @staticmethod
    def _validate_environment(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> None:
        for field in _TASK_FIELDS:
            if actual.get(field) != expected[field]:
                raise ValueError(
                    "LIBERO environment metadata mismatch: "
                    f"expected {field}={expected[field]!r}, actual={actual.get(field)!r}"
                )
        if (
            "max_episode_steps" in expected
            and actual.get("max_episode_steps") != expected["max_episode_steps"]
        ):
            raise ValueError(
                "LIBERO environment metadata mismatch: expected "
                f"max_episode_steps={expected['max_episode_steps']!r}, "
                f"actual={actual.get('max_episode_steps')!r}"
            )

    @staticmethod
    def _validate_instruction(task: RobotTask, value: Any) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("LIBERO env.get_task_language must return a non-empty string")
        if value.strip() != task.instruction:
            raise ValueError(
                "LIBERO task language does not match the prepared instruction; "
                "refusing to run a different task"
            )

    def _convert_observation(
        self,
        raw: Any,
        *,
        task: RobotTask,
        env_meta: Mapping[str, Any],
    ) -> RobotObservation:
        if not isinstance(raw, Mapping):
            raise TypeError("LIBERO observation must be a mapping")
        if "states" not in raw:
            raise ValueError("LIBERO observation is missing states")
        artifact_refs: list[ArtifactRef] = []
        artifact_roles: dict[str, str] = {}
        for source, role in _IMAGE_ROLES.items():
            image = raw.get(source)
            if image is None or getattr(image, "size", None) == 0:
                continue
            if isinstance(image, Sequence) and not image:
                continue
            if self._artifact_store is None:
                raise RuntimeError(
                    f"LIBERO observation contains {source!r}, but no artifact_store was configured"
                )
            encoded = self._image_encoder(image)
            if not isinstance(encoded, bytes):
                raise TypeError("image_encoder must return bytes")
            artifact = self._artifact_store.put(
                encoded,
                type_="image/png",
                created_by="libero-backend",
            )
            ref = self._artifact_store.ref(artifact)
            artifact_refs.append(ref)
            artifact_roles[role] = ref.id
        metadata = {
            "backend": "libero",
            "task_id": task.task_id,
            "environment": dict(env_meta),
            "artifact_roles": artifact_roles,
        }
        description = self._task_description(raw.get("task_descriptions"))
        if description:
            metadata["task_description"] = description
        return RobotObservation(
            state={"states": _json_value(raw["states"], path="$.state.states")},
            artifact_refs=tuple(artifact_refs),
            timestamp=self._clock(),
            backend_metadata=metadata,
        )

    @staticmethod
    def _task_description(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
            if not value:
                return ""
            return str(value[0]).strip()
        return str(value).strip()

    @staticmethod
    def _info(value: Any, *, path: str) -> Any:
        if isinstance(value, Mapping):
            return _json_value(dict(value), path=path)
        return {"raw": _json_value(value, path=f"{path}.raw")}

    @staticmethod
    def _action_values(action: RobotAction) -> tuple[float, ...]:
        raw = action.arguments.get("values")
        if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
            raise ValueError("LIBERO actions require a numeric arguments.values array")
        values: list[float] = []
        for index, value in enumerate(raw):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"LIBERO action value {index} must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"LIBERO action value {index} must be finite")
            values.append(number)
        if not values:
            raise ValueError("LIBERO action values must not be empty")
        return tuple(values)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("LIBERO backend is closed")

    def _require_active(self, operation: str) -> None:
        self._require_open()
        if self._task is None:
            raise RuntimeError(f"reset must be called before {operation}")


__all__ = ["LiberoBackend"]
