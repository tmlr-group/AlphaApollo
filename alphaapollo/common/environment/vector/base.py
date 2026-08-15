# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Shared support for Common vector environment batches."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from alphaapollo.common.environment.base import (
    Env,
    EnvironmentTransition,
    EnvStepOutput,
)


def to_numpy(data: Any) -> np.ndarray:
    """Convert common scalar/array/tensor-like values without importing torch."""

    if isinstance(data, np.ndarray):
        return data
    if hasattr(data, "detach") and hasattr(data, "cpu") and hasattr(data, "numpy"):
        return data.detach().cpu().numpy()
    if isinstance(data, (int, float, bool, tuple, list)):
        return np.asarray(data)
    raise ValueError(f"unsupported array value: {type(data)!r}")


class VectorEnvironmentManagerBase:
    """Common presentation layer over a benchmark's vectorized resources."""

    def __init__(self, envs: Any, projection_f: Any, config: Any) -> None:
        self.envs = envs
        self.projection_f = projection_f
        self.config = config

    def close(self) -> None:
        self.envs.close()

    def success_evaluator(self, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        """Return reward-independent binary terminal task outcomes.

        Concrete environments must set ``info["won"]`` from task semantics, never
        from a shaped/scaled reward comparison such as ``reward > 0``.
        """

        total_infos = kwargs["total_infos"]
        total_batch_list = kwargs["total_batch_list"]
        success: defaultdict[str, list[float]] = defaultdict(list)
        for batch_idx in range(len(total_batch_list)):
            self._process_batch(batch_idx, total_batch_list, total_infos, success)
        if len(success["success_rate"]) != len(total_batch_list):
            raise RuntimeError(
                "one terminal success outcome is required per trajectory"
            )
        return {key: np.asarray(value) for key, value in success.items()}

    def _process_batch(
        self,
        batch_idx: int,
        total_batch_list: Sequence[Sequence[Mapping[str, Any]]],
        total_infos: Sequence[Sequence[Mapping[str, Any]]],
        success: defaultdict[str, list[float]],
    ) -> None:
        for index in reversed(range(len(total_batch_list[batch_idx]))):
            if total_batch_list[batch_idx][index]["active_masks"]:
                success["success_rate"].append(
                    float(total_infos[batch_idx][index]["won"])
                )
                return


_SENSITIVE_INFO_KEYS = {
    "answer",
    "answers",
    "ground_truth",
    "gold",
    "gold_answer",
    "reference_answer",
}


class VectorEnvironmentBatchAdapter(Env[str, str]):
    """Bridge a batch-of-one vector manager to the single-episode Env API.

    The manager remains the source of benchmark reward, validity, and termination
    semantics. This adapter only translates the batch-of-one representation into
    ``init/step/close``. Hidden evaluator labels are stripped from runtime metadata.
    """

    def __init__(
        self,
        manager: VectorEnvironmentManagerBase,
        *,
        reset_kwargs: Any = None,
    ) -> None:
        self._manager = manager
        self._reset_kwargs = reset_kwargs
        self._initialized = False
        self._closed = False

    def init(self, system: str, prompt: str) -> tuple[str, dict[str, Any]]:
        if not isinstance(system, str) or not isinstance(prompt, str):
            raise TypeError("system and prompt must be strings")
        if self._closed:
            raise RuntimeError("cannot initialize a closed benchmark environment")
        observations, infos = self._manager.reset(self._reset_kwargs)
        text = _single(observations.get("text"), "text observation")
        info = _single(infos, "reset metadata")
        self._initialized = True
        return str(text), _safe_metadata(info)

    def step(self, action: str) -> EnvStepOutput:
        if not self._initialized or self._closed:
            raise RuntimeError("benchmark environment must be initialized before step")
        observations, rewards, dones, infos = self._manager.step([action])
        text = _single(observations.get("text"), "text observation")
        reward = float(_single(rewards, "reward"))
        done = bool(_single(dones, "done"))
        info = _safe_metadata(_single(infos, "step metadata"))
        info["benchmark_reward"] = reward
        return {
            "observations": str(text),
            "reward": reward,
            "done": done,
            "metadata": info,
        }

    def close(self) -> None:
        if not self._closed:
            self._manager.close()
            self._closed = True


class _TextEnvironmentProjector:
    """Pass model text to the Environment, which owns action interpretation."""

    def project_response(self, response: Any) -> str:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be text")
        return content

    def continuation_messages(self, response: Any, transition: Any):
        return (
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": str(transition.observation)},
        )


class VectorRuntimeEnvironmentBatch:
    """Expose a Common vector manager to Reasoning's active-mask batch contract.

    The manager and its worker pool are owned by the training workflow and reused
    across rollout calls.  Consequently ``close`` only closes this per-call view;
    the workflow closes the manager after training.
    """

    def __init__(
        self, manager: VectorEnvironmentManagerBase, *, reset_kwargs: Any = None
    ) -> None:
        self._manager = manager
        self._reset_kwargs = reset_kwargs
        self._batch_size = 0
        self._last_observations: list[Any] = []
        self._projector = _TextEnvironmentProjector()

    def init(self, tasks: Sequence[Any]) -> list[Any]:
        observations, infos = self._manager.reset(kwargs=self._reset_kwargs)
        text = observations.get("text")
        if text is None:
            raise NotImplementedError(
                "vector Runtime batches currently support text observations"
            )
        if len(text) != len(tasks) or len(infos) != len(tasks):
            raise RuntimeError(
                "Environment reset cardinality does not match task batch"
            )
        anchors = observations.get("anchor")
        self._last_observations = list(anchors if anchors is not None else text)
        self._batch_size = len(tasks)
        return [
            (
                str(observation),
                {
                    **_safe_metadata(info),
                    "initial_observation": _json_safe(observation),
                },
            )
            for observation, info in zip(text, infos, strict=True)
        ]

    def projector(self, slot_index: int) -> _TextEnvironmentProjector:
        if slot_index < 0 or slot_index >= self._batch_size:
            raise RuntimeError(f"invalid Environment slot index {slot_index}")
        return self._projector

    def step(
        self,
        actions: Sequence[Any | None],
        active_mask: Sequence[bool],
    ) -> list[EnvironmentTransition | None]:
        if len(actions) != self._batch_size or len(active_mask) != self._batch_size:
            raise RuntimeError("Environment step cardinality mismatch")
        text_actions = [
            str(action) if active and action is not None else ""
            for action, active in zip(actions, active_mask, strict=True)
        ]
        observations, rewards, dones, infos = self._manager.step(text_actions)
        text = observations.get("text")
        anchors = observations.get("anchor")
        if text is None:
            raise NotImplementedError(
                "vector Runtime batches currently support text observations"
            )
        next_anchors = list(anchors if anchors is not None else text)
        transitions: list[EnvironmentTransition | None] = [None] * self._batch_size
        for index, active in enumerate(active_mask):
            if not active:
                continue
            info = _safe_metadata(infos[index])
            done = bool(np.asarray(dones[index]).item())
            info["anchor_obs"] = _json_safe(self._last_observations[index])
            info["tool_calling"] = _tool_calling(info)
            transitions[index] = EnvironmentTransition(
                observation=str(text[index]),
                reward=float(np.asarray(rewards[index]).item()),
                done=done,
                success=bool(info.get("won", False)) if done else None,
                response_format_valid=bool(info.get("is_response_format_valid", True)),
                env_action_valid=bool(info.get("is_env_action_valid", True)),
                termination_reason=_termination_reason(info) if done else None,
                metadata=info,
            )
        self._last_observations = next_anchors
        return transitions

    def terminate(self, active_mask: Sequence[bool], reason: str) -> None:
        del active_mask, reason

    def close(self) -> None:
        """Close the per-rollout view without destroying workflow-owned workers."""


def _single(values: Any, label: str) -> Any:
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError(f"benchmark adapter requires one {label}, got {values!r}")
    try:
        if len(values) != 1:
            raise ValueError(f"benchmark adapter requires batch size 1 for {label}")
        return values[0]
    except TypeError as exc:
        raise ValueError(
            f"benchmark adapter requires a batch value for {label}"
        ) from exc


def _safe_metadata(info: Any) -> dict[str, Any]:
    if not isinstance(info, Mapping):
        return {}
    return {
        str(key): _json_safe(value)
        for key, value in info.items()
        if str(key).lower() not in _SENSITIVE_INFO_KEYS
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _json_safe(value.item())
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_safe(item) for item in value]
    return str(value)


def _termination_reason(info: Mapping[str, Any]) -> str:
    return str(
        info.get("termination_reason")
        or ("success" if info.get("won") else "completed")
    )


def _tool_calling(info: Mapping[str, Any]) -> bool:
    if "tool_calling" in info:
        return bool(info["tool_calling"])
    return bool(info.get("tool_name") or info.get("tool_calls"))


__all__ = [
    "VectorEnvironmentBatchAdapter",
    "VectorEnvironmentManagerBase",
    "VectorRuntimeEnvironmentBatch",
    "to_numpy",
]
