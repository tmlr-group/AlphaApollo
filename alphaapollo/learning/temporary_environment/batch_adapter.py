# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""TEMPORARY COMPATIBILITY for Learning's legacy batch Environment API.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step(). This module is deliberately not a public API.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from alphaapollo.common.environment import Env, EnvStepOutput


def to_numpy(data: Any) -> np.ndarray:
    """Convert common scalar/array/tensor-like values without importing torch."""

    if isinstance(data, np.ndarray):
        return data
    if hasattr(data, "detach") and hasattr(data, "cpu") and hasattr(data, "numpy"):
        return data.detach().cpu().numpy()
    if isinstance(data, (int, float, bool, tuple, list)):
        return np.asarray(data)
    raise ValueError(f"unsupported array value: {type(data)!r}")


class TemporaryEnvironmentManagerBase:
    """TEMPORARY COMPATIBILITY vector-manager surface inside Learning."""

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
            raise RuntimeError("one terminal success outcome is required per trajectory")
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
                success["success_rate"].append(float(total_infos[batch_idx][index]["won"]))
                return


_SENSITIVE_INFO_KEYS = {
    "answer",
    "answers",
    "ground_truth",
    "gold",
    "gold_answer",
    "reference_answer",
}


class TemporaryEnvironmentBatchAdapter(Env[str, str]):
    """TEMPORARY COMPATIBILITY bridge for one legacy vector-manager slot.

    The manager remains the source of benchmark reward, validity, and termination
    semantics. This adapter only translates the batch-of-one representation into
    ``init/step/close``. Hidden evaluator labels are stripped from runtime metadata.
    """

    def __init__(
        self,
        manager: TemporaryEnvironmentManagerBase,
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


def _single(values: Any, label: str) -> Any:
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError(f"benchmark adapter requires one {label}, got {values!r}")
    try:
        if len(values) != 1:
            raise ValueError(f"benchmark adapter requires batch size 1 for {label}")
        return values[0]
    except TypeError as exc:
        raise ValueError(f"benchmark adapter requires a batch value for {label}") from exc


def _safe_metadata(info: Any) -> dict[str, Any]:
    if not isinstance(info, Mapping):
        return {}
    return {
        str(key): value
        for key, value in info.items()
        if str(key).lower() not in _SENSITIVE_INFO_KEYS
    }


# Intentionally no __all__: temporary compatibility code is not public API.
