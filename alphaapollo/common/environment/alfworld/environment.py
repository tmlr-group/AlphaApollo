# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"alfworld Environment implementations."

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from alphaapollo.common.environment.alfworld.projection import alfworld_projection
from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.registry import finite_float


def _first(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value[0] if value.ndim else value.item()
    if isinstance(value, list | tuple):
        return value[0] if value else None
    return value


def _flatten_info(info: dict[str, Any]) -> dict[str, Any]:
    return {key: _first(value) for key, value in info.items()}


def _load_base_environment(config_path: str, split: str):
    try:
        import yaml
        from alfworld.agents.environment import get_environment
    except ImportError as exc:
        raise ImportError(
            "ALFWorld support requires the optional dependency and game data: "
            "pip install -e '.[alfworld]' && alfworld-download"
        ) from exc

    path = Path(config_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"ALFWorld config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    env_type = config["env"]["type"]
    if env_type != "AlfredTWEnv":
        raise ValueError(
            "AlphaApollo currently registers only ALFWorld AlfredTWEnv; "
            f"config requested {env_type!r}"
        )
    return get_environment(env_type)(config, train_eval=split)


class AlfWorldWorker:
    """One ALFWorld TextWorld instance hosted by one Ray actor."""

    def __init__(self, base_env, seed: int):
        self.env = base_env.init_env(batch_size=1)
        self.env.seed(seed)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.env.seed(seed)
        observations, infos = self.env.reset()
        return str(_first(observations)), _flatten_info(infos)

    def step(self, action: str):
        observations, scores, dones, infos = self.env.step([action])
        return (
            str(_first(observations)),
            float(_first(scores) or 0.0),
            bool(_first(dones)),
            _flatten_info(infos),
        )

    def close(self):
        close = getattr(self.env, "close", None)
        if callable(close):
            close()


class AlfWorldVectorEnv:
    """Stable-order batched facade over ALFWorld Ray actors."""

    def __init__(
        self,
        config_path: str,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict[str, Any],
        *,
        split: str,
        max_steps: int,
        reward_scale: float = 1.0,
    ):
        try:
            import ray
        except ImportError as exc:
            raise ImportError("ALFWorld vectorization requires Ray") from exc
        if not ray.is_initialized():
            ray.init()

        self._ray = ray
        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.max_steps = max_steps
        self.reward_scale = finite_float(
            reward_scale,
            name="env.alfworld.reward_scale",
            minimum=0.0,
        )
        actor_type = ray.remote(**resources_per_worker)(AlfWorldWorker)
        # Directory discovery is expensive. Build once per split and pass a
        # single serialized copy to all actors instead of scanning in each one.
        base_env_ref = ray.put(_load_base_environment(config_path, split))
        self.workers = [
            actor_type.remote(base_env_ref, seed + index // group_n)
            for index in range(self.batch_size)
        ]
        self._done = np.zeros(self.batch_size, dtype=bool)
        self._step_counts = np.zeros(self.batch_size, dtype=np.int32)
        self._last_obs = [""] * self.batch_size
        self._last_infos = [{} for _ in range(self.batch_size)]
        self._admissible_commands = [[] for _ in range(self.batch_size)]
        self._active_size = self.batch_size
        self._closed = False

    @property
    def admissible_commands(self) -> list[list[str]]:
        return self._admissible_commands[: self._active_size]

    def reset(self, kwargs: Sequence[dict[str, Any]] | None = None):
        if kwargs is not None and len(kwargs) > self.batch_size:
            raise ValueError(
                f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}"
            )
        self._active_size = len(kwargs) if kwargs is not None else self.batch_size
        seeds = [None] * self._active_size
        if kwargs is not None:
            seeds = [item.get("task_seed", item.get("seed")) for item in kwargs]
        results = self._ray.get(
            [
                self.workers[index].reset.remote(item_seed)
                for index, item_seed in enumerate(seeds)
            ]
        )
        observations, infos = map(list, zip(*results, strict=False))
        for index, info in enumerate(infos):
            info.setdefault("won", False)
            info.setdefault("data_source", "alfworld")
            self._admissible_commands[index] = list(
                info.get("admissible_commands") or []
            )
        self._done[:] = False
        self._step_counts[:] = 0
        self._last_obs[: self._active_size] = observations
        self._last_infos[: self._active_size] = infos
        return observations, infos

    def step(self, actions: Sequence[str]):
        if len(actions) != self._active_size:
            raise ValueError(
                f"Expected {self._active_size} actions, got {len(actions)}"
            )

        active_indices = [
            index for index in range(self._active_size) if not self._done[index]
        ]
        futures = [
            self.workers[index].step.remote(actions[index]) for index in active_indices
        ]
        active_results = self._ray.get(futures)
        result_by_index = dict(zip(active_indices, active_results, strict=False))

        observations: list[str] = []
        rewards: list[float] = []
        dones: list[bool] = []
        infos: list[dict[str, Any]] = []
        for index in range(self._active_size):
            if index not in result_by_index:
                info = dict(self._last_infos[index])
                info["already_done"] = True
                observations.append(self._last_obs[index])
                rewards.append(0.0)
                dones.append(True)
                infos.append(info)
                continue

            observation, _raw_score, done, info = result_by_index[index]
            self._step_counts[index] += 1
            if self._step_counts[index] >= self.max_steps and not done:
                done = True
                info["termination_reason"] = "max_steps"
            won = bool(info.get("won", False))
            info.setdefault("data_source", "alfworld")
            info["won"] = won
            self._admissible_commands[index] = list(
                info.get("admissible_commands") or []
            )
            reward = self.reward_scale * float(won)
            self._done[index] = done
            self._last_obs[index] = observation
            self._last_infos[index] = info
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)

        return observations, rewards, dones, infos

    def close(self):
        if self._closed:
            return
        close_refs = [worker.close.remote() for worker in self.workers]
        self._ray.get(close_refs)
        for worker in self.workers:
            self._ray.kill(worker)
        self._closed = True


def build_alfworld_envs(
    config_path: str,
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict[str, Any],
    *,
    is_train: bool,
    eval_dataset: str,
    max_steps: int,
    reward_scale: float = 1.0,
):
    split = "train" if is_train else eval_dataset
    return AlfWorldVectorEnv(
        config_path=config_path,
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        split=split,
        max_steps=max_steps,
        reward_scale=reward_scale,
    )


class AlfWorldEnvironment(BaseEnvironment[str, str]):
    """Adapt one ALFWorld worker to the common environment contract."""

    def __init__(
        self,
        worker: Any,
        *,
        max_steps: int | None = None,
        require_think: bool = True,
    ) -> None:
        self._worker = worker
        self._max_steps = max_steps
        self._require_think = require_think
        self._steps = 0
        self._active = False
        self._closed = False
        self._admissible_commands: list[str] = []
        self._gamefile: str | None = None

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError(
                "ALFWorld environment cannot be initialized in its current state"
            )
        observation, info = self._worker.reset(context.seed)
        metadata = dict(info or {})
        self._admissible_commands = list(metadata.get("admissible_commands") or [])
        self._gamefile = metadata.get("extra.gamefile")
        self._steps = 0
        self._active = True
        return EnvironmentInitResult(observation=str(observation), metadata=metadata)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("ALFWorld environment must be active before step")
        projected, _, format_valid, env_valid = alfworld_projection(
            [action],
            [self._admissible_commands] if self._admissible_commands else None,
            require_think=self._require_think,
            return_validity_details=True,
        )
        observation, reward, done, info = self._worker.step(projected[0])
        metadata = dict(info or {})
        if metadata.get("extra.gamefile") is None and self._gamefile is not None:
            metadata["extra.gamefile"] = self._gamefile
        self._admissible_commands = list(metadata.get("admissible_commands") or [])
        self._steps += 1
        if self._max_steps is not None and self._steps >= self._max_steps and not done:
            done = True
            metadata["termination_reason"] = "max_steps"
        success = bool(metadata.get("won", False)) if done else None
        reason = _termination_reason(metadata, success) if done else None
        if done:
            self._active = False
        return EnvironmentTransition(
            observation=str(observation),
            reward=reward,
            done=bool(done),
            success=success,
            response_format_valid=bool(format_valid[0]),
            env_action_valid=bool(env_valid[0]),
            termination_reason=reason,
            metadata=metadata,
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            close = getattr(self._worker, "close", None)
            if callable(close):
                close()
            self._active = False
            self._closed = True


def _termination_reason(metadata: dict[str, Any], success: bool | None) -> str:
    return str(
        metadata.get("termination_reason")
        or ("success" if success else "task_terminated")
    )
