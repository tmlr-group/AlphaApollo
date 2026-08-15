# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"sokoban Environment implementations."

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.sokoban.projection import sokoban_projection

_GRID = {
    0: "#",
    1: "_",
    2: "O",
    3: "√",
    4: "X",
    5: "P",
    6: "S",
}


def _state_grid(env: Any) -> np.ndarray:
    room_state = np.asarray(env.room_state)
    room_fixed = np.asarray(env.room_fixed)
    return np.where((room_state == 5) & (room_fixed == 2), 6, room_state)


def _render(env: Any, mode: str):
    if mode == "state":
        return _state_grid(env)
    if mode in {"list", "tiny_rgb_array"}:
        rows = [
            " ".join(_GRID.get(int(cell), "?") for cell in row)
            for row in _state_grid(env)
        ]
        return rows if mode == "list" else "\n".join(rows)
    if mode == "rgb_array":
        try:
            return env.render(mode="rgb_array")
        except TypeError:
            return env.render()
    raise ValueError(f"Unsupported Sokoban mode: {mode!r}")


def _won(env: Any) -> bool:
    check = getattr(env, "_check_if_all_boxes_on_target", None)
    if callable(check):
        return bool(check())
    boxes_on_target = int(getattr(env, "boxes_on_target", 0))
    num_boxes = int(getattr(env, "num_boxes", 0))
    return num_boxes > 0 and boxes_on_target == num_boxes


class SokobanWorker:
    """One optional gym-sokoban instance hosted by a Ray actor."""

    def __init__(self, mode: str, env_kwargs: Mapping[str, Any]):
        try:
            from gym_sokoban.envs.sokoban_env import SokobanEnv
        except ImportError as exc:
            raise ImportError(
                "Sokoban support requires: pip install -e '.[sokoban]'"
            ) from exc
        options = dict(env_kwargs)
        search_depth = int(options.pop("search_depth", 30))
        options.setdefault("num_gen_steps", search_depth)
        self.env = SokobanEnv(**options)
        self.mode = mode

    def reset(self, seed: int):
        # gym-sokoban 0.0.6 generates rooms through both Python's ``random``
        # and ``numpy.random`` at module scope, while Gym's ``env.seed`` only
        # updates ``env.np_random``. Seed all three so actors belonging to one
        # rollout group really do receive the same initial puzzle.
        seed = int(seed) % 2**32
        random.seed(seed)
        np.random.seed(seed)
        seed_method = getattr(self.env, "seed", None)
        if callable(seed_method):
            seed_method(seed)
        self.env.reset()
        return _render(self.env, self.mode), {"won": False, "data_source": "sokoban"}

    def step(self, action: int):
        previous_state = np.array(self.env.room_state, copy=True)
        result = self.env.step(action)
        if len(result) == 5:
            _obs, reward, terminated, truncated, info = result
            done = bool(terminated or truncated)
        else:
            _obs, reward, done, info = result
        info = dict(info or {})
        won = _won(self.env)
        info.update(
            won=won,
            data_source="sokoban",
            action_is_effective=not np.array_equal(previous_state, self.env.room_state),
        )
        return _render(self.env, self.mode), float(reward), bool(done or won), info

    def render(self, mode: str):
        return _render(self.env, mode)

    def close(self):
        close = getattr(self.env, "close", None)
        if callable(close):
            close()


class SokobanVectorEnv:
    """Stable-order grouped Sokoban facade over Ray actors."""

    def __init__(
        self,
        *,
        seed: int,
        env_num: int,
        group_n: int,
        mode: str,
        resources_per_worker: Mapping[str, Any],
        is_train: bool,
        env_kwargs: Mapping[str, Any],
    ):
        try:
            import ray
        except ImportError as exc:
            raise ImportError("Sokoban vectorization requires Ray") from exc
        if mode not in {"tiny_rgb_array", "list", "state", "rgb_array"}:
            raise ValueError(f"Unsupported Sokoban mode: {mode!r}")
        if not ray.is_initialized():
            ray.init()
        self._ray = ray
        self.seed = seed
        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.mode = mode
        self.is_train = is_train
        self._reset_count = 0
        actor_type = ray.remote(**dict(resources_per_worker))(SokobanWorker)
        self.workers = [
            actor_type.remote(mode, dict(env_kwargs)) for _ in range(self.batch_size)
        ]
        self._done = np.zeros(self.batch_size, dtype=bool)
        self._last_obs: list[Any] = [None] * self.batch_size
        self._last_infos: list[dict[str, Any]] = [{} for _ in range(self.batch_size)]
        self._active_size = self.batch_size
        self._closed = False

    def _group_seeds(self, active_size: int) -> list[int]:
        offset = 0 if self.is_train else 2**16
        rng = np.random.RandomState(self.seed + self._reset_count)
        high = 2**16 if self.is_train else 2**32 - 1
        logical_count = (active_size + self.group_n - 1) // self.group_n
        logical = rng.randint(offset, high, size=logical_count, dtype=np.uint32)
        return np.repeat(logical, self.group_n).astype(np.uint64).tolist()[:active_size]

    def reset(self, kwargs: Sequence[Mapping[str, Any]] | None = None):
        if kwargs is not None and len(kwargs) > self.batch_size:
            raise ValueError(
                f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}"
            )
        self._active_size = len(kwargs) if kwargs is not None else self.batch_size
        seeds = self._group_seeds(self._active_size)
        results = self._ray.get(
            [
                self.workers[index].reset.remote(seeds[index])
                for index in range(self._active_size)
            ]
        )
        observations, infos = map(list, zip(*results, strict=False))
        self._done[:] = False
        self._last_obs[: self._active_size] = observations
        self._last_infos[: self._active_size] = infos
        self._reset_count += 1
        return observations, infos

    def step(self, actions: Sequence[int]):
        if len(actions) != self._active_size:
            raise ValueError(
                f"Expected {self._active_size} actions, got {len(actions)}"
            )
        active = [index for index in range(self._active_size) if not self._done[index]]
        results = self._ray.get(
            [self.workers[index].step.remote(int(actions[index])) for index in active]
        )
        by_index = dict(zip(active, results, strict=False))
        observations, rewards, dones, infos = [], [], [], []
        for index in range(self._active_size):
            if index not in by_index:
                info = dict(self._last_infos[index], already_done=True)
                observations.append(self._last_obs[index])
                rewards.append(0.0)
                dones.append(True)
                infos.append(info)
                continue
            observation, reward, done, info = by_index[index]
            self._done[index] = done
            self._last_obs[index] = observation
            self._last_infos[index] = info
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        return observations, rewards, dones, infos

    def render(self, mode: str = "rgb_array", env_idx: int | None = None):
        if env_idx is not None:
            return self._ray.get(self.workers[env_idx].render.remote(mode))
        return self._ray.get(
            [
                self.workers[index].render.remote(mode)
                for index in range(self._active_size)
            ]
        )

    def close(self):
        if self._closed:
            return
        self._ray.get([worker.close.remote() for worker in self.workers])
        for worker in self.workers:
            self._ray.kill(worker)
        self._closed = True


def build_sokoban_envs(
    *,
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    mode: str = "tiny_rgb_array",
    resources_per_worker: Mapping[str, Any],
    is_train: bool = True,
    env_kwargs: Mapping[str, Any] | None = None,
):
    return SokobanVectorEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        mode=mode,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs or {},
    )


class SokobanEnvironment(BaseEnvironment[Any, str]):
    """Adapt one Sokoban worker to the common environment contract."""

    def __init__(self, worker: Any, *, require_think: bool = True) -> None:
        self._worker = worker
        self._require_think = require_think
        self._active = False
        self._closed = False

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError(
                "Sokoban environment cannot be initialized in its current state"
            )
        observation, info = self._worker.reset(context.seed or 0)
        self._active = True
        return EnvironmentInitResult(observation=observation, metadata=info)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("Sokoban environment must be active before step")
        projected, _, format_valid, env_valid = sokoban_projection(
            [action],
            require_think=self._require_think,
            return_validity_details=True,
        )
        observation, reward, done, info = self._worker.step(projected[0])
        metadata = dict(info or {})
        success = bool(metadata.get("won", False)) if done else None
        reason = metadata.get("termination_reason") or (
            "success" if success else "task_terminated"
        )
        if done:
            self._active = False
        return EnvironmentTransition(
            observation=observation,
            reward=reward,
            done=bool(done),
            success=success,
            response_format_valid=bool(format_valid[0]),
            env_action_valid=bool(env_valid[0])
            and bool(metadata.get("action_is_effective", True)),
            termination_reason=str(reason) if done else None,
            metadata=metadata,
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            self._worker.close()
            self._active = False
            self._closed = True
