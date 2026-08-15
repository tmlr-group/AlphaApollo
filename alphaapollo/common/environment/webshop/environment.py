# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"webshop Environment implementations."

from __future__ import annotations

import concurrent.futures
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.registry import (
    boolean,
    finite_float,
    integer,
    nonempty_string,
    string_choice,
    value_or_default,
)
from alphaapollo.common.environment.webshop.client import WebShopClient
from alphaapollo.common.environment.webshop.projection import webshop_projection


def resolve_success_threshold(configured: Any, default: float = 1.0) -> float:
    """Return a finite WebShop task-score threshold in ``[0, 1]``."""

    threshold = float(default if configured is None else configured)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"env.webshop.success_threshold must be finite and in [0, 1]; got {threshold!r}"
        )
    return threshold


def adapt_webshop_outcome(
    *,
    raw_reward: float,
    done: bool,
    info: Mapping[str, Any] | None,
    success_threshold: float,
    reward_scale: float,
    binary_reward: bool,
) -> tuple[float, dict[str, Any]]:
    """Apply one success-terminal contract to either WebShop backend.

    A trajectory succeeds exactly when it is terminal and its task score meets
    the configured threshold. A backend-provided ``info["won"]`` is overwritten
    so changing the transport cannot change AlphaApollo's success semantics.
    Raw-reward mode changes only the returned reward, never ``info["won"]``.
    """

    normalized_info = dict(info or {})
    task_score = float(normalized_info.get("task_score", raw_reward))
    success_threshold = resolve_success_threshold(success_threshold)
    won = bool(done and task_score >= success_threshold)
    normalized_info["task_score"] = task_score
    normalized_info["won"] = won
    reward = reward_scale * float(won) if binary_reward else float(raw_reward)
    return float(reward), normalized_info


VENDORED_WEBSHOP_ROOT = Path(__file__).resolve().parents[4] / "third_party" / "webshop"


def _index_name(num_products: int | None) -> str:
    names = {
        None: "indexes",
        100: "indexes_100",
        1000: "indexes_1k",
        100000: "indexes_100k",
    }
    try:
        return names[num_products]
    except KeyError as exc:
        raise ValueError(
            f"Local WebShop supports num_products=null, 100, 1000, or 100000; got {num_products!r}"
        ) from exc


def validate_local_webshop_assets(env_kwargs: Mapping[str, Any]) -> None:
    """Fail before Ray startup when the runtime data or Lucene index is absent."""

    required_files = {
        "product data": Path(str(env_kwargs["file_path"])).expanduser(),
        "attribute data": Path(str(env_kwargs["attr_path"])).expanduser(),
        # Upstream load_products opens this file even when human_goals is false.
        "human-goal attributes": Path(str(env_kwargs["_human_attr_path"])).expanduser(),
    }
    missing = [
        f"{label}: {path}"
        for label, path in required_files.items()
        if not path.is_file()
    ]
    index_dir = (
        VENDORED_WEBSHOP_ROOT
        / "search_engine"
        / _index_name(env_kwargs.get("num_products"))
    )
    if not index_dir.is_dir():
        missing.append(f"Lucene index: {index_dir}")
    if missing:
        details = "\n  - ".join(missing)
        raise FileNotFoundError(
            f"Local WebShop runtime assets are incomplete:\n  - {details}\n"
            "Run the vendored webshop/setup.sh (Python 3.10 environment recommended) "
            "or configure env.webshop.file_path and env.webshop.attr_path."
        )


class WebShopWorker:
    """One upstream ``WebAgentTextEnv`` instance hosted by a Ray actor."""

    def __init__(self, seed: int, env_kwargs: Mapping[str, Any]):
        # Imports stay inside the actor: WebShop pins Gym 0.24 and Pyserini 0.17.
        import gym

        root = str(VENDORED_WEBSHOP_ROOT)
        if root not in sys.path:
            sys.path.insert(0, root)

        import web_agent_site.engine.engine as engine
        from web_agent_site.envs import WebAgentTextEnv  # noqa: F401

        options = dict(env_kwargs)
        human_attr_path = str(options.pop("_human_attr_path"))
        # load_products reads the imported module global rather than an env arg.
        engine.HUMAN_ATTR_PATH = human_attr_path
        options["seed"] = seed
        self.env = gym.make("WebAgentTextEnv-v0", **options)
        self.goal_idx: int | None = None

    def step(self, action: str):
        observation, raw_reward, done, info = self.env.step(action)
        info = dict(info or {})
        info["available_actions"] = self.env.get_available_actions()
        info["task_score"] = float(raw_reward)
        info["goal_idx"] = self.goal_idx
        info["data_source"] = "webshop"

        return observation, float(raw_reward), bool(done), info

    def reset(self, goal_idx: int):
        self.goal_idx = int(goal_idx)
        observation, info = self.env.reset(session=self.goal_idx)
        info = dict(info or {})
        task = str(self.env.instruction_text)
        if task.startswith("Instruction:"):
            task = task.removeprefix("Instruction:").strip()
        info["available_actions"] = self.env.get_available_actions()
        info["task"] = task
        info["goal_idx"] = self.goal_idx
        info["task_score"] = 0.0
        info["won"] = False
        info["data_source"] = "webshop"
        return observation, info

    def render(self, mode: str):
        return self.env.render(mode=mode)

    def get_goal_count(self) -> int:
        return len(self.env.server.goals)

    def close(self):
        self.env.close()


class WebShopLocalVectorEnv:
    """Stable-order batched facade over local WebShop Ray actors."""

    def __init__(
        self,
        *,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: Mapping[str, Any],
        is_train: bool = True,
        env_kwargs: Mapping[str, Any],
        max_steps: int = 15,
        reward_scale: float = 1.0,
        success_threshold: float = 1.0,
        binary_reward: bool = True,
        eval_split: str = "test",
        train_start: int = 1500,
    ) -> None:
        try:
            import ray
        except ImportError as exc:
            raise ImportError("Local WebShop vectorization requires Ray") from exc

        validate_local_webshop_assets(env_kwargs)
        if not ray.is_initialized():
            ray.init()

        self._ray = ray
        self.env_num = int(env_num)
        self.group_n = int(group_n)
        self.batch_size = self.env_num * self.group_n
        self.num_processes = self.batch_size  # verl-agent compatibility
        self.is_train = bool(is_train)
        if not self.is_train and self.group_n != 1:
            raise ValueError("WebShop evaluation requires group_n=1")
        self.max_steps = int(max_steps)
        self.reward_scale = finite_float(
            reward_scale,
            name="env.webshop.reward_scale",
            minimum=0.0,
        )
        self.success_threshold = resolve_success_threshold(success_threshold)
        self.binary_reward = boolean(
            binary_reward,
            name="env.webshop.binary_reward",
        )
        self.eval_split = string_choice(
            eval_split,
            name="env.webshop.eval_split",
            choices={"test", "validation", "val", "eval"},
        )
        self.train_start = integer(
            train_start,
            name="env.webshop.train_start",
            minimum=0,
        )
        self._rng = np.random.RandomState(seed)
        self._active_size = self.batch_size
        self._done = np.zeros(self.batch_size, dtype=bool)
        self._step_counts = np.zeros(self.batch_size, dtype=np.int32)
        self._last_obs = [""] * self.batch_size
        self._last_infos: list[dict[str, Any]] = [{} for _ in range(self.batch_size)]
        self._closed = False
        self.workers = []

        actor_type = ray.remote(**dict(resources_per_worker))(WebShopWorker)
        self.workers = [
            actor_type.remote(seed + index // self.group_n, dict(env_kwargs))
            for index in range(self.batch_size)
        ]
        self._workers = self.workers  # original verl-agent attribute
        self.goal_count = int(ray.get(self.workers[0].get_goal_count.remote()))
        self.goal_start, self.goal_stop = self._goal_bounds()

    def _goal_bounds(self) -> tuple[int, int]:
        if self.is_train:
            bounds = (self.train_start, self.goal_count)
        elif self.eval_split == "test":
            bounds = (0, min(500, self.goal_count))
        elif self.eval_split in {"validation", "val", "eval"}:
            bounds = (500, min(1500, self.goal_count))
        else:
            raise ValueError(f"Unsupported WebShop eval split: {self.eval_split!r}")
        if bounds[1] <= bounds[0]:
            raise ValueError(
                f"WebShop split is empty: bounds={bounds}, goal_count={self.goal_count}"
            )
        return bounds

    def _sample_group_goals(self, active_size: int) -> list[int]:
        logical_count = (active_size + self.group_n - 1) // self.group_n
        choices = np.arange(self.goal_start, self.goal_stop)
        logical_goals = self._rng.choice(
            choices,
            size=logical_count,
            replace=logical_count > len(choices),
        )
        return np.repeat(logical_goals, self.group_n).astype(int).tolist()[:active_size]

    def reset(self, kwargs: Sequence[Mapping[str, Any]] | None = None):
        if kwargs is not None and len(kwargs) > self.batch_size:
            raise ValueError(
                f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}"
            )
        self._active_size = len(kwargs) if kwargs is not None else self.batch_size
        if self._active_size == 0:
            return [], []
        reset_kwargs = (
            list(kwargs)
            if kwargs is not None
            else [{} for _ in range(self._active_size)]
        )
        sampled_goals = self._sample_group_goals(self._active_size)
        goal_indices = [
            int(item["goal_idx"])
            if item.get("goal_idx") is not None
            else sampled_goals[index]
            for index, item in enumerate(reset_kwargs)
        ]
        invalid = [goal for goal in goal_indices if not 0 <= goal < self.goal_count]
        if invalid:
            raise ValueError(
                f"WebShop goal_idx out of range [0, {self.goal_count}): {invalid}"
            )

        results = self._ray.get(
            [
                self.workers[index].reset.remote(goal_idx)
                for index, goal_idx in enumerate(goal_indices)
            ]
        )
        observations, infos = map(list, zip(*results, strict=False))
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
        active_results = self._ray.get(
            [
                self.workers[index].step.remote(actions[index])
                for index in active_indices
            ]
        )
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

            observation, raw_reward, done, info = result_by_index[index]
            self._step_counts[index] += 1
            if self._step_counts[index] >= self.max_steps and not done:
                done = True
                info["termination_reason"] = "max_steps"
            reward, info = adapt_webshop_outcome(
                raw_reward=raw_reward,
                done=done,
                info=info,
                success_threshold=self.success_threshold,
                reward_scale=self.reward_scale,
                binary_reward=self.binary_reward,
            )
            self._done[index] = bool(done)
            self._last_obs[index] = observation
            self._last_infos[index] = info
            observations.append(observation)
            rewards.append(float(reward))
            dones.append(bool(done))
            infos.append(info)
        return observations, rewards, dones, infos

    def render(self, mode: str = "text", env_idx: int | None = None):
        if env_idx is not None:
            return self._ray.get(self.workers[env_idx].render.remote(mode))
        return self._ray.get([worker.render.remote(mode) for worker in self.workers])

    def close(self):
        if self._closed:
            return
        workers = getattr(self, "workers", [])
        if workers:
            try:
                self._ray.get([worker.close.remote() for worker in workers])
            finally:
                for worker in workers:
                    self._ray.kill(worker)
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# Names used by verl-agent's original wrapper remain available for callers.
WebshopWorker = WebShopWorker
WebshopMultiProcessEnv = WebShopLocalVectorEnv


def build_local_webshop_envs(
    *,
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: Mapping[str, Any],
    is_train: bool,
    env_kwargs: Mapping[str, Any],
    max_steps: int = 15,
    reward_scale: float = 1.0,
    success_threshold: float = 1.0,
    binary_reward: bool = True,
    eval_split: str = "test",
    train_start: int = 1500,
):
    return WebShopLocalVectorEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
        max_steps=max_steps,
        reward_scale=reward_scale,
        success_threshold=success_threshold,
        binary_reward=binary_reward,
        eval_split=eval_split,
        train_start=train_start,
    )


ClientFactory = Callable[..., WebShopClient]


class WebShopVectorEnv:
    """Batched stable-order facade over optional remote WebShop sessions."""

    def __init__(
        self,
        *,
        seed: int,
        env_num: int,
        group_n: int,
        is_train: bool,
        env_config,
        client_factory: ClientFactory = WebShopClient,
    ):
        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.is_train = is_train
        self.max_steps = int(env_config.max_steps)
        webshop_config = env_config.webshop

        configured_endpoints = OmegaConf.select(webshop_config, "endpoints")
        if configured_endpoints is not None:
            endpoints = (
                [configured_endpoints]
                if isinstance(configured_endpoints, str)
                else list(configured_endpoints)
            )
        else:
            endpoint = OmegaConf.select(webshop_config, "endpoint")
            endpoints = [endpoint] if endpoint is not None else []
        if not endpoints:
            raise ValueError(
                "WebShop registration requires env.webshop.endpoint or "
                "env.webshop.endpoints pointing to a running WebShop service"
            )

        timeout = finite_float(
            value_or_default(OmegaConf.select(webshop_config, "timeout"), 60.0),
            name="env.webshop.timeout",
            minimum=0.0,
            exclusive_minimum=True,
        )
        max_workers = integer(
            value_or_default(OmegaConf.select(webshop_config, "max_workers"), 64),
            name="env.webshop.max_workers",
            minimum=1,
        )
        self.binary_reward = boolean(
            value_or_default(OmegaConf.select(webshop_config, "binary_reward"), True),
            name="env.webshop.binary_reward",
        )
        self.reward_scale = finite_float(
            value_or_default(OmegaConf.select(webshop_config, "reward_scale"), 1.0),
            name="env.webshop.reward_scale",
            minimum=0.0,
        )
        self.success_threshold = resolve_success_threshold(
            OmegaConf.select(webshop_config, "success_threshold")
        )
        self.num_goals = integer(
            value_or_default(OmegaConf.select(webshop_config, "num_goals"), 12087),
            name="env.webshop.num_goals",
            minimum=1,
        )
        self.eval_split = string_choice(
            value_or_default(OmegaConf.select(webshop_config, "eval_split"), "test"),
            name="env.webshop.eval_split",
            choices={"test", "validation", "val", "eval"},
        )
        normalized_endpoints = [
            nonempty_string(endpoint, name="env.webshop.endpoint")
            for endpoint in endpoints
        ]
        self.clients = [
            client_factory(
                normalized_endpoints[index % len(normalized_endpoints)], timeout=timeout
            )
            for index in range(self.batch_size)
        ]
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.batch_size, max_workers)
        )
        self._rng = np.random.RandomState(seed)
        self._base_seed = seed
        self._reset_count = 0
        self._done = np.zeros(self.batch_size, dtype=bool)
        self._step_counts = np.zeros(self.batch_size, dtype=np.int32)
        self._last_obs = [""] * self.batch_size
        self._last_infos = [{} for _ in range(self.batch_size)]
        self._active_size = self.batch_size
        self._closed = False

    @property
    def split(self) -> str:
        return "train" if self.is_train else self.eval_split

    def _sample_group_goals(self, active_size: int) -> list[int]:
        if self.split == "train":
            start, stop = 1500, self.num_goals
        elif self.split in {"validation", "val", "eval"}:
            start, stop = 500, min(1500, self.num_goals)
        elif self.split == "test":
            start, stop = 0, min(500, self.num_goals)
        else:
            raise ValueError(f"Unsupported WebShop split: {self.split}")
        if stop <= start:
            raise ValueError(
                f"WebShop split {self.split!r} is empty for num_goals={self.num_goals}"
            )
        logical_env_num = (active_size + self.group_n - 1) // self.group_n
        replace = logical_env_num > (stop - start)
        logical_goals = self._rng.choice(
            np.arange(start, stop), size=logical_env_num, replace=replace
        )
        return np.repeat(logical_goals, self.group_n).astype(int).tolist()[:active_size]

    def reset(self, kwargs: Sequence[Mapping[str, Any]] | None = None):
        if kwargs is not None and len(kwargs) > self.batch_size:
            raise ValueError(
                f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}"
            )
        self._active_size = len(kwargs) if kwargs is not None else self.batch_size
        reset_kwargs = (
            list(kwargs)
            if kwargs is not None
            else [{} for _ in range(self._active_size)]
        )
        sampled_goals = self._sample_group_goals(self._active_size)
        goal_indices = [
            int(item["goal_idx"])
            if item.get("goal_idx") is not None
            else sampled_goals[index]
            for index, item in enumerate(reset_kwargs)
        ]
        seeds = [
            int(
                item.get(
                    "task_seed",
                    item.get(
                        "seed",
                        self._base_seed + self._reset_count + index // self.group_n,
                    ),
                )
            )
            for index, item in enumerate(reset_kwargs)
        ]
        futures = [
            self._executor.submit(
                client.reset,
                goal_idx=goal_indices[index],
                seed=seeds[index],
                split=self.split,
            )
            for index, client in enumerate(self.clients[: self._active_size])
        ]
        results = [future.result() for future in futures]
        observations, infos = map(list, zip(*results, strict=False))
        for index, info in enumerate(infos):
            info.setdefault("goal_idx", goal_indices[index])
            info.setdefault("won", False)
            info.setdefault("task_score", 0.0)
            info.setdefault("data_source", "webshop")
            info.setdefault("available_actions", {})
        self._reset_count += 1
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
        futures = {
            index: self._executor.submit(self.clients[index].step, actions[index])
            for index in active_indices
        }
        active_results = {index: future.result() for index, future in futures.items()}

        observations: list[str] = []
        rewards: list[float] = []
        dones: list[bool] = []
        infos: list[dict[str, Any]] = []
        for index in range(self._active_size):
            if index not in active_results:
                info = dict(self._last_infos[index])
                info["already_done"] = True
                observations.append(self._last_obs[index])
                rewards.append(0.0)
                dones.append(True)
                infos.append(info)
                continue

            observation, raw_reward, done, info = active_results[index]
            self._step_counts[index] += 1
            if self._step_counts[index] >= self.max_steps and not done:
                done = True
                info["termination_reason"] = "max_steps"
            reward, info = adapt_webshop_outcome(
                raw_reward=raw_reward,
                done=done,
                info=info,
                success_threshold=self.success_threshold,
                reward_scale=self.reward_scale,
                binary_reward=self.binary_reward,
            )
            info.setdefault("data_source", "webshop")
            info.setdefault("available_actions", {})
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
        futures = [self._executor.submit(client.close) for client in self.clients]
        for future in futures:
            future.result()
        self._executor.shutdown(wait=True)
        self._closed = True


def build_webshop_envs(
    *,
    seed: int,
    env_num: int,
    group_n: int,
    is_train: bool,
    env_config,
    resources_per_worker: Mapping[str, Any] | None = None,
):
    """Build the vendored local backend by default, or the legacy HTTP client."""

    webshop_config = env_config.webshop
    backend = string_choice(
        value_or_default(OmegaConf.select(webshop_config, "backend"), "local"),
        name="env.webshop.backend",
        choices={"local", "ray", "vendored", "service", "http", "remote"},
    )
    if backend in {"service", "http", "remote"}:
        return WebShopVectorEnv(
            seed=seed,
            env_num=env_num,
            group_n=group_n,
            is_train=is_train,
            env_config=env_config,
        )
    use_small = boolean(
        value_or_default(OmegaConf.select(webshop_config, "use_small"), True),
        name="env.webshop.use_small",
    )
    if not use_small:
        raise ValueError(
            "env.webshop.use_small=false is not yet supported safely: the vendored setup builds "
            "the default Lucene index from the 1k product files"
        )
    data_dir = VENDORED_WEBSHOP_ROOT / "data"
    default_file = data_dir / "items_shuffle_1000.json"
    default_attr = data_dir / "items_ins_v2_1000.json"

    def configured_path(key: str, default: Path) -> str:
        value = OmegaConf.select(webshop_config, key)
        if value is None:
            return str(default)
        return str(Path(nonempty_string(value, name=f"env.webshop.{key}")).expanduser())

    configured_num_products = OmegaConf.select(webshop_config, "num_products")
    num_products = (
        None
        if configured_num_products is None
        else integer(
            configured_num_products, name="env.webshop.num_products", minimum=1
        )
    )
    if num_products not in {None, 100, 1000}:
        raise ValueError(
            "env.webshop.num_products must be null, 100, or 1000 while use_small=true; "
            f"got {num_products!r}"
        )
    success_threshold = resolve_success_threshold(
        OmegaConf.select(webshop_config, "success_threshold")
    )
    binary_reward = boolean(
        value_or_default(OmegaConf.select(webshop_config, "binary_reward"), True),
        name="env.webshop.binary_reward",
    )
    observation_mode = string_choice(
        value_or_default(OmegaConf.select(webshop_config, "observation_mode"), "text"),
        name="env.webshop.observation_mode",
        choices={"text", "html"},
    )
    limit_goals = integer(
        value_or_default(OmegaConf.select(webshop_config, "limit_goals"), -1),
        name="env.webshop.limit_goals",
    )
    if limit_goals != -1 and limit_goals < 1:
        raise ValueError(
            f"env.webshop.limit_goals must be -1 or at least 1; got {limit_goals!r}"
        )
    reward_scale = finite_float(
        value_or_default(OmegaConf.select(webshop_config, "reward_scale"), 1.0),
        name="env.webshop.reward_scale",
        minimum=0.0,
    )
    eval_split = string_choice(
        value_or_default(OmegaConf.select(webshop_config, "eval_split"), "test"),
        name="env.webshop.eval_split",
        choices={"test", "validation", "val", "eval"},
    )
    train_start = integer(
        value_or_default(OmegaConf.select(webshop_config, "train_start"), 1500),
        name="env.webshop.train_start",
        minimum=0,
    )
    if eval_split in {"validation", "val", "eval"} and train_start < 1500:
        raise ValueError(
            "env.webshop.train_start must be at least 1500 when validation is used, "
            "otherwise training overlaps evaluation goals"
        )
    env_kwargs = {
        "observation_mode": observation_mode,
        "file_path": configured_path("file_path", default_file),
        "attr_path": configured_path("attr_path", default_attr),
        "_human_attr_path": configured_path(
            "human_attr_path", data_dir / "items_human_ins.json"
        ),
        "num_products": num_products,
        "human_goals": boolean(
            value_or_default(OmegaConf.select(webshop_config, "human_goals"), False),
            name="env.webshop.human_goals",
        ),
        "limit_goals": limit_goals,
        "show_attrs": boolean(
            value_or_default(OmegaConf.select(webshop_config, "show_attrs"), False),
            name="env.webshop.show_attrs",
        ),
    }
    return build_local_webshop_envs(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=dict(
            resources_per_worker
            if resources_per_worker is not None
            else {"num_cpus": 1}
        ),
        is_train=is_train,
        env_kwargs=env_kwargs,
        max_steps=integer(env_config.max_steps, name="env.max_steps", minimum=1),
        reward_scale=reward_scale,
        success_threshold=success_threshold,
        binary_reward=binary_reward,
        eval_split=eval_split,
        train_start=train_start,
    )


class WebShopEnvironment(BaseEnvironment[str, str]):
    """Adapt one isolated WebShop client to the common environment contract."""

    def __init__(self, client: WebShopClient, *, require_think: bool = True) -> None:
        self._client = client
        self._require_think = require_think
        self._active = False
        self._closed = False
        self._available_actions: dict[str, Any] | None = None

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError(
                "WebShop environment cannot be initialized in its current state"
            )
        payload = context.task_payload
        observation, info = self._client.reset(
            goal_idx=payload.get("goal_idx"),
            seed=context.seed or 0,
            split=str(payload.get("split", "train")),
        )
        metadata = dict(info or {})
        self._available_actions = metadata.get("available_actions")
        self._active = True
        return EnvironmentInitResult(observation=observation, metadata=metadata)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("WebShop environment must be active before step")
        projected, _, format_valid, env_valid = webshop_projection(
            [action],
            [self._available_actions] if self._available_actions is not None else None,
            require_think=self._require_think,
            return_validity_details=True,
        )
        observation, reward, done, info = self._client.step(projected[0])
        metadata = dict(info or {})
        self._available_actions = metadata.get("available_actions")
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
            env_action_valid=bool(env_valid[0]),
            termination_reason=str(reason) if done else None,
            metadata=metadata,
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            self._client.close()
            self._active = False
            self._closed = True
