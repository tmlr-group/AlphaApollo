"""WebShop backend dispatcher and optional HTTP client environment."""

from __future__ import annotations

import concurrent.futures
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from alphaapollo.learning.environments.config_utils import (
    boolean,
    finite_float,
    integer,
    nonempty_string,
    string_choice,
    value_or_default,
)
from alphaapollo.learning.environments.webshop.client import WebShopClient
from alphaapollo.learning.environments.webshop.success import (
    adapt_webshop_outcome,
    resolve_success_threshold,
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
            nonempty_string(endpoint, name="env.webshop.endpoint") for endpoint in endpoints
        ]
        self.clients = [
            client_factory(normalized_endpoints[index % len(normalized_endpoints)], timeout=timeout)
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
            raise ValueError(f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}")
        self._active_size = len(kwargs) if kwargs is not None else self.batch_size
        reset_kwargs = (
            list(kwargs) if kwargs is not None else [{} for _ in range(self._active_size)]
        )
        sampled_goals = self._sample_group_goals(self._active_size)
        goal_indices = [
            int(item["goal_idx"]) if item.get("goal_idx") is not None else sampled_goals[index]
            for index, item in enumerate(reset_kwargs)
        ]
        seeds = [
            int(
                item.get(
                    "task_seed",
                    item.get("seed", self._base_seed + self._reset_count + index // self.group_n),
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
            raise ValueError(f"Expected {self._active_size} actions, got {len(actions)}")
        active_indices = [index for index in range(self._active_size) if not self._done[index]]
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
    from alphaapollo.learning.environments.webshop.local_envs import (
        VENDORED_WEBSHOP_ROOT,
        build_local_webshop_envs,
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
        else integer(configured_num_products, name="env.webshop.num_products", minimum=1)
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
        raise ValueError(f"env.webshop.limit_goals must be -1 or at least 1; got {limit_goals!r}")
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
        "_human_attr_path": configured_path("human_attr_path", data_dir / "items_human_ins.json"),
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
            resources_per_worker if resources_per_worker is not None else {"num_cpus": 1}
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
