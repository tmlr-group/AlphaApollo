"""Ray-vectorized local WebShop backend.

This adapter is based on ``verl-agent``'s WebShop environment wrapper.  The
vendored simulator itself lives in the repository ``webshop/`` directory and is
imported only inside Ray workers so normal AlphaApollo imports do not require
WebShop's legacy dependency stack.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from alphaapollo.learning.environments.config_utils import (
    boolean,
    finite_float,
    integer,
    string_choice,
)
from alphaapollo.learning.environments.webshop.success import (
    adapt_webshop_outcome,
    resolve_success_threshold,
)

VENDORED_WEBSHOP_ROOT = Path(__file__).resolve().parents[4] / "third_party" / "webshop"


def _index_name(num_products: int | None) -> str:
    names = {None: "indexes", 100: "indexes_100", 1000: "indexes_1k", 100000: "indexes_100k"}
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
    missing = [f"{label}: {path}" for label, path in required_files.items() if not path.is_file()]
    index_dir = (
        VENDORED_WEBSHOP_ROOT / "search_engine" / _index_name(env_kwargs.get("num_products"))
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
            raise ValueError(f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}")
        self._active_size = len(kwargs) if kwargs is not None else self.batch_size
        if self._active_size == 0:
            return [], []
        reset_kwargs = (
            list(kwargs) if kwargs is not None else [{} for _ in range(self._active_size)]
        )
        sampled_goals = self._sample_group_goals(self._active_size)
        goal_indices = [
            int(item["goal_idx"]) if item.get("goal_idx") is not None else sampled_goals[index]
            for index, item in enumerate(reset_kwargs)
        ]
        invalid = [goal for goal in goal_indices if not 0 <= goal < self.goal_count]
        if invalid:
            raise ValueError(f"WebShop goal_idx out of range [0, {self.goal_count}): {invalid}")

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
            raise ValueError(f"Expected {self._active_size} actions, got {len(actions)}")

        active_indices = [index for index in range(self._active_size) if not self._done[index]]
        active_results = self._ray.get(
            [self.workers[index].step.remote(actions[index]) for index in active_indices]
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


# Exact factory name in verl-agent; AlphaApollo's dispatcher uses the explicit
# ``build_local_webshop_envs`` name to distinguish it from the HTTP backend.
build_webshop_envs = build_local_webshop_envs
