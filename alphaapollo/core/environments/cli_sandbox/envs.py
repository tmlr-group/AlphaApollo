"""Vectorized CLI sandbox environment for RL training.

Manages a batch of CLISandboxTrainingEnv instances with thread-pool execution,
following the InformalMathTrainingMultiProcessEnv pattern.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from omegaconf import DictConfig
from copy import deepcopy


class CLISandboxMultiProcessEnv(gym.Env):
    """Vectorized CLI sandbox env for parallel RL training.

    Parameters:
        env_num: Number of logical groups.
        group_n: Environments per group.
        total_envs = env_num * group_n.
    """

    def __init__(
        self,
        seed: int = 0,
        env_num: int = 1,
        group_n: int = 1,
        is_train: bool = True,
        env_config: DictConfig | None = None,
    ) -> None:
        super().__init__()
        from alphaapollo.core.environments.cli_sandbox.env import CLISandboxTrainingEnv

        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.is_train = is_train
        self.max_steps = env_config.max_steps

        self._rng = np.random.RandomState(seed)

        cli_sandbox_cfg = env_config.cli_sandbox
        self.envs = []
        for idx in range(self.batch_size):
            cfg_i = deepcopy(cli_sandbox_cfg)
            self.envs.append(CLISandboxTrainingEnv(cfg_i))

        max_workers = min(self.batch_size, 64)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        self._step_counts = np.zeros(self.batch_size, dtype=int)

    def _sync_reset(self, env, kwargs):
        extras = {
            "question": kwargs["question"],
            "ground_truth": kwargs.get("ground_truth", ""),
            "task_id": kwargs.get("task_id", "unknown"),
            "docker_image": kwargs.get("docker_image", "python:3.11-slim"),
            "check_cmd": kwargs.get("check_cmd", None),
            "max_steps": self.max_steps,
            "data_source": kwargs.get("data_source", "cli_sandbox"),
        }
        env.reset(extras)
        obs = extras["question"]
        info = {"data_source": extras["data_source"]}
        return obs, info

    def _sync_step(self, env, action: str, text_actions=None):
        out = env.step(action, text_actions)
        obs = out["observations"]
        obs = "" if len(obs) == 0 else obs[0]["content"].strip()
        reward = out["reward"]
        done = out["done"]
        info = out.get("metadata", {})
        if isinstance(info, list):
            info = info[0] if info else {}
        info["won"] = bool(done and reward > 0.0)
        return obs, reward, done, info

    def reset(self, kwargs: List[Dict]):
        if len(kwargs) > self.batch_size:
            raise ValueError(f"Got {len(kwargs)} kwarg dicts, but env has batch_size={self.batch_size}")

        pad_n = self.batch_size - len(kwargs)
        dummy_kw = {
            "question": "",
            "ground_truth": "",
            "task_id": "dummy",
            "docker_image": "python:3.11-slim",
            "max_steps": self.max_steps,
            "data_source": "cli_sandbox",
        }
        padded_kwargs = list(kwargs) + [dummy_kw] * pad_n
        valid_mask = [True] * len(kwargs) + [False] * pad_n

        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_reset, env, kw)
            for env, kw in zip(self.envs, padded_kwargs)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))
        obs_list, info_list = map(list, zip(*results))

        obs_list = [o for o, keep in zip(obs_list, valid_mask) if keep]
        info_list = [i for i, keep in zip(info_list, valid_mask) if keep]

        self._step_counts[:] = 0
        return obs_list, info_list

    def step(self, actions: List[str], text_actions: List[str]):
        if len(actions) > self.batch_size:
            raise ValueError(f"Got {len(actions)} actions, but env has batch_size={self.batch_size}")

        pad_n = self.batch_size - len(actions)
        padded_actions = list(actions) + [""] * pad_n
        valid_mask = [True] * len(actions) + [False] * pad_n

        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_step, env, act, text_acts)
            for env, act, text_acts in zip(self.envs, padded_actions, text_actions)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))
        obs_list, reward_list, done_list, info_list = map(list, zip(*results))

        for i in range(self.batch_size):
            if not valid_mask[i]:
                continue
            self._step_counts[i] += 1
            if self._step_counts[i] >= self.max_steps and not done_list[i]:
                done_list[i] = True

        obs_list = [o for o, keep in zip(obs_list, valid_mask) if keep]
        reward_list = [r for r, keep in zip(reward_list, valid_mask) if keep]
        done_list = [d for d, keep in zip(done_list, valid_mask) if keep]
        info_list = [i for i, keep in zip(info_list, valid_mask) if keep]

        return obs_list, reward_list, done_list, info_list

    def close(self):
        if getattr(self, "_closed", False):
            return
        for env in self.envs:
            env.close()
        self._executor.shutdown(wait=True)
        if hasattr(self, '_loop') and self._loop is not None and not self._loop.is_closed():
            self._loop.close()
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_cli_sandbox_envs(
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    is_train: bool = True,
    env_config=None,
):
    return CLISandboxMultiProcessEnv(
        seed=seed, env_num=env_num, group_n=group_n,
        is_train=is_train, env_config=env_config,
    )
