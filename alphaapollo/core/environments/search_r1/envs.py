# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Vectorised wrapper for SearchR1TrainingEnv.

Structurally identical to MedicalTrainingMultiProcessEnv, minus the medical
specific ``format`` / verifier plumbing. We still pad short batches to
``env_num * group_n`` so Ray's batching assumptions hold.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
from copy import deepcopy
from typing import Any, Dict, List

import gymnasium as gym
import numpy as np
from omegaconf import DictConfig


class SearchR1MultiProcessEnv(gym.Env):
    """Vectorised wrapper exposing a uniform (reset / step) interface.

    - env_num      : Number of groups (logical sharding; external API compat).
    - group_n      : Number of envs per group.
    - total_envs   : env_num * group_n.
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

        # Lazy import to avoid triggering ray / verl at module import time.
        from alphaapollo.core.environments.search_r1.env import SearchR1TrainingEnv

        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.is_train = is_train
        self.max_steps = env_config.max_steps

        self._rng = np.random.RandomState(seed)

        sr1_cfg = env_config.search_r1
        self.envs = [SearchR1TrainingEnv(deepcopy(sr1_cfg)) for _ in range(self.batch_size)]

        max_workers = min(self.batch_size, 256)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        self._step_counts = np.zeros(self.batch_size, dtype=int)
        self._intermediate_emitted_cumsum = np.zeros(self.batch_size, dtype=float)

    # --------------------------------------------------------------
    # Per-env helpers (run on thread-pool workers)
    # --------------------------------------------------------------
    def _sync_reset(self, env, kwargs):
        extras = {
            "question":     kwargs["question"],
            "ground_truth": kwargs["ground_truth"],
            "max_steps":    self.max_steps,
            "data_source":  kwargs.get("data_source", "unknown"),
            "method":       kwargs.get("method", "em"),
        }
        env.reset(extras)
        obs = extras["question"]
        info = {"data_source": kwargs.get("data_source", "unknown")}
        return obs, info

    def _sync_step(self, env, action: str, text_actions: List[str] = None):
        out = env.step(action, text_actions)

        obs = out["observations"]
        obs = "" if len(obs) == 0 else obs[0]["content"].strip()
        reward = out["reward"]
        done = out["done"]

        metadata = out.get("metadata", [])
        info = {"tool_infos": metadata}
        info["postprocessed_action"] = out.get("postprocessed_action")
        info["won"] = bool(done and reward > 0.0)
        _tool_calling = any(
            ti.get("tool_calling", False) if isinstance(ti, dict) else False
            for ti in (metadata if isinstance(metadata, list) else [metadata])
        )
        info["tool_response"] = obs if _tool_calling else ""
        return obs, reward, done, info

    # --------------------------------------------------------------
    # Public reset / step (batched)
    # --------------------------------------------------------------
    def reset(self, kwargs: List[Dict]):
        if len(kwargs) > self.batch_size:
            raise ValueError(
                f"Got {len(kwargs)} kwarg dicts, but env has total_envs={self.batch_size}"
            )

        pad_n = self.batch_size - len(kwargs)
        dummy_kw = {
            "question":     "",
            "ground_truth": {"target": [""]},
            "max_steps":    self.max_steps,
            "data_source":  "unknown",
            "method":       "em",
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
        self._intermediate_emitted_cumsum[:] = 0.0

        return obs_list, info_list

    def step(self, actions: List[str], text_actions: List[str]):
        if len(actions) > self.batch_size:
            raise ValueError(
                f"Got {len(actions)} actions, but env has total_envs={self.batch_size}"
            )

        pad_n = self.batch_size - len(actions)
        padded_actions = list(actions) + [""] * pad_n
        valid_mask = [True] * len(actions) + [False] * pad_n

        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_step, env, act, ta)
            for env, act, ta in zip(self.envs, padded_actions, text_actions)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))

        obs_list, reward_list, done_list, info_list = map(list, zip(*results))

        for i in range(self.batch_size):
            if not valid_mask[i]:
                continue
            self._step_counts[i] += 1
            if self._step_counts[i] >= self.max_steps and not done_list[i]:
                done_list[i] = True

        obs_list    = [o for o, keep in zip(obs_list, valid_mask) if keep]
        reward_list = [r for r, keep in zip(reward_list, valid_mask) if keep]
        done_list   = [d for d, keep in zip(done_list, valid_mask) if keep]
        info_list   = [i for i, keep in zip(info_list, valid_mask) if keep]

        return obs_list, reward_list, done_list, info_list

    def close(self):
        if getattr(self, "_closed", False):
            return
        for env in self.envs:
            env.close()
        self._executor.shutdown(wait=True)
        if hasattr(self, "_loop") and self._loop and not self._loop.is_closed():
            self._loop.close()
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_search_r1_envs(
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    is_train: bool = True,
    env_config=None,
):
    return SearchR1MultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        is_train=is_train,
        env_config=env_config,
    )
