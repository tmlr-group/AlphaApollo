# Copyright 2026 TMLR Group
# Apache License 2.0
import asyncio
import concurrent.futures
from typing import Any, Dict, List

import numpy as np
from omegaconf import DictConfig

from alphaapollo.core.environments.rltf.env import RLTFMathEnv, RLTFMedicalEnv
from alphaapollo.core.environments.rltf.env_manager import RLTFEnvironmentManager
from alphaapollo.core.environments.rltf.judge import RLTFJudge


class RLTFBatchedEnv:
    """Thread-pool batched wrapper for RLTF two-stage envs.

    Each env instance handles one trajectory. The batched env mirrors the
    interface of InformalMathTrainingMultiProcessEnv so it works with the
    existing TrajectoryCollector / RLTFEnvironmentManager plumbing.

    Importantly, it surfaces `turn_idx` at the TOP LEVEL of each info dict
    (not buried inside tool_infos) so rollout_loop.py can propagate it into
    batch.non_tensor_batch['turn_idx'].
    """

    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        env_config: DictConfig,
        domain: str,
    ) -> None:
        self.batch_size = env_num * max(group_n, 1)
        self._rng = np.random.RandomState(seed)
        # max_steps = 2 base turns (y1, y2) + tool turns within each stage
        max_tool_steps = int(getattr(env_config, "max_tool_steps_per_stage", 0))
        self.max_steps = 2 + 2 * max_tool_steps

        if domain == "math":
            cls = RLTFMathEnv
        elif domain == "medical":
            cls = RLTFMedicalEnv
        else:
            raise ValueError(f"Unknown RLTF domain {domain!r}")

        self.envs = [cls(env_config) for _ in range(self.batch_size)]
        max_workers = min(self.batch_size, 256)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

    # -----------------------------------------------------------------------

    def _sync_reset(self, env, kwargs: Dict) -> tuple:
        extras = {
            "question":     kwargs.get("question", ""),
            "ground_truth": kwargs.get("ground_truth", ""),
            "data_source":  kwargs.get("data_source", "unknown"),
            "format":       kwargs.get("format", "open_ended"),
            "domain":       kwargs.get("domain", "math"),
        }
        env.reset(extras)
        obs = extras["question"]
        info = {"data_source": extras["data_source"]}
        return obs, info

    def _sync_step(self, env, action: str, text_action: str) -> tuple:
        out = env.step(action, text_action)
        meta = out.get("metadata", {}) or {}

        obs_list = out.get("observations", [])
        obs = "" if not obs_list else obs_list[0].get("content", "")

        reward = float(out.get("reward", 0.0))
        done   = bool(out.get("done", True))

        # Surface turn_idx at the top level so rollout_loop.py picks it up
        _tool_calling = bool(meta.get("tool_calling", False))
        info = {
            "turn_idx":        int(meta.get("turn_idx", 0)),
            "data_source":     str(meta.get("data_source", "unknown")),
            "tool_calling":    _tool_calling,
            # `obs` is the raw tool response text on tool-call steps; expose it
            # here so rollout_loop.py can store it in batch.non_tensor_batch
            # ["tool_response"] for Tool-FM auxiliary loss construction.
            "tool_response":   obs if _tool_calling else "",
            "won":             bool(done and reward > 0.0),
            "y1_correct":      bool(meta.get("y1_correct", False)),
            "y2_correct":      bool(meta.get("y2_correct", False)),
        }
        return obs, reward, done, info

    # -----------------------------------------------------------------------

    def reset(self, kwargs: List[Dict]):
        n = len(kwargs)
        if n > self.batch_size:
            raise ValueError(f"Got {n} kwargs but batch_size={self.batch_size}")
        pad_n = self.batch_size - n
        dummy_kw = {"question": "", "ground_truth": "", "data_source": "unknown"}
        padded = list(kwargs) + [dummy_kw] * pad_n
        valid_mask = [True] * n + [False] * pad_n

        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_reset, env, kw)
            for env, kw in zip(self.envs, padded)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))
        obs_list, info_list = map(list, zip(*results))

        obs_list  = [o for o, keep in zip(obs_list,  valid_mask) if keep]
        info_list = [i for i, keep in zip(info_list, valid_mask) if keep]
        return obs_list, info_list

    def step(self, actions: List[str], text_actions: List[str]):
        n = len(actions)
        pad_n = self.batch_size - n
        padded_actions = list(actions) + [""] * pad_n
        padded_text    = list(text_actions) + [""] * pad_n
        valid_mask = [True] * n + [False] * pad_n

        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_step, env, act, txt)
            for env, act, txt in zip(self.envs, padded_actions, padded_text)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))
        obs_list, reward_list, done_list, info_list = map(list, zip(*results))

        obs_list    = [o for o, keep in zip(obs_list,    valid_mask) if keep]
        reward_list = [r for r, keep in zip(reward_list, valid_mask) if keep]
        done_list   = [d for d, keep in zip(done_list,   valid_mask) if keep]
        info_list   = [i for i, keep in zip(info_list,   valid_mask) if keep]
        return obs_list, reward_list, done_list, info_list

    def close(self):
        if getattr(self, "_closed", False):
            return
        for env in self.envs:
            env.close()
        self._executor.shutdown(wait=True)
        if hasattr(self, "_loop") and not self._loop.is_closed():
            self._loop.close()
        self._closed = True


# ---------------------------------------------------------------------------
# Factory + projection
# ---------------------------------------------------------------------------

def build_rltf_envs(seed: int, env_num: int, group_n: int, env_config, domain: str):
    return RLTFBatchedEnv(
        seed=seed,
        env_num=env_num,
        group_n=max(group_n, 1),
        env_config=env_config,
        domain=domain,
    )


def rltf_projection(text_actions: List[str]):
    """Identity projection — RLTF envs consume raw model output directly."""
    return text_actions, [1] * len(text_actions)
