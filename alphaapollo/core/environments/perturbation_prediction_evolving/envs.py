from copy import deepcopy
from typing import Dict, List

import gymnasium as gym
import numpy as np
from omegaconf import DictConfig


class PerturbationPredictionEvolvingMultiProcessEnv(gym.Env):
    """Batch wrapper for PerturbationPredictionEvolvingEnv.

    Mirrors the circle packing wrapper while carrying file paths and dataset
    metadata needed by the perturbation prediction checker.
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

        from alphaapollo.core.environments.perturbation_prediction_evolving.env import (
            PerturbationPredictionEvolvingEnv,
        )

        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.is_train = is_train
        self.max_steps = int(env_config.max_steps)

        self._rng = np.random.RandomState(seed)

        task_cfg = env_config.perturbation_prediction_evolving
        self.envs = []
        for _ in range(self.batch_size):
            cfg_i = deepcopy(task_cfg)
            self.envs.append(PerturbationPredictionEvolvingEnv(cfg_i))

        self._step_counts = np.zeros(self.batch_size, dtype=int)
        self._intermediate_emitted_cumsum = np.zeros(self.batch_size, dtype=float)

    def _sync_reset(self, env, kwargs):
        # Detect padding/dummy slots produced by reset() below. Real problems
        # always carry non-empty paths; padded entries leave them as "" and
        # would otherwise trip env.reset()'s required-fields check. Skip the
        # reset entirely so the dummy is a no-op; valid_mask filters it out
        # before any caller sees it.
        is_dummy = not (
            kwargs.get("train_h5ad")
            and kwargs.get("test_h5ad")
            and kwargs.get("id_map_csv")
        )
        if is_dummy:
            return "", {
                "data_source": kwargs.get(
                    "data_source", "openproblems/perturbation_prediction"
                ),
                "is_dummy": True,
            }

        extras = {
            "question": kwargs.get("question", ""),
            "train_h5ad": kwargs.get("train_h5ad", ""),
            "test_h5ad": kwargs.get("test_h5ad", ""),
            "id_map_csv": kwargs.get("id_map_csv", ""),
            "dataset_summary_path": kwargs.get("dataset_summary_path", ""),
            "output_dir": kwargs.get("output_dir", ""),
            "target_layer": kwargs.get("target_layer", "clipped_sign_log10_pval"),
            "prediction_layer": kwargs.get("prediction_layer", "prediction"),
            "reward_metric": kwargs.get("reward_metric", "mean_rowwise_pearson"),
            "require_obs_names": kwargs.get("require_obs_names", True),
            "strict_finite": kwargs.get("strict_finite", True),
            "use_debug": kwargs.get("use_debug", False),
            "n_train_obs": kwargs.get("n_train_obs", 0),
            "n_test_obs": kwargs.get("n_test_obs", 0),
            "n_genes": kwargs.get("n_genes", 0),
            "max_steps": self.max_steps,
            "data_source": kwargs.get("data_source", "openproblems/perturbation_prediction"),
            "policy_solution": kwargs.get("policy_solution", None),
            "previous_solutions": kwargs.get("previous_solutions", None),
        }
        env.reset(extras)

        if kwargs.get("policy_solution", None) is not None:
            obs = extras["policy_solution"]
        elif kwargs.get("previous_solutions", None) is not None:
            obs = extras.get("previous_solutions", "") + "\n" + env.question
        else:
            obs = env.question

        info = {
            "data_source": extras["data_source"],
            "use_debug": extras["use_debug"],
            "n_train_obs": extras["n_train_obs"],
            "n_test_obs": extras["n_test_obs"],
            "n_genes": extras["n_genes"],
        }
        return obs, info

    def _sync_step(self, env, action: str, text_actions: str = None):
        out = env.step(action, text_actions)
        try:
            obs = out["observations"]
            obs = "" if len(obs) == 0 or obs[0] is None else obs[0]["content"].strip()
            reward = out["reward"]
            done = out["done"]
        except Exception as exc:
            print(f"Error in step: {exc}, action: {action}")
            print(f"text_actions: {text_actions}")
            print(f"out: {out}")
            raise Exception(f"Error in step: {exc}, action: {action}") from exc

        info = out.get("metadata", [])
        info = {"tool_infos": info}
        info["postprocessed_action"] = out.get("postprocessed_action")
        info["won"] = bool(done and reward > 0.0)

        if isinstance(out.get("metadata"), dict):
            checker_result = out["metadata"].get("checker_result")
            if checker_result is not None:
                info["checker_result"] = checker_result
                info["score"] = out["metadata"].get("score", reward)
                info["valid"] = out["metadata"].get("valid", False)
        elif isinstance(out.get("metadata"), list):
            for item in out["metadata"]:
                if isinstance(item, dict) and item.get("checker_result") is not None:
                    info["checker_result"] = item["checker_result"]
                    info["score"] = item.get("score", reward)
                    info["valid"] = item.get("valid", False)
                    break

        return obs, reward, done, info

    def reset(self, kwargs: List[Dict]):
        if len(kwargs) > self.batch_size:
            raise ValueError(
                f"Got {len(kwargs)} kwarg dicts, but the env was initialised "
                f"with total_envs={self.batch_size}"
            )

        pad_n = self.batch_size - len(kwargs)
        dummy_kw = {
            "question": "",
            "train_h5ad": "",
            "test_h5ad": "",
            "id_map_csv": "",
            "max_steps": self.max_steps,
            "data_source": "openproblems/perturbation_prediction",
        }

        padded_kwargs = list(kwargs) + [dummy_kw] * pad_n
        valid_mask = [True] * len(kwargs) + [False] * pad_n

        # Keep this wrapper synchronous. The checker reads h5ad files through
        # h5py/anndata, which is safer outside a ThreadPoolExecutor.
        results = [
            self._sync_reset(env, kw)
            for env, kw in zip(self.envs, padded_kwargs)
        ]

        obs_list, info_list = map(list, zip(*results))
        obs_list = [o for o, keep in zip(obs_list, valid_mask) if keep]
        info_list = [i for i, keep in zip(info_list, valid_mask) if keep]

        self._step_counts[:] = 0
        self._intermediate_emitted_cumsum[:] = 0.0

        return obs_list, info_list

    def step(self, actions: List[str], text_actions: List[str]):
        if len(actions) > self.batch_size:
            raise ValueError(
                f"Got {len(actions)} actions, but the env was initialized "
                f"with total_envs={self.batch_size}"
            )

        pad_n = self.batch_size - len(actions)
        padded_actions = list(actions) + [""] * pad_n
        padded_text_actions = list(text_actions) + [""] * pad_n
        valid_mask = [True] * len(actions) + [False] * pad_n

        results = [
            self._sync_step(env, act, text_acts)
            for env, act, text_acts in zip(self.envs, padded_actions, padded_text_actions)
        ]

        obs_list, reward_list, done_list, info_list = map(list, zip(*results))

        for i in range(self.batch_size):
            if not valid_mask[i]:
                continue
            self._step_counts[i] += 1
            if self._step_counts[i] >= self.max_steps and not done_list[i]:
                done_list[i] = True
                reward_list[i] = float(reward_list[i])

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
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_perturbation_prediction_evolving_envs(
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    is_train: bool = True,
    env_config=None,
):
    return PerturbationPredictionEvolvingMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        is_train=is_train,
        env_config=env_config,
    )
