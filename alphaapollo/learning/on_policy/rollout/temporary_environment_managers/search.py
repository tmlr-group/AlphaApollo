# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

"""TEMPORARY COMPATIBILITY Search manager.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step().
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.environment.search.prompts import SEARCH_TEMPLATE, SEARCH_TEMPLATE_NO_HIS
from alphaapollo.learning.on_policy.rollout.temporary_environment_batch_adapter import (
    TemporaryEnvironmentManagerBase,
    to_numpy,
)
from alphaapollo.learning.on_policy.rollout.temporary_environment_memory import SearchMemory


class TemporarySearchEnvironmentManager(TemporaryEnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SearchMemory()
        self.tasks: list[str] = []
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs: Sequence[Mapping[str, Any]] | None = None):
        observations, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = list(observations)
        self.memory.reset(batch_size=len(observations))
        return {
            "text": self.build_text_obs(init=True),
            "image": None,
            "anchor": list(observations),
        }, infos

    def step(self, text_actions: Sequence[str]):
        actions, valids, response_format_valids, env_action_valids = self.projection_f(
            text_actions,
            return_validity_details=True,
        )
        observations, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({"search": actions, "information": observations})
        for index, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[index])
            info["is_response_format_valid"] = to_numpy(response_format_valids[index])
            info["is_env_action_valid"] = to_numpy(env_action_valids[index])
        return (
            {
                "text": self.build_text_obs(),
                "image": None,
                "anchor": list(observations),
            },
            to_numpy(rewards),
            to_numpy(dones),
            infos,
        )

    def build_text_obs(self, *, init: bool = False) -> list[str]:
        history_length = int(getattr(self.config.env, "history_length", 0))
        contexts = [""] * len(self.tasks)
        if not init and history_length > 0:
            contexts, _ = self.memory.fetch(
                history_length,
                obs_key="information",
                action_key="search",
            )
        prompts = []
        for index, task in enumerate(self.tasks):
            if init or history_length <= 0:
                prompts.append(SEARCH_TEMPLATE_NO_HIS.format(task_description=task))
            else:
                prompts.append(
                    SEARCH_TEMPLATE.format(
                        task_description=task,
                        memory_context=contexts[index],
                        step_count=len(self.memory[index]),
                    )
                )
        return prompts

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success: defaultdict):
        for step_index in reversed(range(len(total_batch_list[batch_idx]))):
            if not total_batch_list[batch_idx][step_index]["active_masks"]:
                continue
            info = total_infos[batch_idx][step_index]
            won = float(info.get("won", False))
            source = str(info.get("data_source", "search"))
            success["success_rate"].append(won)
            success[f"{source}_success_rate"].append(won)
            return
