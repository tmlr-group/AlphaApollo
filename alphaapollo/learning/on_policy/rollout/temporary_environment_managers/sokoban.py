# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

"""TEMPORARY COMPATIBILITY Sokoban manager.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step().
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from omegaconf import OmegaConf

from alphaapollo.common.environment.sokoban.prompts import (
    SOKOBAN_TEMPLATE,
    SOKOBAN_TEMPLATE_NO_HIS,
    SOKOBAN_VISUAL_TEMPLATE,
)
from alphaapollo.learning.on_policy.rollout.temporary_environment_batch_adapter import (
    TemporaryEnvironmentManagerBase,
    to_numpy,
)
from alphaapollo.learning.on_policy.rollout.temporary_environment_memory import SimpleMemory


class TemporarySokobanEnvironmentManager(TemporaryEnvironmentManagerBase):
    ACTION_LOOKUP = {0: "Still", 1: "Up", 2: "Down", 3: "Left", 4: "Right"}

    def __init__(self, envs, projection_f, config):
        self.is_multi_modal = envs.mode == "rgb_array"
        self.memory = SimpleMemory()
        self.previous_text_obs = []
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs=None):
        observations, infos = self.envs.reset(kwargs=kwargs)
        self.memory.reset(batch_size=len(infos))
        if self.is_multi_modal:
            images = np.asarray(observations)
            self.previous_text_obs = self.envs.render(mode="tiny_rgb_array")
            return {
                "text": [SOKOBAN_VISUAL_TEMPLATE] * len(infos),
                "image": images,
                "anchor": images,
            }, infos
        self.previous_text_obs = list(observations)
        return {
            "text": self.build_text_obs(observations, init=True),
            "image": None,
            "anchor": list(observations),
        }, infos

    def step(self, text_actions: Sequence[str]):
        require_think = OmegaConf.select(self.config, "env.sokoban.require_think")
        actions, valids, response_format_valids, env_action_valids = self.projection_f(
            text_actions,
            require_think=bool(True if require_think is None else require_think),
            return_validity_details=True,
        )
        observations, rewards, dones, infos = self.envs.step(actions)
        self.memory.store(
            {
                "text_obs": self.previous_text_obs,
                "action": [self.ACTION_LOOKUP[action] for action in actions],
            }
        )
        for index, info in enumerate(infos):
            env_action_valid = bool(env_action_valids[index]) and bool(
                info.get("action_is_effective", True)
            )
            combined_valid = bool(response_format_valids[index]) and env_action_valid
            info["is_action_valid"] = to_numpy(combined_valid)
            info["is_response_format_valid"] = to_numpy(response_format_valids[index])
            info["is_env_action_valid"] = to_numpy(env_action_valid)
        if self.is_multi_modal:
            images = np.asarray(observations)
            self.previous_text_obs = self.envs.render(mode="tiny_rgb_array")
            next_observations = {
                "text": [SOKOBAN_VISUAL_TEMPLATE] * len(infos),
                "image": images,
                "anchor": images,
            }
        else:
            self.previous_text_obs = list(observations)
            next_observations = {
                "text": self.build_text_obs(observations),
                "image": None,
                "anchor": list(observations),
            }
        return next_observations, to_numpy(rewards), to_numpy(dones), infos

    def build_text_obs(self, text_obs: Sequence[str], *, init: bool = False) -> list[str]:
        history_length = int(getattr(self.config.env, "history_length", 0))
        contexts = [""] * len(text_obs)
        valid_lengths = [0] * len(text_obs)
        if not init and history_length > 0:
            contexts, valid_lengths = self.memory.fetch(
                history_length,
                obs_key="text_obs",
                action_key="action",
            )
        prompts = []
        for index, observation in enumerate(text_obs):
            if init or history_length <= 0:
                prompts.append(SOKOBAN_TEMPLATE_NO_HIS.format(current_observation=observation))
            else:
                prompts.append(
                    SOKOBAN_TEMPLATE.format(
                        step_count=len(self.memory[index]),
                        history_length=valid_lengths[index],
                        action_history=contexts[index],
                        current_step=len(self.memory[index]) + 1,
                        current_observation=observation,
                    )
                )
        return prompts

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success: defaultdict):
        for step_index in reversed(range(len(total_batch_list[batch_idx]))):
            if not total_batch_list[batch_idx][step_index]["active_masks"]:
                continue
            success["success_rate"].append(
                float(total_infos[batch_idx][step_index].get("won", False))
            )
            return
