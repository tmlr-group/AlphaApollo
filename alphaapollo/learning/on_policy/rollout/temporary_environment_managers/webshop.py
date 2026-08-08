"""TEMPORARY COMPATIBILITY WebShop manager.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step().
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from omegaconf import OmegaConf

from alphaapollo.common.environment.config_utils import boolean, integer, value_or_default
from alphaapollo.common.environment.webshop.projection import available_action_strings
from alphaapollo.common.environment.webshop.prompts import (
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
)
from alphaapollo.learning.on_policy.rollout.temporary_environment_batch_adapter import (
    TemporaryEnvironmentManagerBase,
    to_numpy,
)
from alphaapollo.learning.on_policy.rollout.temporary_environment_memory import SimpleMemory


class TemporaryWebShopEnvironmentManager(TemporaryEnvironmentManagerBase):
    """Build bounded-history prompts and metrics for WebShop."""

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        self.tasks: list[str] = []
        self.previous_text_obs: list[str] = []
        self.available_actions: list[Mapping[str, Any]] = []
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs=None):
        observations, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = [
            self._extract_task(observation, info)
            for observation, info in zip(observations, infos, strict=False)
        ]
        formatted = [
            self._format_observation(observation, task)
            for observation, task in zip(observations, self.tasks, strict=False)
        ]
        self.previous_text_obs = formatted
        self.available_actions = [dict(info.get("available_actions") or {}) for info in infos]
        self.memory.reset(batch_size=len(formatted))
        wrapped = {
            "text": self.build_text_obs(formatted, init=True),
            "image": None,
            "anchor": list(formatted),
        }
        return wrapped, infos

    def step(self, text_actions: Sequence[str]):
        configured = OmegaConf.select(self.config, "env.webshop.require_think")
        require_think = boolean(
            value_or_default(configured, True),
            name="env.webshop.require_think",
        )
        actions, valids, response_format_valids, env_action_valids = self.projection_f(
            text_actions,
            available_actions=self.available_actions,
            require_think=require_think,
            return_validity_details=True,
        )
        observations, rewards, dones, infos = self.envs.step(actions)
        formatted = [
            self._format_observation(observation, self.tasks[index])
            for index, observation in enumerate(observations)
        ]
        self.memory.store({"text_obs": self.previous_text_obs, "action": actions})
        self.previous_text_obs = formatted
        self.available_actions = [dict(info.get("available_actions") or {}) for info in infos]
        for index, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[index])
            info["is_response_format_valid"] = to_numpy(response_format_valids[index])
            info["is_env_action_valid"] = to_numpy(env_action_valids[index])
        wrapped = {
            "text": self.build_text_obs(formatted),
            "image": None,
            "anchor": list(formatted),
        }
        return wrapped, to_numpy(rewards), to_numpy(dones), infos

    @staticmethod
    def _extract_task(observation: str, info: Mapping[str, Any]) -> str:
        if info.get("task"):
            return str(info["task"])
        parts = observation.split(" [SEP] ")
        if len(parts) >= 3 and parts[1].strip() == "Instruction:":
            return parts[2].strip()
        return observation.strip()

    @staticmethod
    def _format_observation(observation: str, task: str) -> str:
        parts = observation.split(" [SEP] ")
        try:
            task_index = parts.index(task)
        except ValueError:
            return observation
        return " [SEP] ".join(parts[task_index + 1 :]).strip()

    def build_text_obs(self, text_obs: Sequence[str], *, init: bool = False) -> list[str]:
        history_length = int(getattr(self.config.env, "history_length", 0))
        memory_contexts = [""] * len(text_obs)
        valid_lengths = [0] * len(text_obs)
        if not init and history_length > 0:
            memory_contexts, valid_lengths = self.memory.fetch(
                history_length,
                obs_key="text_obs",
                action_key="action",
            )

        max_observation_chars = integer(
            value_or_default(
                OmegaConf.select(self.config, "env.webshop.max_observation_chars"), 12000
            ),
            name="env.webshop.max_observation_chars",
            minimum=0,
        )
        max_history_chars = integer(
            value_or_default(OmegaConf.select(self.config, "env.webshop.max_history_chars"), 8000),
            name="env.webshop.max_history_chars",
            minimum=0,
        )
        prompts: list[str] = []
        for index, observation in enumerate(text_obs):
            observation = observation[:max_observation_chars]
            action_lines = available_action_strings(self.available_actions[index])
            actions = "\n".join(f"- {action}" for action in action_lines)
            if init or history_length <= 0:
                prompt = WEBSHOP_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[index],
                    current_observation=observation,
                    available_actions=actions,
                )
            else:
                prompt = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[index],
                    step_count=len(self.memory[index]),
                    history_length=valid_lengths[index],
                    action_history=""
                    if max_history_chars == 0
                    else memory_contexts[index][-max_history_chars:],
                    current_observation=observation,
                    available_actions=actions,
                )
            prompts.append(prompt)
        return prompts

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success: defaultdict):
        for step_index in reversed(range(len(total_batch_list[batch_idx]))):
            if not total_batch_list[batch_idx][step_index]["active_masks"]:
                continue
            info = total_infos[batch_idx][step_index]
            success["success_rate"].append(float(info.get("won", False)))
            success["webshop/task_score"].append(float(info.get("task_score", 0.0)))
            return
