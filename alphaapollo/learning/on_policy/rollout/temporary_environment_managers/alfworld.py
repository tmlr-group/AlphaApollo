"""TEMPORARY COMPATIBILITY ALFWorld manager.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step().
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from omegaconf import OmegaConf

from alphaapollo.common.environment.alfworld.prompts import (
    ALFWORLD_TEMPLATE,
    ALFWORLD_TEMPLATE_NO_HIS,
)
from alphaapollo.common.environment.config_utils import boolean, value_or_default
from alphaapollo.learning.on_policy.rollout.temporary_environment_batch_adapter import (
    TemporaryEnvironmentManagerBase,
    to_numpy,
)
from alphaapollo.learning.on_policy.rollout.temporary_environment_memory import SimpleMemory


class TemporaryAlfWorldEnvironmentManager(TemporaryEnvironmentManagerBase):
    """Build prompts, bounded memory, and metrics around a vector ALFWorld env."""

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        self.tasks: list[str] = []
        self.previous_text_obs: list[str] = []
        self.gamefiles: list[str | None] = []
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs=None):
        text_obs, infos = self.envs.reset(kwargs=kwargs)
        self.memory.reset(batch_size=len(text_obs))
        self.previous_text_obs = list(text_obs)
        self.gamefiles = [info.get("extra.gamefile") for info in infos]
        self.tasks = [
            self._extract_task(obs, info) for obs, info in zip(text_obs, infos, strict=False)
        ]
        observations = {
            "text": self.build_text_obs(text_obs, self.envs.admissible_commands, init=True),
            "image": None,
            "anchor": list(text_obs),
        }
        return observations, infos

    def step(self, text_actions: Sequence[str]):
        configured = OmegaConf.select(self.config, "env.alfworld.require_think")
        require_think = boolean(
            value_or_default(configured, True),
            name="env.alfworld.require_think",
        )
        actions, valids, response_format_valids, env_action_valids = self.projection_f(
            text_actions,
            action_pools=self.envs.admissible_commands,
            require_think=require_think,
            return_validity_details=True,
        )
        text_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({"text_obs": self.previous_text_obs, "action": actions})
        self.previous_text_obs = list(text_obs)

        for index, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[index])
            info["is_response_format_valid"] = to_numpy(response_format_valids[index])
            info["is_env_action_valid"] = to_numpy(env_action_valids[index])
            if info.get("extra.gamefile") is None and index < len(self.gamefiles):
                info["extra.gamefile"] = self.gamefiles[index]

        observations = {
            "text": self.build_text_obs(text_obs, self.envs.admissible_commands),
            "image": None,
            "anchor": list(text_obs),
        }
        return observations, to_numpy(rewards), to_numpy(dones), infos

    @staticmethod
    def _extract_task(observation: str, info: dict[str, Any]) -> str:
        if info.get("task"):
            return str(info["task"])
        marker = "Your task is to:"
        if marker in observation:
            return observation.split(marker, 1)[1].strip()
        return observation.strip()

    def build_text_obs(
        self,
        text_obs: Sequence[str],
        admissible_actions: Sequence[Sequence[str]],
        *,
        init: bool = False,
    ) -> list[str]:
        history_length = int(getattr(self.config.env, "history_length", 0))
        memory_contexts = [""] * len(text_obs)
        valid_lengths = [0] * len(text_obs)
        if not init and history_length > 0:
            memory_contexts, valid_lengths = self.memory.fetch(
                history_length,
                obs_key="text_obs",
                action_key="action",
            )

        prompts: list[str] = []
        for index, observation in enumerate(text_obs):
            actions = [action for action in admissible_actions[index] if action != "help"]
            formatted_actions = "\n".join(f"- {action}" for action in actions)
            if init or history_length <= 0:
                prompt = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=observation,
                    admissible_actions=formatted_actions,
                )
            else:
                prompt = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[index],
                    step_count=len(self.memory[index]),
                    history_length=valid_lengths[index],
                    action_history=memory_contexts[index],
                    current_observation=observation,
                    admissible_actions=formatted_actions,
                )
            prompts.append(prompt)
        return prompts

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success: defaultdict):
        for step_index in reversed(range(len(total_batch_list[batch_idx]))):
            if not total_batch_list[batch_idx][step_index]["active_masks"]:
                continue
            info = total_infos[batch_idx][step_index]
            won = float(info.get("won", False))
            success["success_rate"].append(won)
            gamefile = str(info.get("extra.gamefile") or "")
            for task_type in (
                "pick_and_place",
                "pick_two_obj_and_place",
                "look_at_obj_in_light",
                "pick_heat_then_place_in_recep",
                "pick_cool_then_place_in_recep",
                "pick_clean_then_place_in_recep",
            ):
                if task_type in gamefile:
                    success[f"alfworld/{task_type}_success_rate"].append(won)
                    break
            return
