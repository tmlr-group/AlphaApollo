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

"""MedicalTrainingEnv: multi-turn medical RL environment.

Inherits from BaseTextEnv. Dispatches three medical tool tags
(<med_search>, <drug_kb>, <guideline_search>). Scores answers via
MedicalAnswerVerifier supporting MCQ and Open-Ended formats.

NOTE: Do NOT subclass InformalMathTrainingEnv — that class calls
self.tool_group.set_ground_truth() which MedicalToolGroup does not have.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import DictConfig

from alphaapollo.core.environments.informal_math_training.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
)

TOOL_PATTERNS = [
    ("med_search",       r"<med_search>(.*?)</med_search>"),
    ("drug_kb",          r"<drug_kb>(.*?)</drug_kb>"),
    ("guideline_search", r"<guideline_search>(.*?)</guideline_search>"),
]

TOOL_GROUP_NAME = "MedicalToolGroup"


class MedicalTrainingEnv(BaseTextEnv):
    """Multi-turn medical RL environment with three retrieval tools."""

    def __init__(self, env_config: DictConfig) -> None:
        super().__init__()

        # Lazy import to avoid triggering ray/verl at module import time
        from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup

        tool_config = {
            "enable_med_search":           getattr(env_config, "enable_med_search", True),
            "enable_drug_kb":              getattr(env_config, "enable_drug_kb", True),
            "enable_guideline_search":     getattr(env_config, "enable_guideline_search", True),
            "med_search_index_path":       getattr(env_config, "med_search_index_path", ""),
            "guideline_search_index_path": getattr(env_config, "guideline_search_index_path", ""),
            "drug_kb_path":                getattr(env_config, "drug_kb_path", ""),
            "rag_server_url":              getattr(env_config, "rag_server_url", "") or "",
        }
        self._env_config = env_config
        self.tool_group = MedicalToolGroup(tool_config=tool_config)
        self.init_tool_groups([self.tool_group])

    def reset(self, extras: Optional[Dict[str, Any]] = None) -> None:
        extras = extras or {}
        for key in ["question", "ground_truth"]:
            assert key in extras, f"{key} is required in extras"

        self.question = extras["question"]
        self.ground_truth = extras["ground_truth"]
        self.fmt = extras.get("format", "mcq")       # "mcq" or "open_ended"
        self.max_steps = extras.get("max_steps", 5)
        self.data_source = extras.get("data_source", "unknown")

        self.chat_history: ConversationType = []
        self.done = False
        self.turns = 0

    def _parse_action(self, action: str) -> List[Tuple[Optional[str], Optional[str]]]:
        tool_calls = []
        for tool_name, pattern in TOOL_PATTERNS:
            if f"<{tool_name}>" in action and f"</{tool_name}>" in action:
                match = re.search(pattern, action, re.DOTALL)
                if match:
                    tool_calls.append((tool_name, match.group(1).strip()))
        return tool_calls if tool_calls else [(None, None)]

    def _execute_tool(self, tool_group_name: str, tool_name: str, tool_inputs: Any) -> str:
        tool_output = super()._execute_tool(tool_group_name, tool_name, tool_inputs)
        text_result = tool_output.get("text_result", "")
        return "\n<tool_response>" + text_result + "</tool_response>\n"

    def _is_done(self, tool_calls: List[Tuple[Optional[str], Optional[str]]]) -> bool:
        if self.turns >= self.max_steps:
            return True
        if not tool_calls or all(tc == (None, None) for tc in tool_calls):
            return True
        return False

    def _get_reward(self, done: bool) -> float:
        if not done:
            return 0.0

        # Lazy import — keeps module importable without ray
        from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

        chat_str = "".join(
            item.get("text_actions", "") if isinstance(item.get("text_actions"), str)
            else item.get("content", "")
            for item in self.chat_history
            if item.get("role") == "assistant"
        )

        verifier = MedicalAnswerVerifier(
            fmt=self.fmt,
            enable_llm_judge=getattr(self._env_config, "enable_llm_judge", False),
            vllm_cfg=getattr(self._env_config, "vllm", None),
            enable_local_verifier=getattr(self._env_config, "enable_local_verifier", False),
            verifier_cfg=getattr(self._env_config, "verifier", None),
        )
        return verifier.score(chat_str, self.ground_truth)

    def step(self, action: Any, text_actions: Any = None) -> BaseTextEnvStepOutput:
        self.turns += 1
        self.chat_history.append({
            "role": "assistant",
            "content": action,
            "text_actions": text_actions if text_actions is not None else action,
        })

        raw_action = text_actions if isinstance(text_actions, str) else action
        tool_calls = self._parse_action(raw_action)

        self.done = self._is_done(tool_calls)
        reward = self._get_reward(self.done)

        if self.done:
            return BaseTextEnvStepOutput(
                observations=[],
                reward=reward,
                done=self.done,
                metadata={"data_source": self.data_source, "tool_calling": False},
                postprocessed_action=action,
            )

        observations = []
        tool_infos = []

        for tool_call in tool_calls:
            tool_name, tool_input = tool_call
            observation = None
            tool_info = None

            if tool_name is not None:
                if tool_name == "med_search":
                    observation = self._execute_tool(
                        TOOL_GROUP_NAME, "med_search", {"query": tool_input}
                    )
                elif tool_name == "drug_kb":
                    observation = self._execute_tool(
                        TOOL_GROUP_NAME, "drug_kb", {"query": tool_input}
                    )
                elif tool_name == "guideline_search":
                    observation = self._execute_tool(
                        TOOL_GROUP_NAME, "guideline_search", {"query": tool_input}
                    )

                tool_info = {
                    "tool_calling": True,
                    "tool_group": TOOL_GROUP_NAME,
                    "tool_name": tool_name,
                    "tool_input": tool_input,
                    "tool_response": observation if observation is not None else "",
                    "data_source": self.data_source,
                }

            if observation is not None:
                new_obs = {"role": "user", "content": observation, "text_actions": text_actions}
                self.chat_history.append(new_obs)
            else:
                new_obs = None

            if tool_info is None:
                tool_info = {
                    "tool_calling": False,
                    "tool_group": TOOL_GROUP_NAME,
                    "tool_name": None,
                    "tool_input": None,
                    "data_source": self.data_source,
                }

            observations.append(new_obs)
            tool_infos.append(tool_info)

        return BaseTextEnvStepOutput(
            observations=observations,
            reward=reward,
            done=self.done,
            metadata=tool_infos,
            postprocessed_action=action,
        )
