"""Single TerminalBench environment for RL training.

Wraps core.environments.sandbox.TerminalBenchEnv for the RL training pipeline.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from alphaapollo.core.environments.informal_math_training.base_text_env import BaseTextEnv, BaseTextEnvStepOutput, ConversationType
from alphaapollo.core.environments.prompts import get_cli_benchmark_observation_template

logger = logging.getLogger(__name__)


class TerminalBenchTrainingEnv(BaseTextEnv):
    """RL training environment wrapping TerminalBenchEnv.

    Binary reward: 1.0 if check_solved() returns True, 0.0 otherwise.
    """

    def __init__(self, env_config):
        super().__init__()
        self._env_config = env_config
        self._sandbox = None
        self._task_id = None
        self._task_description = None
        self._task_dir = None
        self._raw_task = None
        self.data_source = "terminalbench"

    def reset(self, extras: Optional[Dict[str, Any]] = None) -> None:
        extras = extras or {}
        self._task_id = extras.get("task_id", "unknown")
        self._task_description = extras["question"]
        self._task_dir = extras.get("task_dir", None)
        self._raw_task = extras.get("_raw_task", None)
        self.max_steps = extras.get("max_steps", 4)
        self.data_source = extras.get("data_source", "terminalbench")

        if self._sandbox is not None:
            try:
                self._sandbox.close()
            except Exception:
                pass

        from alphaapollo.core.environments.sandbox.terminalbench_env import TerminalBenchEnv
        # TerminalBenchEnv expects a task object with path/task_dir attribute
        task_obj = self._raw_task
        if task_obj is None:
            from types import SimpleNamespace
            task_obj = SimpleNamespace(
                task_id=self._task_id,
                path=self._task_dir,
                task_dir=self._task_dir,
            )
        self._sandbox = TerminalBenchEnv(task=task_obj)

        self.chat_history: ConversationType = []
        self.done = False
        self.turns = 0

    def _parse_bash_command(self, action: str) -> Optional[str]:
        m = re.search(r"<bash_command>(.*?)</bash_command>", action, re.DOTALL)
        return m.group(1).strip() if m else None

    def _is_answer(self, action: str) -> bool:
        return bool(re.search(r"<answer>", action, re.IGNORECASE))

    def _get_reward(self, done: bool) -> float:
        if not done or self._sandbox is None:
            return 0.0
        try:
            if hasattr(self._sandbox, 'check_solved') and callable(self._sandbox.check_solved):
                return 1.0 if self._sandbox.check_solved() else 0.0
        except Exception as e:
            logger.warning("check_solved failed for %s: %s", self._task_id, e)
        return 0.0

    def step(self, action: str, text_actions=None) -> BaseTextEnvStepOutput:
        self.turns += 1
        raw_action = text_actions if isinstance(text_actions, str) else action
        self.chat_history.append({"role": "assistant", "content": raw_action, "text_actions": text_actions or raw_action})

        is_answer = self._is_answer(raw_action)
        bash_cmd = self._parse_bash_command(raw_action)

        if self.turns >= self.max_steps or is_answer or (bash_cmd is None and not is_answer):
            self.done = True
            reward = self._get_reward(self.done)
            return BaseTextEnvStepOutput(
                observations=[], reward=reward, done=True,
                metadata={"data_source": self.data_source, "tool_calling": False},
                postprocessed_action=action,
            )

        result = self._sandbox.execute(bash_cmd)
        obs_template = get_cli_benchmark_observation_template()
        observation = obs_template.format(
            stdout=result.stdout[:2000],
            stderr=result.stderr[:1000],
            exit_code=result.exit_code,
        )

        obs_msg = {"role": "user", "content": observation, "text_actions": text_actions or raw_action}
        self.chat_history.append(obs_msg)

        return BaseTextEnvStepOutput(
            observations=[obs_msg], reward=0.0, done=False,
            metadata={"data_source": self.data_source, "tool_calling": True, "tool_name": "bash"},
            postprocessed_action=action,
        )

    def close(self):
        if self._sandbox is not None:
            try:
                self._sandbox.close()
            except Exception:
                pass
            self._sandbox = None
