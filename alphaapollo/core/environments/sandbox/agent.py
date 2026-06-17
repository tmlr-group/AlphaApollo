"""CLIAgent: the OpenClaw CLI agent loop.

CLIAgent connects to an OpenAI-compatible vLLM endpoint (AlphaApollo's
ray_serve_llm.py) and runs a multi-turn bash session against a BaseEnv.

The agent:
- Maintains a rolling conversation history of {cmd, stdout, stderr} turns
- Uses a sliding window to stay within context limits
- Terminates when max_steps exceeded, agent outputs [DONE], or oracle returns True
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from alphaapollo.core.environments.sandbox.base_env import BaseEnv, EnvResult, TaskInstance

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a CLI agent solving programming and system tasks in a bash environment.

You will receive a task description. At each step, output EXACTLY ONE bash command to execute.
Do NOT include explanation, markdown, or code blocks — output only the raw bash command.

When the task is complete, output: [DONE]

Rules:
- Output one bash command per turn
- Commands are executed in a stateful shell session (cd, export, etc. persist)
- Check your work before outputting [DONE]
"""


@dataclass
class TrajectoryStep:
    """A single step in a trajectory: command + environment response."""

    cmd: str
    stdout: str
    stderr: str
    exit_code: int


@dataclass
class TrajectoryResult:
    """Result of running CLIAgent on a task."""

    task_id: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    terminated_by: str = "max_steps"  # "max_steps" | "done_signal" | "oracle" | "error"
    total_steps: int = 0


class CLIAgent:
    """OpenClaw CLI agent that runs bash commands in a BaseEnv.

    Args:
        base_url: vLLM OpenAI-compatible endpoint. Defaults to localhost:8000.
        model_name: Model name for vLLM. Defaults to 'qwen2.5-7b-instruct'.
        api_key: API key (vLLM doesn't require real key). Defaults to 'EMPTY'.
        max_steps: Maximum number of action steps before forced termination.
        window_k: Sliding window size — keep last K exchange pairs in context.
        temperature: LLM sampling temperature.
        max_tokens: Max tokens for LLM response.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model_name: str = "qwen2.5-7b-instruct",
        api_key: str = "EMPTY",
        max_steps: int = 20,
        window_k: int = 10,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore[import]
        except ImportError as exc:
            raise ImportError("openai package required: pip install openai") from exc

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=3,
            timeout=300.0,
        )
        self._model_name = model_name
        self._max_steps = max_steps
        self._window_k = window_k
        self._temperature = temperature
        self._max_tokens = max_tokens

    def run(
        self,
        task: TaskInstance,
        env: BaseEnv,
        oracle_fn: Optional[callable] = None,
    ) -> TrajectoryResult:
        """Run the agent on a task until a termination condition is met.

        Args:
            task: TaskInstance describing the task.
            env: BaseEnv to execute commands in.
            oracle_fn: Optional callable(env) -> bool for external termination.
                       If it returns True, the agent stops with terminated_by='oracle'.

        Returns:
            TrajectoryResult with all steps and termination reason.
        """
        result = TrajectoryResult(task_id=task.task_id)

        # Build task description message as JSON struct
        task_json = json.dumps({
            "task_id": task.task_id,
            "task_description": task.task_description,
            "benchmark": task.benchmark,
            "metadata": {k: v for k, v in task.metadata.items() if k != "_raw_task"},
        }, indent=2)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task:\n{task_json}"},
        ]

        for step_idx in range(self._max_steps):
            # Get action from LLM using sliding window
            windowed = self._apply_window(messages)
            try:
                response = self._client.chat.completions.create(
                    model=self._model_name,
                    messages=windowed,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    n=1,
                )
                action = response.choices[0].message.content.strip()
            except Exception as exc:  # noqa: BLE001
                logger.error("LLM call failed at step %d: %s", step_idx, exc)
                result.terminated_by = "error"
                break

            # Check [DONE] termination
            if "[DONE]" in action:
                logger.info("Agent signaled [DONE] at step %d for task %s", step_idx, task.task_id)
                result.terminated_by = "done_signal"
                result.total_steps = step_idx
                break

            # Execute in environment
            env_result: EnvResult = env.execute(action)

            # Record step
            traj_step = TrajectoryStep(
                cmd=action,
                stdout=env_result.stdout,
                stderr=env_result.stderr,
                exit_code=env_result.exit_code,
            )
            result.steps.append(traj_step)

            # Build observation message
            obs_content = (
                f"exit_code: {env_result.exit_code}\n"
                f"stdout: {env_result.stdout}\n"
                f"stderr: {env_result.stderr}"
            )
            messages.append({"role": "assistant", "content": action})
            messages.append({"role": "user", "content": obs_content})

            logger.debug("Step %d/%d: cmd=%r exit_code=%d", step_idx + 1, self._max_steps, action[:80], env_result.exit_code)

            # Check oracle termination
            if oracle_fn is not None:
                try:
                    if oracle_fn(env):
                        logger.info("Oracle confirmed task %s solved at step %d", task.task_id, step_idx)
                        result.terminated_by = "oracle"
                        result.total_steps = step_idx + 1
                        break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Oracle call failed: %s", exc)
        else:
            result.terminated_by = "max_steps"
            result.total_steps = self._max_steps

        if result.total_steps == 0:
            result.total_steps = len(result.steps)

        return result

    def _apply_window(self, messages: list[dict]) -> list[dict]:
        """Apply sliding window to message history.

        Keeps:
        - messages[0]: system prompt (always)
        - messages[1]: task description (always)
        - Last window_k exchange pairs (each pair = 2 messages: assistant + user)
        """
        fixed = messages[:2]  # system + task description
        history = messages[2:]
        # Each exchange = 2 messages (action + observation)
        max_history = self._window_k * 2
        windowed_history = history[-max_history:] if len(history) > max_history else history
        return fixed + windowed_history
