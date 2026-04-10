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

"""ReAct-style prompt templates for CLI benchmark RL training environments.

Defines the shared action format (<bash_command>...</bash_command>) and
observation templates used by CLISandboxEnv, TerminalBenchEnv, and PinchBenchEnv
when integrated into the RL training pipeline.

Following the verl-agent prompt pattern:
  - <think>...</think> for step-by-step reasoning
  - <bash_command>...</bash_command> for executing a bash command
  - <answer>done</answer> when the task is complete
"""

# --------------------- CLI Benchmark (ReAct) --------------------- #

CLI_BENCHMARK_TEMPLATE_NO_HIS = """
You are an expert CLI agent tasked with solving a coding/system task in a bash sandbox environment.

Your task: {question}

You have {max_steps} steps total. At each step, you may either:
1) Execute a bash command by wrapping it in <bash_command>...</bash_command> tags.
2) Submit your final answer with <answer>done</answer> when the task is complete.

Now it's your turn to respond for the current step.
You should first reason step-by-step about the current situation — analyze the task, plan your approach, and decide what command to run. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, choose only one of the following actions (do not perform both):
(1) If you need to explore, modify files, or run programs, execute a bash command: <bash_command>your command here</bash_command>.
(2) If you have completed the task and verified your solution, submit: <answer>done</answer>.
"""

CLI_BENCHMARK_TEMPLATE_WITH_HIS = """
You are an expert CLI agent tasked with solving a coding/system task in a bash sandbox environment.

Your task: {question}

Prior to this step, you have already taken {step_count} step(s). Below is the interaction history where <bash_command> </bash_command> wrapped your past commands and the corresponding environment outputs:
{memory_context}

You have {max_steps} steps total. At each step, you may either:
1) Execute a bash command by wrapping it in <bash_command>...</bash_command> tags.
2) Submit your final answer with <answer>done</answer> when the task is complete.

Now it's your turn to respond for the current step.
You should first carefully reflect on the history of interactions and the most recent outputs. Then, reason step-by-step about what should be done next. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, choose only one of the following actions (do not perform both):
(1) If you need to explore, modify files, or run programs, execute a bash command: <bash_command>your command here</bash_command>.
(2) If you have completed the task and verified your solution, submit: <answer>done</answer>.
"""

CLI_BENCHMARK_OBSERVATION_TEMPLATE = """Command output:
stdout: {stdout}
stderr: {stderr}
exit_code: {exit_code}"""


def get_cli_benchmark_policy_prompt(use_history: bool, max_steps: int) -> str:
    """Return the policy prompt template for CLI benchmark tasks.

    Args:
        use_history: If True, use the template with memory_context and step_count.
        max_steps: Maximum number of steps the agent can take.

    Returns:
        A format string with {question} (and optionally {memory_context}, {step_count}).
    """
    if use_history:
        return CLI_BENCHMARK_TEMPLATE_WITH_HIS.replace("{max_steps}", str(max_steps))
    else:
        return CLI_BENCHMARK_TEMPLATE_NO_HIS.replace("{max_steps}", str(max_steps))


def get_cli_benchmark_observation_template() -> str:
    """Return the template for formatting command execution output.

    Returns:
        A format string with {stdout}, {stderr}, {exit_code} placeholders.
    """
    return CLI_BENCHMARK_OBSERVATION_TEMPLATE
