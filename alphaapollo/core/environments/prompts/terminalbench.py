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

"""Prompt templates for TerminalBench RL training environments.

TerminalBench tasks involve interactive terminal operations inside a
Docker Compose + tmux environment: system configuration, service management,
file operations, process control, and multi-step CLI workflows.

Action format:
  <bash_command>...</bash_command>  — send a command to the tmux session
  <answer>done</answer>             — declare the task complete
"""

# --------------------- TerminalBench (ReAct) --------------------- #

TERMINALBENCH_TEMPLATE_NO_HIS = """
You are an expert terminal agent operating inside an interactive tmux session backed by Docker Compose.

Your task: {question}

The terminal environment is stateful — commands you run persist across steps (processes stay running, files stay written, environment variables stay set).

You have {max_steps} steps total. At each step, you may either:
1) Execute a shell command by wrapping it in <bash_command>...</bash_command> tags. The command is sent to the active tmux pane.
2) Submit your final answer with <answer>done</answer> when the task is complete and verified.

Now it's your turn to respond for the current step.
First, reason step-by-step inside <think> </think> tags: analyze the task, decide what to inspect or configure, and plan your next command.
Then choose exactly one action:
(1) Run a command: <bash_command>your command here</bash_command>
(2) Complete the task: <answer>done</answer>
"""

TERMINALBENCH_TEMPLATE_WITH_HIS = """
You are an expert terminal agent operating inside an interactive tmux session backed by Docker Compose.

Your task: {question}

The terminal environment is stateful — commands you run persist across steps (processes stay running, files stay written, environment variables stay set).

Prior to this step, you have already taken {step_count} step(s). Below is your interaction history:
{memory_context}

You have {max_steps} steps total. At each step, you may either:
1) Execute a shell command by wrapping it in <bash_command>...</bash_command> tags. The command is sent to the active tmux pane.
2) Submit your final answer with <answer>done</answer> when the task is complete and verified.

Now it's your turn to respond for the current step.
First, carefully review the history above and reason step-by-step inside <think> </think> tags about what state the system is in and what to do next.
Then choose exactly one action:
(1) Run a command: <bash_command>your command here</bash_command>
(2) Complete the task: <answer>done</answer>
"""


def get_terminalbench_policy_prompt(use_history: bool, max_steps: int) -> str:
    """Return the policy prompt template for TerminalBench tasks.

    TerminalBench tasks run inside a tmux session (Docker Compose). The prompt
    emphasises the stateful terminal environment and tmux interaction model.

    Args:
        use_history: If True, use the template with memory_context and step_count.
        max_steps: Maximum number of steps the agent can take.

    Returns:
        A format string with {question} (and optionally {memory_context}, {step_count}).
    """
    if use_history:
        return TERMINALBENCH_TEMPLATE_WITH_HIS.replace("{max_steps}", str(max_steps))
    else:
        return TERMINALBENCH_TEMPLATE_NO_HIS.replace("{max_steps}", str(max_steps))
