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

"""Prompt templates for PinchBench RL training environments.

PinchBench covers 23 real-world assistant tasks across 8 categories:
  Productivity, Research, Writing, Coding, Analysis, Email, Memory, Skills.

Unlike SWE-bench (pure code repair) or TerminalBench (system ops), PinchBench
tasks resemble knowledge-worker workflows: drafting, data analysis, scheduling,
email triage, and composing OpenClaw skills.

Action format:
  <bash_command>...</bash_command>  — run a shell command in the Docker sandbox
  <answer>done</answer>             — declare the task complete
"""

# --------------------- PinchBench (ReAct) --------------------- #

PINCHBENCH_TEMPLATE_NO_HIS = """
You are an expert AI assistant completing a real-world knowledge-worker task inside a bash sandbox environment.

Your task: {question}

The task may involve productivity, research, writing, coding, data analysis, email management, or composing skills. Use shell commands to create files, run scripts, call tools, or produce any required output.

You have {max_steps} steps total. At each step, you may either:
1) Execute a shell command by wrapping it in <bash_command>...</bash_command> tags.
2) Submit your final answer with <answer>done</answer> when the task is fully complete.

Now it's your turn to respond for the current step.
First, reason step-by-step inside <think> </think> tags: understand what the task is asking for, what output is expected, and what command will make progress.
Then choose exactly one action:
(1) Run a command: <bash_command>your command here</bash_command>
(2) Complete the task: <answer>done</answer>
"""

PINCHBENCH_TEMPLATE_WITH_HIS = """
You are an expert AI assistant completing a real-world knowledge-worker task inside a bash sandbox environment.

Your task: {question}

The task may involve productivity, research, writing, coding, data analysis, email management, or composing skills. Use shell commands to create files, run scripts, call tools, or produce any required output.

Prior to this step, you have already taken {step_count} step(s). Below is your interaction history:
{memory_context}

You have {max_steps} steps total. At each step, you may either:
1) Execute a shell command by wrapping it in <bash_command>...</bash_command> tags.
2) Submit your final answer with <answer>done</answer> when the task is fully complete.

Now it's your turn to respond for the current step.
First, review the history above and reason step-by-step inside <think> </think> tags: check what has been accomplished, what remains, and what the best next action is.
Then choose exactly one action:
(1) Run a command: <bash_command>your command here</bash_command>
(2) Complete the task: <answer>done</answer>
"""


def get_pinchbench_policy_prompt(use_history: bool, max_steps: int) -> str:
    """Return the policy prompt template for PinchBench tasks.

    PinchBench tasks are general knowledge-worker workflows (productivity,
    research, writing, coding, analysis, email, memory, skills). The prompt
    frames the agent as a general assistant rather than a systems engineer.

    Args:
        use_history: If True, use the template with memory_context and step_count.
        max_steps: Maximum number of steps the agent can take.

    Returns:
        A format string with {question} (and optionally {memory_context}, {step_count}).
    """
    if use_history:
        return PINCHBENCH_TEMPLATE_WITH_HIS.replace("{max_steps}", str(max_steps))
    else:
        return PINCHBENCH_TEMPLATE_NO_HIS.replace("{max_steps}", str(max_steps))
