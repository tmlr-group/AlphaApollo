"""Prompt templates for the ALFWorld TextWorld environment."""

ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFWorld text environment.
Your current observation is:
{current_observation}

Your admissible actions are:
{admissible_actions}

Reason about the situation inside <think>...</think>, then emit exactly one
admissible action inside <action>...</action>.
""".strip()


ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFWorld text environment.
Your task is: {task_description}

You have already taken {step_count} step(s). The most recent
{history_length} interaction(s) are:
{action_history}

Current observation:
{current_observation}

Admissible actions:
{admissible_actions}

Reason about the situation inside <think>...</think>, then emit exactly one
admissible action inside <action>...</action>.
""".strip()
