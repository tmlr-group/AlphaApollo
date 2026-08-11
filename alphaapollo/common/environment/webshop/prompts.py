"""Prompt templates for the WebShop environment."""

WEBSHOP_TEMPLATE_NO_HIS = """
You are an autonomous agent operating in the WebShop environment.
Your shopping task is: {task_description}

Current page observation:
{current_observation}

Available actions:
{available_actions}

Reason inside <think>...</think>, then emit exactly one action inside
<action>...</action>. Use search[query] or click[text] exactly as exposed by
the environment.
""".strip()


WEBSHOP_TEMPLATE = """
You are an autonomous agent operating in the WebShop environment.
Your shopping task is: {task_description}

You have already taken {step_count} step(s). The most recent
{history_length} interaction(s) are:
{action_history}

Current page observation:
{current_observation}

Available actions:
{available_actions}

Reason inside <think>...</think>, then emit exactly one action inside
<action>...</action>. Use search[query] or click[text] exactly as exposed by
the environment.
""".strip()
