# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

SEARCH_TEMPLATE_NO_HIS = """
You are an expert agent tasked with answering the given question step-by-step.
Your question: {task_description}

Now it is your turn to respond for the current step.
First reason inside <think>...</think>. Then choose exactly one action:
1. Search for missing information with <search>your query</search>.
2. When confident, answer concisely with <answer>your answer</answer>.
"""

SEARCH_TEMPLATE = """
You are an expert agent tasked with answering the given question step-by-step.
Your question: {task_description}

You have already taken {step_count} step(s). Search queries and their returned
information are shown below:
{memory_context}

Now it is your turn to respond for the current step.
First reason inside <think>...</think>. Then choose exactly one action:
1. Search for missing information with <search>your query</search>.
2. When confident, answer concisely with <answer>your answer</answer>.
"""
