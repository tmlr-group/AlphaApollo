# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

_SOKOBAN_RULES = """
You are an expert agent operating in Sokoban.

Symbols: # wall, _ floor, O target, X box, P player, √ box on target, and S
player on target. Push every box onto a target. Boxes can be pushed but not
pulled, and neither the player nor a box can pass through a wall.
"""

SOKOBAN_TEMPLATE_NO_HIS = (
    _SOKOBAN_RULES
    + """

Current observation:
{current_observation}

Admissible actions are up, down, left, and right. Reason inside
<think>...</think>, then emit exactly one move inside <action>...</action>.
"""
)

SOKOBAN_TEMPLATE = (
    _SOKOBAN_RULES
    + """

You have taken {step_count} step(s). The most recent {history_length}
interactions are:
{action_history}

Step {current_step} observation:
{current_observation}

Admissible actions are up, down, left, and right. Reason inside
<think>...</think>, then emit exactly one move inside <action>...</action>.
"""
)

SOKOBAN_VISUAL_TEMPLATE = (
    _SOKOBAN_RULES
    + """

The current board is shown in the image: <image>
Admissible actions are up, down, left, and right. Reason inside
<think>...</think>, then emit exactly one move inside <action>...</action>.
"""
)
