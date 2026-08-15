# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

"""Compatibility aliases for the canonical Sokoban prompt resource."""

from alphaapollo.common.prompts import resolve_prompt

_PROMPT = resolve_prompt("environments.sokoban")
SOKOBAN_TEMPLATE_NO_HIS = _PROMPT.user_template
SOKOBAN_TEMPLATE = _PROMPT.continuation_template
SOKOBAN_VISUAL_TEMPLATE = _PROMPT.visual_template
