"""Select the reviewed two-tool policy only for canonical GPT-6 model names."""

from __future__ import annotations

import re
from collections.abc import Sequence


def resolve_gpt6_review(model: str, tool_ids: Sequence[str]) -> bool:
    """Require an exact GPT-6 family identifier and both robot action grants.

    Provider aliases and substring matches do not identify the model. A model
    label such as ``not-gpt-6-astra`` or ``gpt-60`` must keep ordinary tool
    behavior, and a GPT-6 agent with only one action tool has no proposal/edit
    contract to activate.
    """
    return re.fullmatch(r"gpt-6(?:-[a-z0-9]+)*", model) is not None and {
        "control_arm",
        "vla_act",
    } <= set(tool_ids)
