# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""The tool grant vocabulary an evaluation Agent may be given."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


_VLA_ACT_TOOL_ID = "vla_act"
_FINISH_TOOL_ID = "finish"
_VIEW_ENV_STATE_TOOL_ID = "view_env_state"
_PRIMITIVE_TOOL_IDS = ("set_gripper", "retreat", "move_to", "rotate_wrist")
_PERCEPTION_TOOL_IDS = ("segment", "detect_objects")
#: Exported so configuration can cross-check a grant against its provider.
PERCEPTION_TOOL_IDS = _PERCEPTION_TOOL_IDS

# Explicit grants select a non-empty subset, including runs without ``finish``.
# In those runs the environment and runtime budgets still terminate episodes.
# The primitives and ``view_env_state`` need nothing beyond the
# public Episode the controller already hands out.  The perception tools need a
# provider, which is a method capability rather than a shared evaluation
# service -- Direct has no perception at all -- so it is configured on the
# Agent driver and granting these without it is a configuration error.
# The controller proxy forwards public camera/depth inspection on the same
# episode. Backends must enable depth to serve ``back_project``.
EVALUATION_TOOL_IDS = (
    "control_arm",
    "control_body",
    "navigate_to",
    _VLA_ACT_TOOL_ID,
    *_PRIMITIVE_TOOL_IDS,
    _VIEW_ENV_STATE_TOOL_ID,
    "view_camera_meta",
    "back_project",
    "inspect_image",
    "review_history",
    *_PERCEPTION_TOOL_IDS,
    "read_robotics_skill",
    _FINISH_TOOL_ID,
)
# A runner built without an explicit grant keeps the minimal one, so widening
# the supported set never silently hands an Agent tools nobody asked for.
_DEFAULT_TOOL_IDS = (_VLA_ACT_TOOL_ID, _FINISH_TOOL_ID)


def validate_evaluation_tool_ids(tool_ids: Sequence[str]) -> tuple[str, ...]:
    """Return the ordered tool grant an evaluation Agent may actually reach."""

    if isinstance(tool_ids, (str, bytes)) or not isinstance(tool_ids, Sequence):
        raise TypeError("tool_ids must be a sequence of tool ids")
    selected = tuple(tool_ids)
    if not selected:
        raise ValueError("robotics evaluation requires at least one tool")
    if any(not isinstance(item, str) or not item.strip() for item in selected):
        raise ValueError("tool_ids must contain non-empty strings")
    if len(set(selected)) != len(selected):
        raise ValueError("tool_ids contains duplicate entries")
    unsupported = sorted(set(selected) - set(EVALUATION_TOOL_IDS))
    if unsupported:
        raise ValueError(
            f"robotics evaluation cannot grant {unsupported}; supported tools are "
            f"{list(EVALUATION_TOOL_IDS)}"
        )
    from alphaapollo.domains.robotics.tools.catalog import unavailable_tool_ids

    missing = unavailable_tool_ids(selected)
    if missing:
        raise ValueError(f"tools {list(missing)} are not included in this AlphaApollo distribution")
    return tuple(id_ for id_ in EVALUATION_TOOL_IDS if id_ in set(selected))
