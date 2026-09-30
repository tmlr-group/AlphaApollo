"""Normalized mobile-body commands shared by tools and backend adapters."""

from __future__ import annotations

import math
from collections.abc import Mapping

BODY_COMMAND_ACTION = "body_command.base_xy_yaw.torso_delta.normalized.v1"
BODY_COMMAND_FIELDS = ("base_command", "torso_command", "gripper_closed")


def body_command(arguments: Mapping) -> tuple[float, float, float, float, bool]:
    """Validate the complete semantic payload before any controller mutation."""
    if set(arguments) != set(BODY_COMMAND_FIELDS):
        raise ValueError("body_command requires base_command, torso_command and gripper_closed")
    base = arguments["base_command"]
    if not isinstance(base, Mapping) or set(base) != {"x", "y", "yaw"}:
        raise ValueError("base_command requires exactly x, y and yaw")
    values = [base[axis] for axis in ("x", "y", "yaw")] + [arguments["torso_command"]]
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not -1 <= value <= 1
        ):
            raise ValueError("body commands must be finite normalized numbers in [-1, 1]")
    if type(arguments["gripper_closed"]) is not bool:
        raise ValueError("gripper_closed must be a boolean")
    return (*map(float, values), arguments["gripper_closed"])
