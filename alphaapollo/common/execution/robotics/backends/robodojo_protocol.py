"""Compatibility imports for the RoboDojo panel contract."""

from .robodojo.contracts import (
    ACTION_LAYOUT,
    GENERALIZATION_TASKS,
    GPT_AS_POLICY_REVISION,
    OPENPI_REVISION,
    PROTOCOL,
    ROBODOJO_REVISION,
    TASK_HORIZONS,
    validate_robodojo_task,
)
from .robodojo.runtime import native_panel

__all__ = [
    "ACTION_LAYOUT",
    "GPT_AS_POLICY_REVISION",
    "GENERALIZATION_TASKS",
    "OPENPI_REVISION",
    "PROTOCOL",
    "ROBODOJO_REVISION",
    "TASK_HORIZONS",
    "validate_robodojo_task",
    "native_panel",
]
