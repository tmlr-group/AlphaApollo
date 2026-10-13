"""Compatibility imports for the RoboDojo panel contract."""

from .robodojo.contracts import (
    ACTION_LAYOUT,
    GENERALIZATION_TASKS,
    OPENPI_REVISION,
    PROTOCOL,
    ROBODOJO_REVISION,
    TASK_HORIZONS,
    validate_robodojo_task,
)
from .robodojo.runtime import native_panel

__all__ = [
    "ACTION_LAYOUT",
    "GENERALIZATION_TASKS",
    "OPENPI_REVISION",
    "PROTOCOL",
    "ROBODOJO_REVISION",
    "TASK_HORIZONS",
    "validate_robodojo_task",
    "native_panel",
]
