"""Compatibility imports for the RoboDojo panel contract."""

from alphaapollo.domains.robotics.runtime.backends.robodojo.contracts import (
    ACTION_LAYOUT,
    GENERALIZATION_TASKS,
    OPENPI_REVISION,
    PROTOCOL,
    ROBODOJO_REVISION,
    TASK_HORIZONS,
    validate_robodojo_task,
)
from alphaapollo.domains.robotics.runtime.backends.robodojo.runtime import native_panel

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
