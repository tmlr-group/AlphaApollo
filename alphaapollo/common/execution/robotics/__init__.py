"""Robot execution contracts shared by tools, environments, and backends."""

from alphaapollo.common.execution.robotics.protocol import RobotBackend
from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)

__all__ = [
    "RobotAction",
    "RobotBackend",
    "RobotObservation",
    "RobotResetResult",
    "RobotTask",
    "RobotTransition",
]
