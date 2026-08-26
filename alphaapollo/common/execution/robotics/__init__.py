"""Robot execution contracts shared by tools, environments, and backends."""

from alphaapollo.common.execution.robotics.protocol import RobotBackend, RobotGeometryBackend
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotProprioception,
    PublicRobotRGBView,
    RobotAction,
    RobotCameraRole,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
    public_camera_name_map,
    to_public_robot_observation,
)

__all__ = [
    "EpisodeResetContext",
    "PublicRobotObservation",
    "PublicRobotProprioception",
    "PublicRobotRGBView",
    "RobotAction",
    "RobotBackend",
    "RobotCameraRole",
    "RobotGeometryBackend",
    "RobotGroundedPoint",
    "RobotObservation",
    "RobotResetResult",
    "RobotTask",
    "RobotTransition",
    "public_camera_name_map",
    "to_public_robot_observation",
]
