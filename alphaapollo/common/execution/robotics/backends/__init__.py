"""Concrete implementations of the :class:`RobotBackend` contract."""

from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
from alphaapollo.common.execution.robotics.backends.libero import (
    LiberoBackend,
    LiberoConformanceError,
    validate_libero_task,
)
from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
from alphaapollo.common.execution.robotics.backends.remote import (
    HttpRobotRpcTransport,
    RemoteBackend,
    RobotRpcError,
    RobotRpcTransport,
)
from alphaapollo.common.execution.robotics.backends.robocasa import (
    RoboCasaBackend,
    create_robocasa_environment,
    validate_robocasa_task,
)

__all__ = [
    "EpisodeRecorder",
    "FakeBackend",
    "HttpRobotRpcTransport",
    "LiberoBackend",
    "LiberoConformanceError",
    "RemoteBackend",
    "RoboCasaBackend",
    "RobotRpcError",
    "RobotRpcTransport",
    "create_robocasa_environment",
    "validate_libero_task",
    "validate_robocasa_task",
]
