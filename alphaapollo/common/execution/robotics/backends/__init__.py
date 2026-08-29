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

__all__ = [
    "EpisodeRecorder",
    "FakeBackend",
    "HttpRobotRpcTransport",
    "LiberoBackend",
    "LiberoConformanceError",
    "RemoteBackend",
    "RobotRpcError",
    "RobotRpcTransport",
    "validate_libero_task",
]
