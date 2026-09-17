"""Concrete implementations of the :class:`RobotBackend` contract."""

from alphaapollo.common.execution.robotics.backends.calvin import CalvinBackend
from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
from alphaapollo.common.execution.robotics.backends.libero import (
    LiberoBackend,
    LiberoConformanceError,
    validate_libero_task,
)
from alphaapollo.common.execution.robotics.backends.liberopro import LiberoProBackend
from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
from alphaapollo.common.execution.robotics.backends.remote import (
    HttpRobotRpcTransport,
    RemoteBackend,
    RobotRpcError,
    RobotRpcTransport,
)
from alphaapollo.common.execution.robotics.backends.robocasa import (
    RoboCasaBackend,
    validate_robocasa_task,
)
from alphaapollo.common.execution.robotics.backends.robomme import RoboMMEBackend

__all__ = [
    "CalvinBackend",
    "LiberoProBackend",
    "RoboMMEBackend",
    "EpisodeRecorder",
    "FakeBackend",
    "HttpRobotRpcTransport",
    "LiberoBackend",
    "LiberoConformanceError",
    "RemoteBackend",
    "RoboCasaBackend",
    "RobotRpcError",
    "RobotRpcTransport",
    "validate_libero_task",
    "validate_robocasa_task",
]
