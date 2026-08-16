"""Concrete implementations of the :class:`RobotBackend` contract."""

from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
from alphaapollo.common.execution.robotics.backends.remote import (
    RemoteBackend,
    RobotRpcTransport,
)
from alphaapollo.common.execution.robotics.backends.robocasa import (
    RoboCasaBackend,
    create_robocasa_environment,
)

__all__ = [
    "FakeBackend",
    "RemoteBackend",
    "RoboCasaBackend",
    "RobotRpcTransport",
    "create_robocasa_environment",
]
