"""RoboDojo execution, source verification and prepared task contracts."""

from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import (
    ROBODOJO_REVISION,
    validate_robodojo_task,
)

from alphaapollo.domains.robotics.runtime.backends.robodojo.adapter import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.backends.robodojo.rpc import connect_robodojo

__all__ = ["RoboDojoBackend", "connect_robodojo", "ROBODOJO_REVISION", "validate_robodojo_task"]
