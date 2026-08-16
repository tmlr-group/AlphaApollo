"""Robot execution: the RobotBackend contract, schemas, and backends.

Issue #252: LIBERO, RoboCasa, and a physical robot are robotics execution
backends behind one contract; episode lifecycle and authoritative
termination live in ``common/environment/robotics``. This domain is
deliberately separate from the code-execution sandboxes under
``common/execution/backends`` (migrating to ``sandbox`` in PR #253).
"""

from alphaapollo.common.execution.robotics.base import RobotBackend
from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotEpisodeSpec,
    RobotObservation,
    RobotResetResult,
    RobotTransition,
)

__all__ = [
    "RobotAction",
    "RobotBackend",
    "RobotEpisodeSpec",
    "RobotObservation",
    "RobotResetResult",
    "RobotTransition",
]
