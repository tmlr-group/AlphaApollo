"""VLA policy implementations for the robotics examples.

The supported import surface is this package: ``VLAPolicy`` from
:mod:`examples.robotics.policies.base` and the concrete
:class:`~examples.robotics.policies.openpi.OpenPIClientPolicy`. Benchmark-specific
input/output conversion is the shared adapter owned by #304, not this package.
"""

from examples.robotics.policies.base import VLAPolicy
from examples.robotics.policies.openpi import OpenPIClientPolicy

__all__ = ["OpenPIClientPolicy", "VLAPolicy"]
