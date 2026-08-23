"""VLA policy implementations for the robotics examples.

The supported import surface is this package: ``VLAPolicy`` from
:mod:`examples.robotics.policies.protocol` and the concrete
:class:`~examples.robotics.policies.openpi.OpenPIPolicy`. Benchmark-specific
input/output conversion lives beside the consumers, not here.
"""

from examples.robotics.policies.openpi import OpenPIPolicy
from examples.robotics.policies.protocol import VLAPolicy

__all__ = ["OpenPIPolicy", "VLAPolicy"]
