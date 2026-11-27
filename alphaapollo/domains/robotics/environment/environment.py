# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Stable imports for the agent-facing robotic manipulation environment.

Implementations are split by responsibility under ``environment._environment``;
this module is the supported public import surface for callers and tests.
"""

from copy import deepcopy as deepcopy

from alphaapollo.domains.robotics.environment._environment.core import RobotEnvironment
from alphaapollo.domains.robotics.environment._environment.setup import (
    ArtifactLoader as ArtifactLoader,
)

__all__ = ["RobotEnvironment"]
