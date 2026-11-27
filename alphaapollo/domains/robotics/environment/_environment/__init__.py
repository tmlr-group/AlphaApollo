# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Internal implementation modules for :class:`RobotEnvironment`.

Responsibilities are split along the environment lifecycle and step pipeline:
- ``setup``: constants, construction-time validation, and catalog/extension wiring.
- ``lifecycle``: episode ``init()``, ``current_input()`` handoff projection, and ``close()``.
- ``step``: single-turn action normalization, preflight, dispatch routing, and
  post-step terminal decision pipeline.
- ``dispatch``: request authorization, local tool handlers, and bridge dispatch.
- ``feedback``: observation payloads, budget/context fields, image loading,
  action feedback recording, and turn formatting.
- ``transitions``: running, terminal, internal-failure, and post-program
  transition and metadata builders.
- ``evidence``: thread-safe execution-evidence snapshots and turn-ledger recording.
- ``observation_tools``: bounded episode-local public observation history and read-only
  image inspection requests.
- ``workspace``: optional rootless Podman workspace routing and lifecycle bridge.
- ``core``: :class:`RobotEnvironment` public class surface and orchestration.
"""

from alphaapollo.domains.robotics.environment._environment.core import RobotEnvironment
from alphaapollo.domains.robotics.environment._environment.setup import ArtifactLoader

__all__ = ["ArtifactLoader", "RobotEnvironment"]
