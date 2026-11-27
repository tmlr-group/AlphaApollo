# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Private implementation package for ``environment.workflow_control``.

Responsibilities are split along configuration, telemetry state, clustering,
message rendering, post-move evaluation, and episode lifecycle:
- ``config``: protocol version, implementation digest, tuned thresholds,
  :class:`WorkflowControlConfig`, and :func:`parse_workflow_control_config`.
- ``state``: pure pose/angle geometry, receipt status checks, :class:`ArmState`,
  telemetry ingestion, and window expiry.
- ``clusters``: time-windowed XY fault clustering and progress-aware DEFER gating.
- ``messages``: token-bounded Push payload formatters for all anomaly events.
- ``moves``: decomposed post-move evaluation pipeline (empty-carry, grip-slip,
  unreachable, stalled, progress reset, and 2nd-hop empty-transit).
- ``controller``: :class:`WorkflowTelemetryController` episode lifecycle,
  ``before_tool``/``after_tool`` dispatch, and non-move tool handlers.

Callers should import from ``alphaapollo.domains.robotics.environment.workflow_control``.
"""

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    _STALL_POS_ERROR_M,
    WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
    WORKFLOW_CONTROL_VERSION,
    WorkflowControlConfig,
    parse_workflow_control_config,
)
from alphaapollo.domains.robotics.environment._workflow_control.controller import (
    WorkflowTelemetryController,
)

__all__ = [
    "WORKFLOW_CONTROL_IMPLEMENTATION_SHA256",
    "WORKFLOW_CONTROL_VERSION",
    "WorkflowControlConfig",
    "WorkflowTelemetryController",
    "_STALL_POS_ERROR_M",
    "parse_workflow_control_config",
]
