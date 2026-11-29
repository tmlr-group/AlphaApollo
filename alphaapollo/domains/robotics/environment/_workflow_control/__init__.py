# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Private implementation package for ``environment.workflow_control``.

Responsibilities are split along configuration, capability profiling, telemetry state,
clustering, message rendering, post-move evaluation, active closed-loop orchestration, and
episode lifecycle:
- ``config``: protocol version, implementation digest, tuned thresholds,
  :class:`WorkflowControlConfig`, and :func:`parse_workflow_control_config`.
- ``capability``: two-axis capability-driven task profiling (symbolic load vs
  continuous/precision contact load) for bounded VLA escalation & handback.
- ``state``: pure pose/angle geometry, receipt status checks, :class:`ArmState`,
  telemetry ingestion, and window expiry.
- ``clusters``: time-windowed XY fault clustering and progress-aware DEFER gating.
- ``messages``: token-bounded Push payload formatters for all anomaly events.
- ``moves``: decomposed post-move evaluation pipeline (empty-carry, grip-slip,
  unreachable, stalled, progress reset, and 2nd-hop empty-transit).
- ``controller``: :class:`WorkflowTelemetryController` episode lifecycle,
  ``before_tool``/``after_tool`` dispatch, and closed-loop orchestration planning.
- ``orchestrator``: :class:`ClosedLoopWorkflowEnvironment` opt-in active closed-loop wrapper
  for bounded VLA escalation/handback and stall/singularity safe-retreat recovery.

Callers should import from ``alphaapollo.domains.robotics.environment.workflow_control``.
"""

from alphaapollo.domains.robotics.environment._workflow_control.capability import (
    CAPABILITY_ROUTER_PROTOCOL,
    PROFILE_OPENING_VLA,
    PROFILE_PRECISION_CONTACT_HYBRID,
    PROFILE_RIGID_SEVERE_FALLBACK,
    PROFILE_SYMBOLIC_P1_ONLY,
    CapabilityProfile,
    classify_task_capability,
)
from alphaapollo.domains.robotics.environment._workflow_control.config import (
    _STALL_POS_ERROR_M,
    WORKFLOW_CLOSED_LOOP_PROTOCOL,
    WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
    WORKFLOW_HINTS_PROTOCOL,
    WorkflowControlConfig,
    parse_workflow_control_config,
)
from alphaapollo.domains.robotics.environment._workflow_control.controller import (
    WorkflowTelemetryController,
)
from alphaapollo.domains.robotics.environment._workflow_control.orchestrator import (
    ClosedLoopWorkflowEnvironment,
)

__all__ = [
    "CAPABILITY_ROUTER_PROTOCOL",
    "PROFILE_OPENING_VLA",
    "PROFILE_PRECISION_CONTACT_HYBRID",
    "PROFILE_RIGID_SEVERE_FALLBACK",
    "PROFILE_SYMBOLIC_P1_ONLY",
    "WORKFLOW_CONTROL_IMPLEMENTATION_SHA256",
    "WORKFLOW_CLOSED_LOOP_PROTOCOL",
    "WORKFLOW_HINTS_PROTOCOL",
    "CapabilityProfile",
    "WorkflowControlConfig",
    "WorkflowTelemetryController",
    "ClosedLoopWorkflowEnvironment",
    "_STALL_POS_ERROR_M",
    "classify_task_capability",
    "parse_workflow_control_config",
]
