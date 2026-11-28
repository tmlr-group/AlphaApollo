# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Stable imports for the deterministic workflow control plane (hints and closed loop).

Implementations are split by responsibility under ``environment._workflow_control``;
this module is the supported public import surface for callers and tests.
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
    _STALL_POS_ERROR_M as _STALL_POS_ERROR_M,
)
from alphaapollo.domains.robotics.environment._workflow_control.config import (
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
    "classify_task_capability",
    "parse_workflow_control_config",
]
