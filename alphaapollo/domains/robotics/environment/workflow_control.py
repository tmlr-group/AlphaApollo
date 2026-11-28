# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Stable imports for the deterministic telemetry & V4 orchestration workflow control plane.

Implementations are split by responsibility under ``environment._workflow_control``;
this module is the supported public import surface for callers and tests.
"""

from alphaapollo.domains.robotics.environment._workflow_control.capability import (
    CAPABILITY_ROUTER_VERSION,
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
    WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
    WORKFLOW_CONTROL_V4_VERSION,
    WORKFLOW_CONTROL_VERSION,
    WorkflowControlConfig,
    parse_workflow_control_config,
)
from alphaapollo.domains.robotics.environment._workflow_control.controller import (
    WorkflowTelemetryController,
)
from alphaapollo.domains.robotics.environment._workflow_control.orchestrator import (
    WorkflowV4Environment,
)

__all__ = [
    "CAPABILITY_ROUTER_VERSION",
    "PROFILE_OPENING_VLA",
    "PROFILE_PRECISION_CONTACT_HYBRID",
    "PROFILE_RIGID_SEVERE_FALLBACK",
    "PROFILE_SYMBOLIC_P1_ONLY",
    "WORKFLOW_CONTROL_IMPLEMENTATION_SHA256",
    "WORKFLOW_CONTROL_V4_VERSION",
    "WORKFLOW_CONTROL_VERSION",
    "CapabilityProfile",
    "WorkflowControlConfig",
    "WorkflowTelemetryController",
    "WorkflowV4Environment",
    "classify_task_capability",
    "parse_workflow_control_config",
]
