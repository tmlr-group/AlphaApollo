# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Stable imports for the non-destructive deterministic telemetry workflow control plane (V3.2).

Implementations are split by responsibility under ``environment._workflow_control``;
this module is the supported public import surface for callers and tests.
"""

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    _STALL_POS_ERROR_M as _STALL_POS_ERROR_M,
)
from alphaapollo.domains.robotics.environment._workflow_control.config import (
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
    "parse_workflow_control_config",
]
