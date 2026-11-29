# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Provider-neutral VLA tool contracts and the ``vla_act`` handler."""

from __future__ import annotations

import time

from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.tools._shared import jaw_openings_m as jaw_openings_m
from alphaapollo.domains.robotics.tools._vla.contracts import (
    MAX_ACTIONS_LIMIT as MAX_ACTIONS_LIMIT,
)
from alphaapollo.domains.robotics.tools._vla.contracts import (
    VLA_ACT_SPEC,
    VLA_TOOL_SOURCE,
    VLAProvider,
    VLARequest,
)
from alphaapollo.domains.robotics.tools._vla.contracts import (
    PolicyPredictionError as PolicyPredictionError,
)
from alphaapollo.domains.robotics.tools._vla.contracts import (
    _positive_int as _positive_int,
)
from alphaapollo.domains.robotics.tools._vla.contracts import (
    _receipt_vla_act_spec as _receipt_vla_act_spec,
)
from alphaapollo.domains.robotics.tools._vla.contracts import (
    vla_act_spec as vla_act_spec,
)
from alphaapollo.domains.robotics.tools._vla.executor import VLAActTool
from alphaapollo.domains.robotics.tools._vla.receipts import (
    _resolve_stop_reason as _resolve_stop_reason,
)
from alphaapollo.domains.robotics.tools._vla.receipts import (
    _VLACallState as _VLACallState,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _HELD_GAP_MAX_M as _HELD_GAP_MAX_M,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _HELD_GAP_MIN_M as _HELD_GAP_MIN_M,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _LIFT_RISE_M as _LIFT_RISE_M,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    CHUNK_MOTION_REPORTED as CHUNK_MOTION_REPORTED,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    VLAStallPolicy,
    detect_stall,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _chunk_motion_summary as _chunk_motion_summary,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _displacement_m as _displacement_m,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _ee_positions as _ee_positions,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _gripper_closed as _gripper_closed,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _lifted_arm as _lifted_arm,
)
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    _measured_motion as _measured_motion,
)

_monotonic = time.monotonic

__all__ = [
    "VLA_TOOL_SOURCE",
    "VLA_ACT_SPEC",
    "VLAActTool",
    "VLAProvider",
    "VLARequest",
    "VLAResult",
    "VLAStallPolicy",
    "detect_stall",
]
