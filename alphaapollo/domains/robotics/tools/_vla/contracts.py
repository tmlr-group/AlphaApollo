# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Provider-neutral VLA tool schemas, request/result contracts, and provider protocol."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.runtime import PublicRobotObservation
from alphaapollo.domains.robotics.tools._shared import (
    object_schema,
    public_observation_payload,
    thaw_json,
)
from alphaapollo.tool_execution.tools.base import ToolSpec

VLA_TOOL_SOURCE = "AlphaApollo robotics semantic VLA tool"

# Hard cap on the per-call action budget: the loop pays one provider inference
# round trip per re-prediction, so the budget bounds provider cost as well as
# episode consumption. Matches the largest primitive max_steps cap.
MAX_ACTIONS_LIMIT = 200


VLA_ACT_SPEC = ToolSpec(
    tool_id="vla_act",
    description=(
        "Execute a bounded segment of the learned robot policy from the current observation. "
        "The policy receives the supplied language instruction and re-predicts between action "
        "chunks. Inspect the resulting observation before continuing or switching tools."
    ),
    parameters=object_schema(
        {
            "instruction": {
                "type": "string",
                "description": (
                    "Language instruction sent to the policy. Follow the run protocol when it "
                    "requires the original task verbatim. Where local instructions are allowed, "
                    "their effectiveness depends on the checkpoint."
                ),
            },
            "stop_on_gripper_change": {
                "type": "string",
                "enum": ["open_to_closed", "closed_to_open"],
                "description": (
                    "Optional handoff on a change between consecutive known gripper commands. "
                    "Returns after executing the first matching action. Inspect the scene to "
                    "verify physical grasp or release; a command alone cannot establish either."
                ),
            },
            "stop_when_object_lifted": {
                "type": "boolean",
                "description": (
                    "Return as soon as an arm holds something lifted: its measured jaw gap has "
                    "stopped between empty and open while the hand rose at least 4 cm since "
                    "closing (stop reason object_lifted, with holding_arm). The held object can "
                    "then be identified and put down with a scripted place. Needs measured jaw "
                    "gaps; the policy is not told about this condition."
                ),
            },
            "max_actions": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_ACTIONS_LIMIT,
                "description": (
                    "Maximum policy actions before returning control. Omit to use the configured "
                    "default. A shorter segment lets the agent inspect progress sooner."
                ),
            },
        },
        required=("instruction",),
    ),
    source=VLA_TOOL_SOURCE,
)


def _receipt_vla_act_spec() -> ToolSpec:
    """Describe the opt-in receipt so the model reads an action cap as a decision point."""
    parameters = thaw_json(VLA_ACT_SPEC.parameters)
    parameters["properties"]["max_actions"]["description"] = (
        "Maximum policy actions before returning control. Omit to use the configured "
        "default. Reaching this limit indicates neither success nor failure."
    )
    return replace(
        VLA_ACT_SPEC,
        description=(
            "Execute a bounded segment of the learned robot policy from the current observation. "
            "The policy receives the supplied language instruction and re-predicts between "
            "action chunks. Returns steps, stop reason and available measured motion. An action "
            "cap is a decision point."
        ),
        parameters=parameters,
    )


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def vla_act_spec(
    *,
    max_actions_limit: int = MAX_ACTIONS_LIMIT,
    supports_gripper_handoff: bool = True,
    action_receipts: bool = False,
) -> ToolSpec:
    """Advertise the composition's action ceiling and supported command handoff.

    Handoff requires a declared single binary gripper command. Compositions
    with measured opening fractions or multiple native gripper channels must
    omit that option. The executor retains the same capability check.
    ``action_receipts`` describes the opt-in receipt returned by
    ``VLAActTool(action_receipts=True)``.
    """

    limit = _positive_int(max_actions_limit, name="max_actions_limit")
    if limit > MAX_ACTIONS_LIMIT:
        raise ValueError(f"max_actions_limit must be <= {MAX_ACTIONS_LIMIT}")
    if type(supports_gripper_handoff) is not bool:
        raise TypeError("supports_gripper_handoff must be a boolean")
    if type(action_receipts) is not bool:
        raise TypeError("action_receipts must be a boolean")
    base = _receipt_vla_act_spec() if action_receipts else VLA_ACT_SPEC
    if limit == MAX_ACTIONS_LIMIT and supports_gripper_handoff:
        return base
    parameters = thaw_json(base.parameters)
    if not supports_gripper_handoff:
        parameters["properties"].pop("stop_on_gripper_change")
    if limit != MAX_ACTIONS_LIMIT:
        max_actions = parameters["properties"]["max_actions"]
        max_actions["maximum"] = limit
        max_actions["description"] = (
            "Upper bound on policy actions in this call "
            f"(default and maximum {limit} for this run). "
            "A shorter segment returns control sooner; the episode may end before the limit."
        )
    return replace(base, parameters=parameters)


class PolicyPredictionError(RuntimeError):
    """A synchronous operator-policy failure that executed no robot action.

    The caller may make a new tool request. A timed-out or still-running call
    never uses this exception: those retain the fatal quarantine contract.
    """


@dataclass(frozen=True, slots=True)
class VLARequest:
    instruction: str
    observation: PublicRobotObservation
    max_actions: int
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("instruction must be non-empty")
        if not isinstance(self.observation, PublicRobotObservation):
            raise TypeError("observation must be a PublicRobotObservation")
        object.__setattr__(self, "max_actions", _positive_int(self.max_actions, name="max_actions"))
        if self.timeout_s is not None and (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive when provided")

    def to_payload(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "observation": public_observation_payload(self.observation),
            "max_actions": self.max_actions,
        }


@runtime_checkable
class VLAProvider(Protocol):
    def predict(self, request: VLARequest) -> VLAResult: ...
