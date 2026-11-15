# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Provider-neutral VLA tool contracts and the ``vla_act`` handler.

``VLAResult`` is owned by :mod:`alphaapollo.domains.robotics.policy` and remains
available here as a compatibility re-export.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    PublicRobotTransition,
    RobotEpisode,
    is_robot_episode,
    read_robot_action_capabilities,
)
from alphaapollo.domains.robotics.runtime.evidence import (
    actions_from_occurrence,
    occurrence,
    record_handler,
)
from alphaapollo.domains.robotics.tools._shared import (
    ToolArgumentError,
    jaw_openings_m,
    json_mapping,
    object_schema,
    public_observation_payload,
    runtime_failure,
    thaw_json,
)
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)

VLA_TOOL_SOURCE = "AlphaApollo robotics semantic VLA tool"

# Hard cap on the per-call action budget: the loop pays one provider inference
# round trip per re-prediction, so the budget bounds provider cost as well as
# episode consumption. Matches the largest primitive max_steps cap.
MAX_ACTIONS_LIMIT = 200

_monotonic = time.monotonic


VLA_ACT_SPEC = ToolSpec(
    tool_id="vla_act",
    description=(
        "Execute a bounded segment of the learned robot policy from the current observation. "
        "The policy receives the supplied language instruction and re-predicts between action "
        "chunks. Returns steps, stop reason and available measured motion. An action cap "
        "is a decision point."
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
                    "default. Reaching this limit indicates neither success nor failure."
                ),
            },
        },
        required=("instruction",),
    ),
    source=VLA_TOOL_SOURCE,
)


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def vla_act_spec(
    *, max_actions_limit: int = MAX_ACTIONS_LIMIT, supports_gripper_handoff: bool = True
) -> ToolSpec:
    """Advertise the composition's action ceiling and supported command handoff.

    Handoff requires a declared single binary gripper command. Compositions
    with measured opening fractions or multiple native gripper channels must
    omit that option. The executor retains the same capability check.
    """

    limit = _positive_int(max_actions_limit, name="max_actions_limit")
    if limit > MAX_ACTIONS_LIMIT:
        raise ValueError(f"max_actions_limit must be <= {MAX_ACTIONS_LIMIT}")
    if type(supports_gripper_handoff) is not bool:
        raise TypeError("supports_gripper_handoff must be a boolean")
    if limit == MAX_ACTIONS_LIMIT and supports_gripper_handoff:
        return VLA_ACT_SPEC
    parameters = thaw_json(VLA_ACT_SPEC.parameters)
    if not supports_gripper_handoff:
        parameters["properties"].pop("stop_on_gripper_change")
    if limit != MAX_ACTIONS_LIMIT:
        max_actions = parameters["properties"]["max_actions"]
        max_actions["maximum"] = limit
        max_actions["description"] = (
            f"Upper bound on policy actions in this call (default and maximum {limit} for this run). "
            "The episode may terminate before this limit."
        )
    return replace(VLA_ACT_SPEC, parameters=parameters)


# Measured X5 pad gaps: below this the jaws met on nothing, above it they are open.
_HELD_GAP_MIN_M = 0.003
_HELD_GAP_MAX_M = 0.080
_LIFT_RISE_M = 0.04


def _lifted_arm(gaps, observation, closing_z: dict[str, float]) -> str | None:
    """Arm whose jaws hold something that has risen since they closed, if any.

    ``closing_z`` keeps, per arm, the lowest hand height seen while the jaws were
    closed on something; it is reset whenever they open or close on nothing.
    """

    for name, gap in sorted(gaps.items()):
        state = observation.arms.get(name) if hasattr(observation, "arms") else None
        if state is None:
            continue
        z = float(state.end_effector_position_m[2])
        if _HELD_GAP_MIN_M < gap < _HELD_GAP_MAX_M:
            closing_z[name] = min(closing_z.get(name, z), z)
            if z - closing_z[name] >= _LIFT_RISE_M:
                return name
        else:
            closing_z.pop(name, None)
    return None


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


def _measured_motion(
    start: PublicRobotObservation, end: PublicRobotObservation
) -> list[dict[str, Any]]:
    """Report same-arm, same-frame endpoint differences without observing again."""
    rows = []
    if start.arms or end.arms:
        pairs = [(name, arm, end.arms.get(name)) for name, arm in start.arms.items()]
    else:
        pairs = [(None, start.proprioception, end.proprioception)]
    for name, before, after in pairs:
        if before is None or after is None or before.end_effector_frame != after.end_effector_frame:
            continue
        p0, p1 = before.end_effector_position_m, after.end_effector_position_m
        row = {
            "arm": name,
            "frame": before.end_effector_frame,
            "eef_delta_m": None
            if p0 is None or p1 is None
            else [b - a for a, b in zip(p0, p1, strict=True)],
        }
        if name is None:
            row["gripper_joint_positions_m"] = [
                before.gripper_joint_positions_m,
                after.gripper_joint_positions_m,
            ]
        else:
            row["gripper_opening_normalized"] = [before.gripper_opening, after.gripper_opening]
        rows.append(row)
    return rows


@dataclass(slots=True)
class VLAActTool:
    """Execute a provider-planned action chunk within a bounded action budget.

    ``default_max_actions`` applies when the model omits the argument;
    ``max_actions_limit`` is the ceiling it may never exceed.  A composition
    that narrows the ceiling should narrow the advertised schema with
    :func:`vla_act_spec` too, so the model is told the bound it is held to.
    """

    provider: VLAProvider
    episode: RobotEpisode
    default_max_actions: int = 25
    max_actions_limit: int = MAX_ACTIONS_LIMIT

    def __post_init__(self) -> None:
        if not isinstance(self.provider, VLAProvider):
            raise TypeError("provider must implement VLAProvider")
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")
        self.max_actions_limit = _positive_int(
            self.max_actions_limit,
            name="max_actions_limit",
        )
        if self.max_actions_limit > MAX_ACTIONS_LIMIT:
            raise ValueError(f"max_actions_limit must be <= {MAX_ACTIONS_LIMIT}")
        self.default_max_actions = _positive_int(
            self.default_max_actions,
            name="default_max_actions",
        )
        if self.default_max_actions > self.max_actions_limit:
            raise ValueError("default_max_actions must be <= max_actions_limit")

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if request.tool_id != VLA_ACT_SPEC.tool_id:
            raise ValueError(f"VLAActTool cannot execute {request.tool_id!r}")
        instruction = request.arguments["instruction"]
        max_actions = request.arguments.get("max_actions", self.default_max_actions)
        actions_executed = 0
        actions_requested = 0
        vla_inference_calls = 0
        action_chunks = 0
        inference_metadata: list[dict[str, Any]] = []
        confirmed_simulator_steps = 0
        episode_steps_before: int | None = None
        action_in_flight = False
        try:
            # The catalog accepts integral floats for integer parameters.
            if isinstance(max_actions, float) and max_actions.is_integer():
                max_actions = int(max_actions)
            try:
                max_actions = _positive_int(max_actions, name="max_actions")
            except ValueError as exc:
                raise ToolArgumentError(str(exc)) from exc
            if max_actions > self.max_actions_limit:
                raise ToolArgumentError(f"max_actions must be <= {self.max_actions_limit}")
            # The environment owns the remaining episode allowance; the
            # model-controlled max_actions can only narrow it. One RobotAction
            # is exactly one native step, so the clamped action budget IS the
            # step budget for this call.
            action_limit = context.effective_max_steps(max_actions)
            if action_limit is None or action_limit < 1:
                raise RuntimeError("vla_act could not resolve a positive action limit")
            initial_status = self.episode.status()
            if initial_status.done:
                raise RuntimeError("the episode is already terminal")
            episode_steps_before = initial_status.episode_steps_used
            grip_event = request.arguments.get("stop_on_gripper_change")
            if grip_event is not None:
                if grip_event not in ("open_to_closed", "closed_to_open"):
                    raise ToolArgumentError("unknown stop_on_gripper_change")
                capabilities = read_robot_action_capabilities(self.episode)
                layout = capabilities.native_layout if capabilities is not None else None
                read_grip = getattr(self.episode, "gripper_command", None)
                if (
                    not callable(read_grip)
                    or layout is None
                    or layout.binary_gripper_channel is None
                ):
                    raise ToolArgumentError(
                        "gripper handoff requires a declared single gripper command"
                    )
                previous_grip = read_grip()
                desired_grip = grip_event == "open_to_closed"
            handoff = False
            lift_watch = request.arguments.get("stop_when_object_lifted") is True
            lifted_arm: str | None = None
            closing_z: dict[str, float] = {}
            if lift_watch and not jaw_openings_m(self.episode):
                raise ToolArgumentError("stop_when_object_lifted needs measured jaw gaps")
            # Re-predict between chunks until the action budget is spent or the
            # episode ends: one call completes a whole closed-loop skill
            # segment, so task progress does not depend on how often the
            # planner is willing to call the tool. Providers bound the chunk
            # they return per predict; the loop supplies the fresh observation
            # each time. The call-level timeout is one budget across every
            # re-prediction, not a fresh allowance per iteration.
            total_timeout = context.effective_timeout_s()
            deadline = None if total_timeout is None else _monotonic() + total_timeout
            initial_gaps = jaw_openings_m(self.episode)
            first_observation = None
            transition = None
            prediction = None
            while actions_executed < action_limit:
                remaining_s: float | None = None
                if deadline is not None:
                    remaining_s = deadline - _monotonic()
                    if remaining_s <= 0:
                        if transition is None:
                            raise TimeoutError(
                                "vla_act timeout budget exhausted before any action executed"
                            )
                        break
                observation = self.episode.observe()
                if first_observation is None:
                    first_observation = observation
                vla_inference_calls += 1
                provider_request = VLARequest(
                    instruction=instruction,
                    observation=observation,
                    max_actions=action_limit - actions_executed,
                    timeout_s=remaining_s,
                )
                with occurrence(
                    "provider",
                    input=provider_request.to_payload(),
                    remote_model_evidence="unavailable",
                ) as provider_scope:
                    prediction = self.provider.predict(provider_request)
                # Preserve each returned result before validating or executing
                # it. RobotEnvironment records the raw response for trajectory
                # evidence while its Agent projection omits this private field.
                if provider_scope is not None:
                    provider_scope.journal.update(
                        provider_scope.parent_id,
                        exposed_action_count=len(prediction.actions),
                        provider=prediction.provider,
                        model=prediction.model,
                    )
                inference_metadata.append(
                    json_mapping(
                        prediction.metadata,
                        path=f"$.inference_metadata[{len(inference_metadata)}]",
                    )
                )
                if len(prediction.actions) > action_limit - actions_executed:
                    raise ValueError(
                        f"VLA provider returned {len(prediction.actions)} actions; "
                        f"limit is {action_limit - actions_executed}"
                    )
                if not prediction.actions:
                    # A duck-typed provider can return an empty sequence on any
                    # iteration; without progress the loop would spin forever.
                    raise RuntimeError("VLA provider returned no executable actions")
                action_chunks += 1
                actions_requested += len(prediction.actions)
                for action in actions_from_occurrence(prediction.actions, provider_scope):
                    # Inference and completed native steps consume the same deadline.
                    # Never abandon a step in flight or start another after expiry.
                    if deadline is not None and _monotonic() >= deadline:
                        if transition is None:
                            raise TimeoutError(
                                "vla_act timeout budget exhausted before any action executed"
                            )
                        break
                    action_in_flight = True
                    transition = self.episode.execute(action)
                    if not isinstance(transition, PublicRobotTransition):
                        raise TypeError("episode.execute() must return PublicRobotTransition")
                    next_actions_executed = actions_executed + 1
                    expected_cumulative_steps = episode_steps_before + next_actions_executed
                    if transition.status.episode_steps_used != expected_cumulative_steps:
                        raise RuntimeError(
                            "one RobotAction must advance cumulative backend steps_used "
                            "by exactly one: "
                            f"expected {expected_cumulative_steps}, "
                            f"got {transition.status.episode_steps_used}"
                        )
                    actions_executed = next_actions_executed
                    confirmed_simulator_steps = actions_executed
                    action_in_flight = False
                    if transition.done:
                        break
                    if lift_watch:
                        lifted_arm = _lifted_arm(
                            jaw_openings_m(self.episode), transition.observation, closing_z
                        )
                        if lifted_arm is not None:
                            break
                    if grip_event is not None:
                        current_grip = read_grip()
                        handoff = (
                            previous_grip is (not desired_grip) and current_grip is desired_grip
                        )
                        previous_grip = current_grip
                        if handoff:
                            break
                assert transition is not None
                if transition.done or handoff or lifted_arm is not None:
                    break
            assert (
                transition is not None and prediction is not None and first_observation is not None
            )
            final_cumulative_steps = self.episode.status().episode_steps_used
            expected_final_steps = episode_steps_before + confirmed_simulator_steps
            if final_cumulative_steps != expected_final_steps:
                raise RuntimeError(
                    "backend cumulative episode steps do not match confirmed actions: "
                    f"expected {expected_final_steps}, got {final_cumulative_steps}"
                )
            simulator_steps_executed = confirmed_simulator_steps
            payload = {
                "actions_requested": actions_requested,
                "actions_executed": actions_executed,
                "simulator_steps_executed": simulator_steps_executed,
                # Internal accounting: the Agent projection deliberately omits
                # these provider/runtime metrics from model-visible feedback.
                "vla_inference_calls": vla_inference_calls,
                "action_chunks": action_chunks,
                "inference_metadata": inference_metadata,
            }
            if transition.done:
                reason = "episode_terminal"
            elif handoff:
                reason = grip_event
            elif lifted_arm is not None:
                reason = "object_lifted"
                payload["holding_arm"] = lifted_arm
            elif actions_executed < action_limit:
                reason = "timeout"
            else:
                reason = "step_limit" if action_limit < max_actions else "action_limit"
            motion = _measured_motion(first_observation, transition.observation)
            final_gaps = jaw_openings_m(self.episode)
            for arm in motion:
                name = arm["arm"]
                if name in initial_gaps and name in final_gaps:
                    arm["jaw_opening_m"] = [initial_gaps[name], final_gaps[name]]
            payload.update(
                stop_reason=reason,
                requested_max_actions=max_actions,
                effective_max_actions=action_limit,
                episode_steps_before=episode_steps_before,
                episode_steps_used=final_cumulative_steps,
                measured_motion=motion,
            )
            stdout = json.dumps(payload, sort_keys=True)
        except Exception as exc:  # noqa: BLE001 - provider/backend faults are episode data
            # Provider/runtime accounting stays exact in the raw tool result.
            # Public execution counters are included only if every Backend
            # action returned a valid transition and the cumulative snapshot is
            # still readable and monotone. A lost response may have moved the
            # robot, so publishing the stale cached delta as zero would invite
            # an unsafe retry; report explicit uncertainty instead.
            executed: dict[str, Any] = {"inference_metadata": inference_metadata}
            progress_uncertain = action_in_flight
            if episode_steps_before is not None:
                executed.update(
                    {
                        "actions_requested": actions_requested,
                        "vla_inference_calls": vla_inference_calls,
                        "action_chunks": action_chunks,
                    }
                )
                if not progress_uncertain:
                    try:
                        simulator_steps_executed = (
                            self.episode.status().episode_steps_used - episode_steps_before
                        )
                    except Exception:  # noqa: BLE001 - snapshot loss must not mask exc
                        progress_uncertain = True
                    else:
                        if (
                            simulator_steps_executed < 0
                            or simulator_steps_executed != confirmed_simulator_steps
                        ):
                            progress_uncertain = True
                        else:
                            executed.update(
                                {
                                    "actions_executed": actions_executed,
                                    "simulator_steps_executed": simulator_steps_executed,
                                }
                            )
            return runtime_failure(
                request,
                exc,
                executed=executed,
                progress_uncertain=progress_uncertain,
            )
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
        )

    def close(self) -> None:
        """Close the provider; ``RobotEnvironment`` owns backend cleanup."""

        close = getattr(self.provider, "close", None)
        if callable(close):
            close()


__all__ = [
    "VLA_TOOL_SOURCE",
    "VLA_ACT_SPEC",
    "VLAActTool",
    "VLAProvider",
    "VLARequest",
    "VLAResult",
]
