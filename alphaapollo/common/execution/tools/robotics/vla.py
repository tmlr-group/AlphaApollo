# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Provider-neutral VLA tool contracts and the ``vla_act`` handler.

``VLAResult`` is owned by :mod:`alphaapollo.common.generation.vla` and remains
available here as a compatibility re-export.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    PublicRobotTransition,
    RobotEpisode,
    is_robot_episode,
)
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.robotics._shared import (
    ToolArgumentError,
    json_mapping,
    object_schema,
    public_observation_payload,
    runtime_failure,
    thaw_json,
)
from alphaapollo.common.generation.vla.result import VLAResult

VLA_TOOL_SOURCE = "AlphaApollo robotics semantic VLA tool"

# Hard cap on the per-call action budget: the loop pays one provider inference
# round trip per re-prediction, so the budget bounds provider cost as well as
# episode consumption. Matches the largest primitive max_steps cap.
MAX_ACTIONS_LIMIT = 200

_monotonic = time.monotonic


VLA_ACT_SPEC = ToolSpec(
    tool_id="vla_act",
    description=(
        "The primary way to act. Runs a learned vision-language-action policy and "
        "executes it, returning the updated observation. The policy was trained "
        "on complete task instructions, so passing the task exactly as written "
        "with a large max_actions budget is the strongest call, and repeating "
        "that call continues the run from where it stopped. It is better at "
        "contact than hand-driven motion -- reaching, grasping, placing, opening, "
        "closing. When a run stops making progress, narrow the instruction to the "
        "single stuck motion in plain visual language, then return to the full "
        "task."
    ),
    parameters=object_schema(
        {
            "instruction": {
                "type": "string",
                "description": "The immediate robot objective stated without provider names.",
            },
            "max_actions": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_ACTIONS_LIMIT,
                "description": (
                    "Upper bound on VLA actions executed in this call. The tool "
                    "re-predicts between chunks until the budget is spent or the "
                    "episode ends. Use the advertised maximum when passing the "
                    "whole task instruction, and smaller values only for a narrow "
                    "single-motion objective. Simulator steps may exceed this "
                    "count when the backend expands one action into several "
                    "steps; the response reports both."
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


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def vla_act_spec(*, max_actions_limit: int = MAX_ACTIONS_LIMIT) -> ToolSpec:
    """Return the ``vla_act`` spec advertising a composition's real ceiling.

    The catalog schema is advisory -- nothing validates arguments against it --
    so a composition that enforces a narrower ceiling must also advertise it,
    or a model that respects the published maximum still gets an argument
    error.
    """

    limit = _positive_int(max_actions_limit, name="max_actions_limit")
    if limit > MAX_ACTIONS_LIMIT:
        raise ValueError(f"max_actions_limit must be <= {MAX_ACTIONS_LIMIT}")
    if limit == MAX_ACTIONS_LIMIT:
        return VLA_ACT_SPEC
    parameters = thaw_json(VLA_ACT_SPEC.parameters)
    max_actions = parameters["properties"]["max_actions"]
    max_actions["maximum"] = limit
    max_actions["description"] = (
        str(max_actions["description"])
        + f" The default and maximum {limit} for this run are enforced; asking for more fails."
    )
    return replace(VLA_ACT_SPEC, parameters=parameters)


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
            # Re-predict between chunks until the action budget is spent or the
            # episode ends: one call completes a whole closed-loop skill
            # segment, so task progress does not depend on how often the
            # planner is willing to call the tool. Providers bound the chunk
            # they return per predict; the loop supplies the fresh observation
            # each time. The call-level timeout is one budget across every
            # re-prediction, not a fresh allowance per iteration.
            total_timeout = context.effective_timeout_s()
            deadline = None if total_timeout is None else _monotonic() + total_timeout
            transition = None
            prediction = None
            episode_steps_before = initial_status.episode_steps_used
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
                vla_inference_calls += 1
                prediction = self.provider.predict(
                    VLARequest(
                        instruction=instruction,
                        observation=observation,
                        max_actions=action_limit - actions_executed,
                        timeout_s=remaining_s,
                    )
                )
                # Preserve each returned result before validating or executing
                # it. RobotEnvironment records the raw response for trajectory
                # evidence while its Agent projection omits this private field.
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
                for action in prediction.actions:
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
                assert transition is not None
                if transition.done:
                    break
            assert transition is not None and prediction is not None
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
