# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Per-call VLA accounting state, stop-reason resolution, and receipt assembly."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    PublicRobotTransition,
    RobotEpisode,
)
from alphaapollo.domains.robotics.tools._shared import jaw_openings_m, runtime_failure
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    VLAStallPolicy,
    _chunk_motion_summary,
    _measured_motion,
)
from alphaapollo.tool_execution.tools.base import ToolRequest, ToolResponse


@dataclass(slots=True)
class _VLACallState:
    """Mutable per-call accounting and loop state shared with failure reporting."""

    actions_executed: int = 0
    actions_requested: int = 0
    vla_inference_calls: int = 0
    action_chunks: int = 0
    inference_metadata: list[dict[str, Any]] = field(default_factory=list)
    confirmed_simulator_steps: int = 0
    episode_steps_before: int | None = None
    action_in_flight: bool = False
    first_observation: PublicRobotObservation | None = None
    transition: PublicRobotTransition | None = None
    prediction: VLAResult | None = None
    handoff: bool = False
    lifted_arm: str | None = None
    stalled: bool = False
    previous_grip: Any = None
    closing_z: dict[str, float] = field(default_factory=dict)
    snapshots: list[dict[str | None, Any]] = field(default_factory=list)
    chunk_motion: list[Any] = field(default_factory=list)
    grip_first: dict[str | None, bool | None] = field(default_factory=dict)
    grip_now: dict[str | None, bool | None] = field(default_factory=dict)


def _resolve_stop_reason(
    state: _VLACallState,
    *,
    grip_event: str | None,
    action_limit: int,
    effective_requested_max_actions: int,
) -> str:
    """Resolve the single stop reason by priority for a completed VLA segment."""
    assert state.transition is not None
    if state.transition.done:
        return "episode_terminal"
    if state.handoff:
        assert grip_event is not None
        return grip_event
    if state.lifted_arm is not None:
        return "object_lifted"
    if state.stalled:
        return "no_motion"
    if state.actions_executed < action_limit:
        return "timeout"
    return "step_limit" if action_limit < effective_requested_max_actions else "action_limit"


def build_success_payload(
    episode: RobotEpisode,
    state: _VLACallState,
    *,
    action_receipts: bool,
    stall_policy: VLAStallPolicy | None,
    min_actions: int | None,
    requested_max_actions: int,
    effective_requested_max_actions: int,
    action_limit: int,
    grip_event: str | None,
    measure_jaws: bool,
    initial_gaps: dict[str, float],
    measured_motion_fn: Callable[
        [PublicRobotObservation, PublicRobotObservation], list[dict[str, Any]]
    ] = _measured_motion,
    jaw_openings_fn: Callable[[RobotEpisode], dict[str, float]] = jaw_openings_m,
    chunk_motion_summary_fn: Callable[..., dict[str, Any]] = _chunk_motion_summary,
) -> dict[str, Any]:
    """Verify final step accounting and assemble the confirmed tool response payload."""
    assert (
        state.transition is not None
        and state.prediction is not None
        and state.first_observation is not None
        and state.episode_steps_before is not None
    )
    final_cumulative_steps = episode.status().episode_steps_used
    expected_final_steps = state.episode_steps_before + state.confirmed_simulator_steps
    if final_cumulative_steps != expected_final_steps:
        raise RuntimeError(
            "backend cumulative episode steps do not match confirmed actions: "
            f"expected {expected_final_steps}, got {final_cumulative_steps}"
        )
    payload: dict[str, Any] = {
        "actions_requested": state.actions_requested,
        "actions_executed": state.actions_executed,
        "simulator_steps_executed": state.confirmed_simulator_steps,
        # Internal accounting: the Agent projection deliberately omits
        # these provider/runtime metrics from model-visible feedback.
        "vla_inference_calls": state.vla_inference_calls,
        "action_chunks": state.action_chunks,
        "inference_metadata": state.inference_metadata,
    }
    reason = _resolve_stop_reason(
        state,
        grip_event=grip_event,
        action_limit=action_limit,
        effective_requested_max_actions=effective_requested_max_actions,
    )
    if reason == "object_lifted":
        payload["holding_arm"] = state.lifted_arm
    if action_receipts:
        payload.update(
            stop_reason=reason,
            requested_max_actions=requested_max_actions,
            effective_max_actions=action_limit,
            episode_steps_before=state.episode_steps_before,
            episode_steps_used=final_cumulative_steps,
        )
        # Motion is descriptive only: an unreadable endpoint pair must
        # not turn an executed segment into a failed call.
        try:
            motion = measured_motion_fn(state.first_observation, state.transition.observation)
            final_gaps = jaw_openings_fn(episode) if measure_jaws else {}
            for arm in motion:
                name = arm["arm"]
                if name in initial_gaps and name in final_gaps:
                    arm["jaw_opening_m"] = [initial_gaps[name], final_gaps[name]]
            payload["measured_motion"] = motion
        except Exception:  # noqa: BLE001 - omit the optional receipt row set
            pass
    elif grip_event is not None or stall_policy is not None:
        # The opt-in stall policy always reports why the call ended.
        payload["stop_reason"] = reason
    if min_actions is not None:
        payload["min_vla_actions"] = min_actions
    if stall_policy is not None:
        payload["chunk_motion"] = chunk_motion_summary_fn(
            state.chunk_motion, state.grip_first, state.grip_now
        )
    return payload


def build_failure_response(
    episode: RobotEpisode,
    request: ToolRequest,
    exc: Exception,
    state: _VLACallState,
) -> ToolResponse:
    """Assemble a failure response with verified progress or explicit uncertainty."""
    # Provider/runtime accounting stays exact in the raw tool result.
    # Public execution counters are included only if every Backend
    # action returned a valid transition and the cumulative snapshot is
    # still readable and monotone. A lost response may have moved the
    # robot, so publishing the stale cached delta as zero would invite
    # an unsafe retry; report explicit uncertainty instead.
    executed: dict[str, Any] = {"inference_metadata": state.inference_metadata}
    progress_uncertain = state.action_in_flight
    if state.episode_steps_before is not None:
        executed.update(
            {
                "actions_requested": state.actions_requested,
                "vla_inference_calls": state.vla_inference_calls,
                "action_chunks": state.action_chunks,
            }
        )
        if not progress_uncertain:
            try:
                simulator_steps_executed = (
                    episode.status().episode_steps_used - state.episode_steps_before
                )
            except Exception:  # noqa: BLE001 - snapshot loss must not mask exc
                progress_uncertain = True
            else:
                if (
                    simulator_steps_executed < 0
                    or simulator_steps_executed != state.confirmed_simulator_steps
                ):
                    progress_uncertain = True
                else:
                    executed.update(
                        {
                            "actions_executed": state.actions_executed,
                            "simulator_steps_executed": simulator_steps_executed,
                        }
                    )
    return runtime_failure(
        request,
        exc,
        executed=executed,
        progress_uncertain=progress_uncertain,
    )
