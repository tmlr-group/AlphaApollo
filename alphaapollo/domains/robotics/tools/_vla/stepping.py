# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Chunk prediction and bounded native-action stepping helpers for ``VLAActTool``."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    PublicRobotTransition,
    RobotEpisode,
)
from alphaapollo.domains.robotics.runtime.evidence import (
    actions_from_occurrence,
    occurrence,
)
from alphaapollo.domains.robotics.tools._shared import jaw_openings_m, json_mapping
from alphaapollo.domains.robotics.tools._vla.contracts import VLAProvider, VLARequest
from alphaapollo.domains.robotics.tools._vla.receipts import _VLACallState
from alphaapollo.domains.robotics.tools._vla.telemetry import (
    VLAStallPolicy,
    _displacement_m,
    _ee_positions,
    _gripper_closed,
    _lifted_arm,
)


def predict_chunk(
    provider: VLAProvider,
    state: _VLACallState,
    *,
    instruction: str,
    observation: PublicRobotObservation,
    remaining_actions: int,
    tool_deadline: float | None,
    now: float,
) -> tuple[VLAResult, Any]:
    """Run one provider prediction, record evidence metadata, and validate the chunk."""
    state.vla_inference_calls += 1
    provider_request = VLARequest(
        instruction=instruction,
        observation=observation,
        max_actions=remaining_actions,
        # A provider timeout quarantines the shared adapter. An episode
        # deadline only prevents dispatch of its late prediction.
        timeout_s=None if tool_deadline is None else tool_deadline - now,
    )
    with occurrence(
        "provider",
        input=provider_request.to_payload(),
        remote_model_evidence="unavailable",
    ) as provider_scope:
        prediction = provider.predict(provider_request)
    # Preserve each returned result before validating or executing it.
    # RobotEnvironment records the raw response for trajectory evidence
    # while its Agent projection omits this private field.
    if provider_scope is not None:
        provider_scope.journal.update(
            provider_scope.parent_id,
            exposed_action_count=len(prediction.actions),
            provider=prediction.provider,
            model=prediction.model,
        )
    state.inference_metadata.append(
        json_mapping(
            prediction.metadata,
            path=f"$.inference_metadata[{len(state.inference_metadata)}]",
        )
    )
    if len(prediction.actions) > remaining_actions:
        raise ValueError(
            f"VLA provider returned {len(prediction.actions)} actions; limit is {remaining_actions}"
        )
    if not prediction.actions:
        # A duck-typed provider can return an empty sequence on any
        # iteration; without progress the loop would spin forever.
        raise RuntimeError("VLA provider returned no executable actions")
    state.prediction = prediction
    state.action_chunks += 1
    state.actions_requested += len(prediction.actions)
    return prediction, provider_scope


def execute_action(
    episode: RobotEpisode,
    state: _VLACallState,
    action: Any,
) -> PublicRobotTransition:
    """Execute one native robot action and enforce exact +1 cumulative step progress."""
    assert state.episode_steps_before is not None
    state.action_in_flight = True
    transition = episode.execute(action)
    if not isinstance(transition, PublicRobotTransition):
        raise TypeError("episode.execute() must return PublicRobotTransition")
    next_actions_executed = state.actions_executed + 1
    expected_cumulative_steps = state.episode_steps_before + next_actions_executed
    if transition.status.episode_steps_used != expected_cumulative_steps:
        raise RuntimeError(
            "one RobotAction must advance cumulative backend steps_used "
            "by exactly one: "
            f"expected {expected_cumulative_steps}, "
            f"got {transition.status.episode_steps_used}"
        )
    state.transition = transition
    state.actions_executed = next_actions_executed
    state.confirmed_simulator_steps = next_actions_executed
    state.action_in_flight = False
    return transition


def _track_stall_gripper_step(
    episode: RobotEpisode,
    state: _VLACallState,
    grip_changes: dict[str | None, int],
) -> None:
    grip_next = _gripper_closed(episode)
    for arm, closed in grip_next.items():
        before = state.grip_now.get(arm)
        if type(before) is bool and type(closed) is bool and before != closed:
            grip_changes[arm] = grip_changes.get(arm, 0) + 1
    state.grip_now = grip_next


def _should_stop_after_action(
    episode: RobotEpisode,
    state: _VLACallState,
    transition: PublicRobotTransition,
    *,
    lift_watch: bool,
    grip_event: str | None,
    read_grip: Any,
    desired_grip: bool,
    jaw_openings_fn: Callable[[RobotEpisode], dict[str, float]],
    lifted_arm_fn: Callable[[Any, Any, dict[str, float]], str | None],
) -> bool:
    if transition.done:
        return True
    if lift_watch:
        state.lifted_arm = lifted_arm_fn(
            jaw_openings_fn(episode), transition.observation, state.closing_z
        )
        if state.lifted_arm is not None:
            return True
    if grip_event is not None:
        current_grip = read_grip()
        state.handoff = state.previous_grip is (not desired_grip) and current_grip is desired_grip
        state.previous_grip = current_grip
        if state.handoff:
            return True
    return False


def _record_chunk_motion(
    state: _VLACallState,
    chunk_actions: int,
    grip_changes: dict[str | None, int],
) -> None:
    assert state.transition is not None
    state.snapshots.append(_ee_positions(state.transition.observation))
    before, after = state.snapshots[-2], state.snapshots[-1]
    moved = {arm: _displacement_m(before.get(arm), after.get(arm)) for arm in before | after}
    state.chunk_motion.append((chunk_actions, moved, grip_changes))


def execute_chunk(
    episode: RobotEpisode,
    state: _VLACallState,
    prediction: VLAResult,
    provider_scope: Any,
    *,
    stall_policy: VLAStallPolicy | None,
    deadline: float | None,
    lift_watch: bool,
    grip_event: str | None,
    read_grip: Any,
    desired_grip: bool,
    execute_action_fn: Callable[[_VLACallState, Any], PublicRobotTransition],
    now_fn: Callable[[], float] = time.monotonic,
    jaw_openings_fn: Callable[[RobotEpisode], dict[str, float]] = jaw_openings_m,
    lifted_arm_fn: Callable[[Any, Any, dict[str, float]], str | None] = _lifted_arm,
) -> PublicRobotTransition:
    """Step through one predicted chunk, checking deadline and early-stop triggers."""
    grip_changes: dict[str | None, int] = {}
    chunk_actions = 0
    for action in actions_from_occurrence(prediction.actions, provider_scope):
        # Inference and completed native steps consume the same deadline.
        # Never abandon a step in flight or start another after expiry.
        if deadline is not None and now_fn() >= deadline:
            if state.transition is None:
                raise TimeoutError("vla_act timeout budget exhausted before any action executed")
            break
        transition = execute_action_fn(state, action)
        if stall_policy is not None:
            chunk_actions += 1
            _track_stall_gripper_step(episode, state, grip_changes)
        if _should_stop_after_action(
            episode,
            state,
            transition,
            lift_watch=lift_watch,
            grip_event=grip_event,
            read_grip=read_grip,
            desired_grip=desired_grip,
            jaw_openings_fn=jaw_openings_fn,
            lifted_arm_fn=lifted_arm_fn,
        ):
            break
    assert state.transition is not None
    if stall_policy is not None and chunk_actions:
        _record_chunk_motion(state, chunk_actions, grip_changes)
    return state.transition
