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
from dataclasses import KW_ONLY, dataclass, field, replace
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
            if p0 is None or p1 is None or len(p0) != len(p1)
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


@dataclass(frozen=True, slots=True)
class VLAStallPolicy:
    """Opt-in early stop when public end-effector positions stop moving.

    The check uses only proprioceptive end-effector positions from the
    observations the loop already holds. ``window_replans`` consecutive
    re-predictions in which every arm stays within ``min_ee_motion_m`` of
    its position at the start of the window end the call with
    ``stop_reason="no_motion"``.
    """

    window_replans: int
    min_ee_motion_m: float

    def __post_init__(self) -> None:
        _positive_int(self.window_replans, name="window_replans")
        value = self.min_ee_motion_m
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("min_ee_motion_m must be finite and positive")


def _ee_positions(observation: PublicRobotObservation) -> dict[str | None, Any]:
    """Map each arm (``None`` for single-arm) to ``(frame, position)`` or ``None``."""
    if observation.arms:
        items = observation.arms.items()
    else:
        items = [(None, observation.proprioception)]
    snapshot: dict[str | None, Any] = {}
    for name, arm in items:
        position = None if arm is None else arm.end_effector_position_m
        snapshot[name] = None if position is None else (arm.end_effector_frame, tuple(position))
    return snapshot


def _displacement_m(before: Any, after: Any) -> float | None:
    if before is None or after is None or before[0] != after[0]:
        return None
    return math.dist(before[1], after[1])


def detect_stall(snapshots: list[dict[str | None, Any]], policy: VLAStallPolicy) -> bool:
    """True when every arm stayed within the threshold across the last window.

    ``snapshots`` holds one end-effector snapshot per replan boundary (the
    first observation, then the end of each executed chunk). Unknown
    positions, frame changes or a changed arm set never count as a stall.
    """
    window = policy.window_replans
    if len(snapshots) < window + 1:
        return False
    recent = snapshots[-(window + 1) :]
    anchor = recent[0]
    if not anchor or any(set(s) != set(anchor) for s in recent):
        return False
    for arm, start in anchor.items():
        for snap in recent[1:]:
            moved = _displacement_m(start, snap[arm])
            if moved is None or moved >= policy.min_ee_motion_m:
                return False
    return True


def _gripper_closed(episode: RobotEpisode) -> dict[str | None, bool | None]:
    """Read last public gripper commands; empty when the episode exposes none."""
    try:
        named = getattr(episode, "gripper_commands", None)
        if callable(named):
            commands = named()
            if commands:
                return dict(commands)
        single = getattr(episode, "gripper_command", None)
        if callable(single):
            return {None: single()}
    except Exception:  # noqa: BLE001 - an unreadable command is reported as unknown
        pass
    return {}


# Trailing chunks listed in ``chunk_motion``; the Agent feedback stream is small.
CHUNK_MOTION_REPORTED = 6


def _chunk_motion_summary(
    chunks: list[tuple[int, dict[str | None, float | None], dict[str | None, int]]],
    grip_start: dict[str | None, bool | None],
    grip_end: dict[str | None, bool | None],
) -> dict[str, Any]:
    """Compact public per-chunk facts for the trailing chunks of one call.

    Per arm: net end-effector translation across each chunk (metres, 0.1 mm
    resolution), the commanded gripper state at call start/end and the number
    of command changes inside each chunk.
    """
    recent = chunks[-CHUNK_MOTION_REPORTED:]
    arms = dict.fromkeys(arm for _, moved, _ in recent for arm in moved)
    rows = []
    for arm in arms:
        row: dict[str, Any] = {
            "arm": arm,
            "eef_displacement_m": [
                None if moved.get(arm) is None else round(moved[arm], 4) for _, moved, _ in recent
            ],
        }
        if arm in grip_start or arm in grip_end:
            row["gripper_closed"] = [grip_start.get(arm), grip_end.get(arm)]
            row["gripper_changes"] = [changes.get(arm, 0) for _, _, changes in recent]
        rows.append(row)
    return {
        "chunks": len(chunks),
        "chunk_actions": [actions for actions, _, _ in recent],
        "arms": rows,
    }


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


@dataclass(slots=True)
class VLAActTool:
    """Execute a provider-planned action chunk within a bounded action budget.

    ``default_max_actions`` applies when the model omits the argument;
    ``max_actions_limit`` is the ceiling it may never exceed.  A composition
    that narrows the ceiling should narrow the advertised schema with
    :func:`vla_act_spec` too, so the model is told the bound it is held to.
    ``action_receipts`` opts in to the stop reason, requested/effective limits,
    step accounting and measured endpoint motion on every confirmed segment;
    when off, ``stop_reason`` is reported only for a gripper handoff request.
    """

    provider: VLAProvider
    episode: RobotEpisode
    default_max_actions: int = 25
    max_actions_limit: int = MAX_ACTIONS_LIMIT
    action_receipts: bool = False
    measured_jaw_openings: bool = False
    stall_policy: VLAStallPolicy | None = None
    _: KW_ONLY
    min_actions: int | None = None
    episode_deadline_monotonic: float | None = None

    def __post_init__(self) -> None:
        if self.stall_policy is not None and not isinstance(self.stall_policy, VLAStallPolicy):
            raise TypeError("stall_policy must be VLAStallPolicy")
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
        if type(self.action_receipts) is not bool:
            raise TypeError("action_receipts must be a boolean")
        if self.min_actions is not None:
            self.min_actions = _positive_int(self.min_actions, name="min_actions")
            if self.min_actions > self.max_actions_limit:
                raise ValueError("min_actions must be <= max_actions_limit")
        if type(self.measured_jaw_openings) is not bool:
            raise TypeError("measured_jaw_openings must be a boolean")

    def _resolve_action_budget(
        self,
        raw_max_actions: object,
        context: ExecutionContext,
    ) -> tuple[int, int, int]:
        """Validate, floor, and clamp the per-call action budget."""
        max_actions = raw_max_actions
        # The catalog accepts integral floats for integer parameters.
        if isinstance(max_actions, float) and max_actions.is_integer():
            max_actions = int(max_actions)
        try:
            max_actions = _positive_int(max_actions, name="max_actions")
        except ValueError as exc:
            raise ToolArgumentError(str(exc)) from exc
        if max_actions > self.max_actions_limit:
            raise ToolArgumentError(f"max_actions must be <= {self.max_actions_limit}")
        requested_max_actions = max_actions
        if self.min_actions is not None and max_actions < self.min_actions:
            # The VLA re-predicts per chunk; tiny calls only add overhead.
            max_actions = self.min_actions
        # The environment owns the remaining episode allowance; the
        # model-controlled max_actions can only narrow it. One RobotAction
        # is exactly one native step, so the clamped action budget IS the
        # step budget for this call.
        action_limit = context.effective_max_steps(max_actions)
        if action_limit is None or action_limit < 1:
            raise RuntimeError("vla_act could not resolve a positive action limit")
        return requested_max_actions, max_actions, action_limit

    def _prepare_gripper_handoff(self, grip_event: object) -> tuple[str | None, Any, Any, bool]:
        """Validate an optional gripper-command handoff request and read initial state."""
        if grip_event is None:
            return None, None, None, False
        if grip_event not in ("open_to_closed", "closed_to_open"):
            raise ToolArgumentError("unknown stop_on_gripper_change")
        capabilities = read_robot_action_capabilities(self.episode)
        layout = capabilities.native_layout if capabilities is not None else None
        read_grip = getattr(self.episode, "gripper_command", None)
        if not callable(read_grip) or layout is None or layout.binary_gripper_channel is None:
            raise ToolArgumentError("gripper handoff requires a declared single gripper command")
        return grip_event, read_grip, read_grip(), grip_event == "open_to_closed"

    def _resolve_deadlines(self, context: ExecutionContext) -> tuple[float | None, float | None]:
        """Compute the shared provider timeout deadline and overall loop deadline."""
        total_timeout = context.effective_timeout_s()
        tool_deadline = None if total_timeout is None else _monotonic() + total_timeout
        deadline = self.episode_deadline_monotonic
        if deadline is None:
            deadline = tool_deadline
        elif tool_deadline is not None:
            deadline = min(deadline, tool_deadline)
        return tool_deadline, deadline

    def _predict_chunk(
        self,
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
            prediction = self.provider.predict(provider_request)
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
                f"VLA provider returned {len(prediction.actions)} actions; "
                f"limit is {remaining_actions}"
            )
        if not prediction.actions:
            # A duck-typed provider can return an empty sequence on any
            # iteration; without progress the loop would spin forever.
            raise RuntimeError("VLA provider returned no executable actions")
        state.prediction = prediction
        state.action_chunks += 1
        state.actions_requested += len(prediction.actions)
        return prediction, provider_scope

    def _execute_action(self, state: _VLACallState, action: Any) -> PublicRobotTransition:
        """Execute one native robot action and enforce exact +1 cumulative step progress."""
        assert state.episode_steps_before is not None
        state.action_in_flight = True
        transition = self.episode.execute(action)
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

    def _execute_chunk(
        self,
        state: _VLACallState,
        prediction: VLAResult,
        provider_scope: Any,
        *,
        deadline: float | None,
        lift_watch: bool,
        grip_event: str | None,
        read_grip: Any,
        desired_grip: bool,
    ) -> PublicRobotTransition:
        """Step through one predicted chunk, checking deadline and early-stop triggers."""
        stall = self.stall_policy
        grip_changes: dict[str | None, int] = {}
        chunk_actions = 0
        for action in actions_from_occurrence(prediction.actions, provider_scope):
            # Inference and completed native steps consume the same deadline.
            # Never abandon a step in flight or start another after expiry.
            if deadline is not None and _monotonic() >= deadline:
                if state.transition is None:
                    raise TimeoutError(
                        "vla_act timeout budget exhausted before any action executed"
                    )
                break
            transition = self._execute_action(state, action)
            if stall is not None:
                chunk_actions += 1
                grip_next = _gripper_closed(self.episode)
                for arm, closed in grip_next.items():
                    before = state.grip_now.get(arm)
                    if type(before) is bool and type(closed) is bool and before != closed:
                        grip_changes[arm] = grip_changes.get(arm, 0) + 1
                state.grip_now = grip_next
            if transition.done:
                break
            if lift_watch:
                state.lifted_arm = _lifted_arm(
                    jaw_openings_m(self.episode), transition.observation, state.closing_z
                )
                if state.lifted_arm is not None:
                    break
            if grip_event is not None:
                current_grip = read_grip()
                state.handoff = (
                    state.previous_grip is (not desired_grip) and current_grip is desired_grip
                )
                state.previous_grip = current_grip
                if state.handoff:
                    break
        assert state.transition is not None
        if stall is not None and chunk_actions:
            state.snapshots.append(_ee_positions(state.transition.observation))
            before, after = state.snapshots[-2], state.snapshots[-1]
            moved = {
                arm: _displacement_m(before.get(arm), after.get(arm)) for arm in before | after
            }
            state.chunk_motion.append((chunk_actions, moved, grip_changes))
        return state.transition

    def _build_success_payload(
        self,
        state: _VLACallState,
        *,
        requested_max_actions: int,
        effective_requested_max_actions: int,
        action_limit: int,
        grip_event: str | None,
        measure_jaws: bool,
        initial_gaps: dict[str, float],
    ) -> dict[str, Any]:
        """Verify final step accounting and assemble the confirmed tool response payload."""
        assert (
            state.transition is not None
            and state.prediction is not None
            and state.first_observation is not None
            and state.episode_steps_before is not None
        )
        final_cumulative_steps = self.episode.status().episode_steps_used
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
        if self.action_receipts:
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
                motion = _measured_motion(state.first_observation, state.transition.observation)
                final_gaps = jaw_openings_m(self.episode) if measure_jaws else {}
                for arm in motion:
                    name = arm["arm"]
                    if name in initial_gaps and name in final_gaps:
                        arm["jaw_opening_m"] = [initial_gaps[name], final_gaps[name]]
                payload["measured_motion"] = motion
            except Exception:  # noqa: BLE001 - omit the optional receipt row set
                pass
        elif grip_event is not None or self.stall_policy is not None:
            # The opt-in stall policy always reports why the call ended.
            payload["stop_reason"] = reason
        if self.min_actions is not None:
            payload["min_vla_actions"] = self.min_actions
        if self.stall_policy is not None:
            payload["chunk_motion"] = _chunk_motion_summary(
                state.chunk_motion, state.grip_first, state.grip_now
            )
        return payload

    def _build_failure_response(
        self,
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
                        self.episode.status().episode_steps_used - state.episode_steps_before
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

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if request.tool_id != VLA_ACT_SPEC.tool_id:
            raise ValueError(f"VLAActTool cannot execute {request.tool_id!r}")
        instruction = request.arguments["instruction"]
        raw_max_actions = request.arguments.get("max_actions", self.default_max_actions)
        state = _VLACallState()
        try:
            requested_max_actions, max_actions, action_limit = self._resolve_action_budget(
                raw_max_actions, context
            )
            initial_status = self.episode.status()
            if initial_status.done:
                raise RuntimeError("the episode is already terminal")
            state.episode_steps_before = initial_status.episode_steps_used

            grip_event, read_grip, state.previous_grip, desired_grip = (
                self._prepare_gripper_handoff(request.arguments.get("stop_on_gripper_change"))
            )
            lift_watch = request.arguments.get("stop_when_object_lifted") is True
            if lift_watch and not jaw_openings_m(self.episode):
                raise ToolArgumentError("stop_when_object_lifted needs measured jaw gaps")

            # Re-predict between chunks until the action budget is spent or the
            # episode ends: one call completes a whole closed-loop skill segment.
            # The call-level timeout is one budget across every re-prediction.
            tool_deadline, deadline = self._resolve_deadlines(context)
            # Physical pad separation is part of the grounded-grasp ablation only.
            measure_jaws = self.action_receipts and self.measured_jaw_openings
            initial_gaps = jaw_openings_m(self.episode) if measure_jaws else {}

            while state.actions_executed < action_limit:
                now = _monotonic()
                if deadline is not None and now >= deadline:
                    if state.transition is None:
                        raise TimeoutError(
                            "vla_act timeout budget exhausted before any action executed"
                        )
                    break
                if self.stall_policy is not None and detect_stall(
                    state.snapshots, self.stall_policy
                ):
                    state.stalled = True
                    break
                observation = self.episode.observe()
                if state.first_observation is None:
                    state.first_observation = observation
                    if self.stall_policy is not None:
                        state.snapshots.append(_ee_positions(observation))
                        state.grip_now = state.grip_first = _gripper_closed(self.episode)
                prediction, provider_scope = self._predict_chunk(
                    state,
                    instruction=instruction,
                    observation=observation,
                    remaining_actions=action_limit - state.actions_executed,
                    tool_deadline=tool_deadline,
                    now=now,
                )
                transition = self._execute_chunk(
                    state,
                    prediction,
                    provider_scope,
                    deadline=deadline,
                    lift_watch=lift_watch,
                    grip_event=grip_event,
                    read_grip=read_grip,
                    desired_grip=desired_grip,
                )
                if transition.done or state.handoff or state.lifted_arm is not None:
                    break

            payload = self._build_success_payload(
                state,
                requested_max_actions=requested_max_actions,
                effective_requested_max_actions=max_actions,
                action_limit=action_limit,
                grip_event=grip_event,
                measure_jaws=measure_jaws,
                initial_gaps=initial_gaps,
            )
            stdout = json.dumps(payload, sort_keys=True)
        except Exception as exc:  # noqa: BLE001 - provider/backend faults are episode data
            return self._build_failure_response(request, exc, state)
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
    "VLAStallPolicy",
    "detect_stall",
]
