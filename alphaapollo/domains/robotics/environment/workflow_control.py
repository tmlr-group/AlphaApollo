"""Deterministic telemetry workflow control plane for robotics episodes.

Data-driven, zero-LLM control plane targeting >= 10% step-waste drivers identified
in P1 trajectory attribution (v2, refined from Round 1 probe trajectories):
1. Rigid empty-grasp carry & in-transit grip-slip zero-step/relay interrupt
   (strictly restricted to rigid ``grasp``; never intercepts ``vla_act`` and
   automatically disabled on deformable/cloth tasks classified at episode start).
2. Exact 6-DOF repeated fault (``unreachable`` or severe ``stalled`` > 3cm)
   zero-step guard — checks both position (<= 1.5cm) AND orientation (<= 10 deg),
   exempts home poses, and only tracks single-arm faults so legitimate yaw/Z
   adjustments and final return-to-home are never falsely rejected.
3. Non-preemptive consecutive-stall Push hint (never preempts P1's built-in
   ``stop_after_failure`` 2-action recovery on a single stall, preventing turn
   inflation) plus cooldown-gated 3D spatial ``DEFER`` reordering Push.
4. Early non-blocking Push hint on any 2nd-hop post-release empty-hand move
   (>= 6cm travel while remaining_steps > 150, max 3/episode, 100-step cooldown)
   plus zero-step no-op empty-move guard.

When normal actions succeed, this controller emits zero extra tokens. Push
receipts are bounded to concise JSON payloads (<= 50 tokens).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.environment.physical_form_routing import (
    classify_opening_physical_form,
)

__all__ = [
    "WORKFLOW_CONTROL_VERSION",
    "WorkflowControlConfig",
    "WorkflowTelemetryController",
    "parse_workflow_control_config",
]

WORKFLOW_CONTROL_VERSION = "workflow_control_v2"

_GRASP_HOLD_MIN_OPENING_M = 0.008
_GRIP_SLIP_MAX_OPENING_M = 0.003
_GRIP_SLIP_MIN_TRAVEL_M = 0.025
_EMPTY_CARRY_LATERAL_M = 0.04
_EMPTY_CARRY_UPWARD_MAX_M = 0.12
_STALL_POS_ERROR_M = 0.015
_SEVERE_STALL_POS_ERROR_M = 0.03
_REPEAT_FAULT_POS_M = 0.015
_REPEAT_FAULT_ANGLE_RAD = 0.1745  # ~10 degrees
# Strictly inside DefaultToolset "precision" arrival tolerance (0.005m, 0.05rad)
# so legitimate fine alignment / re-centering moves are never falsely blocked.
_NOOP_EMPTY_POS_M = 0.004
_NOOP_EMPTY_ANGLE_RAD = 0.03  # ~1.7 degrees
_DEFER_CLUSTER_RADIUS_M = 0.10
_DEFER_MIN_FAILURES = 3
_DEFER_CONSECUTIVE_GRASP_FAILURES = 2
_DEFER_COOLDOWN_ACTIONS = 6
_DEFER_COOLDOWN_STEPS = 50
_EMPTY_TRANSIT_MIN_TRAVEL_M = 0.06
_EMPTY_TRANSIT_MIN_REMAINING_STEPS = 150
_EMPTY_TRANSIT_COOLDOWN_STEPS = 100
_EMPTY_TRANSIT_MAX_HINTS = 3
_HOME_PROXIMITY_M = 0.06


@dataclass(frozen=True, slots=True)
class WorkflowControlConfig:
    """Validated opt-in configuration for deterministic telemetry workflow controls."""

    empty_carry_guard: bool = True
    motion_fault_guard: bool = True
    defer_guard: bool = True
    empty_transit_guard: bool = True

    def identity(self) -> dict[str, Any]:
        return {
            "protocol": WORKFLOW_CONTROL_VERSION,
            "empty_carry_guard": self.empty_carry_guard,
            "motion_fault_guard": self.motion_fault_guard,
            "defer_guard": self.defer_guard,
            "empty_transit_guard": self.empty_transit_guard,
        }


def parse_workflow_control_config(
    raw: Any, *, where: str = "driver.options.workflow_control"
) -> WorkflowControlConfig | None:
    """Validate ``driver.options.workflow_control``; return ``None`` when disabled."""

    if raw is None or raw is False:
        return None
    if raw is True:
        return WorkflowControlConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a boolean or mapping")
    allowed = {
        "enabled",
        "empty_carry_guard",
        "motion_fault_guard",
        "defer_guard",
        "empty_transit_guard",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{where} has unsupported option(s): {', '.join(unknown)}")
    enabled = raw.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError(f"{where}.enabled must be a boolean")
    if not enabled:
        return None
    flags: dict[str, bool] = {}
    for key in (
        "empty_carry_guard",
        "motion_fault_guard",
        "defer_guard",
        "empty_transit_guard",
    ):
        value = raw.get(key, True)
        if type(value) is not bool:
            raise ValueError(f"{where}.{key} must be a boolean")
        flags[key] = value
    if not any(flags.values()):
        return None
    return WorkflowControlConfig(**flags)


def _xyz(pose: Any) -> tuple[float, float, float] | None:
    if not isinstance(pose, (list, tuple)) or len(pose) < 3:
        return None
    coords = pose[:3]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in coords):
        return None
    vals = (float(coords[0]), float(coords[1]), float(coords[2]))
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals


def _pose6(pose: Any) -> tuple[float, float, float, float, float, float] | None:
    if not isinstance(pose, (list, tuple)) or len(pose) != 6:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pose):
        return None
    vals = tuple(float(v) for v in pose)
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals  # type: ignore[return-value]


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _dist_xy(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_diff(a: float, b: float) -> float:
    diff = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(diff)


def _max_rot_diff(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> float:
    return max(_angle_diff(a[3], b[3]), _angle_diff(a[4], b[4]), _angle_diff(a[5], b[5]))


@dataclass
class _ArmState:
    pose: tuple[float, float, float, float, float, float] | None = None
    home_xyz: tuple[float, float, float] | None = None
    opening_m: float | None = None
    holding: bool = False
    grasp_xyz: tuple[float, float, float] | None = None
    grasp_opening_m: float | None = None
    empty_grasp_pending: bool = False
    slipped_pending: bool = False
    consecutive_unreachable: int = 0
    consecutive_stalls: int = 0
    last_fault_pose: tuple[float, float, float, float, float, float] | None = None
    last_fault_kind: str | None = None
    last_fault_age: int = 999
    released_recently: bool = False
    post_release_empty_moves: int = 0


@dataclass
class _RegionCluster:
    x: float
    y: float
    failures: int = 0
    grasp_failures: int = 0
    deferred_count: int = 0


class WorkflowTelemetryController:
    """Per-episode deterministic workflow state machine driven by public tool telemetry."""

    def __init__(self, config: WorkflowControlConfig) -> None:
        self._config = config
        self._arms: dict[str, _ArmState] = {"left": _ArmState(), "right": _ArmState()}
        self._deformable_regime: bool = False
        self._robot_actions: int = 0
        self._last_defer_action: int = -_DEFER_COOLDOWN_ACTIONS
        self._last_defer_step: int = -_DEFER_COOLDOWN_STEPS
        self._last_empty_transit_step: int = -_EMPTY_TRANSIT_COOLDOWN_STEPS
        self._empty_transit_hints_sent: int = 0
        self._clusters: list[_RegionCluster] = []
        self._counts: dict[str, int] = {
            "zero_step_blocks": 0,
            "relay_pauses": 0,
            "push_hints": 0,
            "empty_grasp_blocks": 0,
            "grip_slip_pauses": 0,
            "repeat_fault_blocks": 0,
            "consecutive_unreachable_pushes": 0,
            "consecutive_stall_pushes": 0,
            "noop_move_blocks": 0,
            "defer_pushes": 0,
            "empty_transit_pushes": 0,
            "vla_bypassed": 0,
        }
        self._events: list[dict[str, Any]] = []

    @property
    def deformable_regime(self) -> bool:
        return self._deformable_regime

    def reset(self, *, instruction: str, initial_arms: Mapping[str, Any] | None = None) -> None:
        """Initialize episode state from opening instruction and initial arm telemetry."""

        self._arms = {"left": _ArmState(), "right": _ArmState()}
        decision = classify_opening_physical_form(instruction)
        self._deformable_regime = decision.regime == "deformable_manipulation"
        self._robot_actions = 0
        self._last_defer_action = -_DEFER_COOLDOWN_ACTIONS
        self._last_defer_step = -_DEFER_COOLDOWN_STEPS
        self._last_empty_transit_step = -_EMPTY_TRANSIT_COOLDOWN_STEPS
        self._empty_transit_hints_sent = 0
        self._clusters = []
        for key in self._counts:
            self._counts[key] = 0
        self._events = []
        if isinstance(initial_arms, Mapping):
            self._ingest_arms(initial_arms, record_home=True)

    def snapshot(self) -> dict[str, Any]:
        return {
            "version": WORKFLOW_CONTROL_VERSION,
            "config": self._config.identity(),
            "deformable_regime": self._deformable_regime,
            "counts": dict(self._counts),
            "events": list(self._events[-64:]),
        }

    def _record_event(self, kind: str, payload: Mapping[str, Any]) -> None:
        if len(self._events) < 256:
            self._events.append({"kind": kind, **dict(payload)})

    def _ingest_arms(self, arms: Mapping[str, Any], *, record_home: bool = False) -> None:
        for arm_name, entry in arms.items():
            if arm_name not in self._arms or not isinstance(entry, Mapping):
                continue
            state = self._arms[arm_name]
            pose = _pose6(entry.get("pose"))
            if pose is not None:
                state.pose = pose
                if record_home and state.home_xyz is None:
                    state.home_xyz = pose[:3]
            if record_home:
                home = _xyz(entry.get("home_pose"))
                if home is not None:
                    state.home_xyz = home
            opening = entry.get("opening_m")
            if isinstance(opening, (int, float)) and not isinstance(opening, bool):
                if math.isfinite(opening):
                    state.opening_m = float(opening)

    def _move_targets(
        self, arguments: Mapping[str, Any]
    ) -> dict[str, tuple[float, float, float, float, float, float]]:
        raw = arguments.get("targets")
        if not isinstance(raw, list):
            return {}
        targets: dict[str, tuple[float, float, float, float, float, float]] = {}
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            arm = item.get("arm")
            pose = _pose6(item.get("pose"))
            if arm in self._arms and pose is not None:
                targets[arm] = pose
        return targets

    def _grasp_arms(self, arguments: Mapping[str, Any]) -> list[str]:
        arms = arguments.get("arms")
        if isinstance(arms, list):
            return [a for a in arms if a in self._arms]
        arm = arguments.get("arm")
        if arm in self._arms:
            return [arm]
        return []

    def _is_near_home(self, state: _ArmState, target_xyz: tuple[float, float, float]) -> bool:
        return (
            state.home_xyz is not None and _dist3(state.home_xyz, target_xyz) <= _HOME_PROXIMITY_M
        )

    def _record_region_failure(
        self,
        xy: tuple[float, float],
        *,
        is_grasp_fault: bool,
        steps_used: int,
    ) -> dict[str, Any] | None:
        if not self._config.defer_guard:
            return None
        cluster = None
        for existing in self._clusters:
            if _dist_xy((existing.x, existing.y), xy) <= _DEFER_CLUSTER_RADIUS_M:
                cluster = existing
                break
        if cluster is None:
            cluster = _RegionCluster(x=xy[0], y=xy[1])
            self._clusters.append(cluster)
        else:
            n = cluster.failures + 1
            cluster.x = (cluster.x * cluster.failures + xy[0]) / n
            cluster.y = (cluster.y * cluster.failures + xy[1]) / n
        cluster.failures += 1
        if is_grasp_fault:
            cluster.grasp_failures += 1

        triggered = (
            cluster.failures >= _DEFER_MIN_FAILURES
            or cluster.grasp_failures >= _DEFER_CONSECUTIVE_GRASP_FAILURES
        )
        cooldown_ok = (
            self._robot_actions - self._last_defer_action >= _DEFER_COOLDOWN_ACTIONS
            and steps_used - self._last_defer_step >= _DEFER_COOLDOWN_STEPS
        )
        if not (triggered and cooldown_ok):
            return None

        self._last_defer_action = self._robot_actions
        self._last_defer_step = steps_used
        cluster.deferred_count += 1
        cluster.failures = 0
        cluster.grasp_failures = 0
        self._counts["defer_pushes"] += 1
        self._counts["push_hints"] += 1
        event = {
            "event": "defer_target",
            "region_xy": [round(cluster.x, 3), round(cluster.y, 3)],
            "hint": (
                f"DEFER: repeated faults near ({cluster.x:.2f},{cluster.y:.2f}); "
                "switch to another untouched target first, then retry later."
            ),
        }
        self._record_event("defer_target", event)
        return event

    # ------------------------------------------------------------------
    # Pre-dispatch zero-step gate
    # ------------------------------------------------------------------
    def before_tool(
        self,
        tool_id: str,
        arguments: Mapping[str, Any],
        *,
        is_relayed: bool = False,
    ) -> dict[str, Any] | None:
        """Return a zero-step ``workflow_pause`` payload to refuse dispatch, or ``None``."""

        # Hard guard (PR #887): NEVER intercept vla_act.
        if tool_id == "vla_act":
            self._counts["vla_bypassed"] += 1
            return None

        if tool_id != "move":
            return None

        targets = self._move_targets(arguments)
        if not targets:
            return None

        # 1. Rigid empty-grasp / post-slip carry guard (disabled on deformable/cloth).
        if self._config.empty_carry_guard and not self._deformable_regime:
            for arm, pose in targets.items():
                state = self._arms[arm]
                if not (state.empty_grasp_pending or state.slipped_pending):
                    continue
                target_xyz = pose[:3]
                if state.pose is not None:
                    dx = target_xyz[0] - state.pose[0]
                    dy = target_xyz[1] - state.pose[1]
                    dz = target_xyz[2] - state.pose[2]
                    lateral = math.hypot(dx, dy)
                    is_small_retract = (
                        lateral <= _EMPTY_CARRY_LATERAL_M and 0.0 <= dz <= _EMPTY_CARRY_UPWARD_MAX_M
                    )
                    if is_small_retract:
                        continue
                reason = "grip_slip_carry" if state.slipped_pending else "empty_grasp_carry"
                state.empty_grasp_pending = False
                state.slipped_pending = False
                self._counts["zero_step_blocks"] += 1
                self._counts["empty_grasp_blocks"] += 1
                if is_relayed:
                    self._counts["relay_pauses"] += 1
                pause = {
                    "event": reason,
                    "arm": arm,
                    "zero_step": True,
                    "hint": (
                        f"Stopped empty carry on {arm}: rigid grasp missed/slipped. "
                        "Open gripper, re-locate center, and re-grasp."
                    ),
                }
                self._record_event(reason, pause)
                return pause

        # 2. Exact 6-DOF repeated unreachable / severe-stall zero-step guard.
        # Checks both position (<=1.5cm) AND orientation (<=10 deg), and exempts home poses,
        # so legitimate yaw/Z adjustments and final return-to-home are never falsely blocked.
        if self._config.motion_fault_guard and len(targets) == 1:
            arm, pose = next(iter(targets.items()))
            state = self._arms[arm]
            if (
                state.last_fault_pose is not None
                and state.last_fault_age <= 2
                and not self._is_near_home(state, pose[:3])
                and _dist3(state.last_fault_pose[:3], pose[:3]) <= _REPEAT_FAULT_POS_M
                and _max_rot_diff(state.last_fault_pose, pose) <= _REPEAT_FAULT_ANGLE_RAD
            ):
                kind = state.last_fault_kind or "fault"
                self._counts["zero_step_blocks"] += 1
                self._counts["repeat_fault_blocks"] += 1
                if is_relayed:
                    self._counts["relay_pauses"] += 1
                pause = {
                    "event": f"repeat_{kind}",
                    "arm": arm,
                    "zero_step": True,
                    "hint": (
                        f"Identical 6-DOF target just {kind} on {arm}; change Z/yaw, "
                        "switch arm, or defer target."
                    ),
                }
                self._record_event(f"repeat_{kind}", pause)
                return pause

        # 3. Zero-step block on redundant no-op empty-hand move (already at target 6-DOF pose).
        if self._config.empty_transit_guard and len(targets) == 1:
            arm, pose = next(iter(targets.items()))
            state = self._arms[arm]
            if (
                not state.holding
                and state.pose is not None
                and not self._is_near_home(state, pose[:3])
                and _dist3(state.pose[:3], pose[:3]) <= _NOOP_EMPTY_POS_M
                and _max_rot_diff(state.pose, pose) <= _NOOP_EMPTY_ANGLE_RAD
            ):
                self._counts["zero_step_blocks"] += 1
                self._counts["noop_move_blocks"] += 1
                if is_relayed:
                    self._counts["relay_pauses"] += 1
                pause = {
                    "event": "noop_empty_move",
                    "arm": arm,
                    "zero_step": True,
                    "hint": (
                        f"{arm} is already within 4mm/2deg of target; "
                        "skip redundant empty move and proceed."
                    ),
                }
                self._record_event("noop_empty_move", pause)
                return pause

        return None

    # ------------------------------------------------------------------
    # Post-dispatch telemetry update & Push generation
    # ------------------------------------------------------------------
    def after_tool(
        self,
        tool_id: str,
        arguments: Mapping[str, Any],
        receipt: Mapping[str, Any] | None,
        *,
        steps_used: int,
        remaining_steps: int | None,
        is_relayed: bool = False,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Update telemetry after a dispatched tool; return ``(workflow_pause, workflow_push)``."""

        # Hard guard (PR #887): NEVER intercept or penalize vla_act; only resync
        # arm telemetry and clear stale rigid-grasp/fault flags after VLA control.
        if tool_id == "vla_act":
            self._counts["vla_bypassed"] += 1
            if isinstance(receipt, Mapping):
                arms_block = receipt.get("arms")
                if isinstance(arms_block, Mapping):
                    self._ingest_arms(arms_block)
            for state in self._arms.values():
                state.holding = False
                state.grasp_xyz = None
                state.grasp_opening_m = None
                state.empty_grasp_pending = False
                state.slipped_pending = False
                state.consecutive_unreachable = 0
                state.consecutive_stalls = 0
                state.last_fault_pose = None
                state.last_fault_kind = None
                state.last_fault_age = 999
                state.released_recently = False
                state.post_release_empty_moves = 0
            return None, None

        if not isinstance(receipt, Mapping):
            return None, None

        arms_block = receipt.get("arms")
        if tool_id in {"move", "grasp", "release", "wait"}:
            self._robot_actions += 1
            for state in self._arms.values():
                state.last_fault_age += 1

        if tool_id in {"observe", "locate"}:
            if isinstance(arms_block, Mapping):
                self._ingest_arms(arms_block)
            return None, None

        pre_poses = {name: state.pose for name, state in self._arms.items()}
        if isinstance(arms_block, Mapping):
            self._ingest_arms(arms_block)

        if tool_id == "release":
            for arm in self._grasp_arms(arguments) or list(self._arms):
                state = self._arms[arm]
                was_holding = state.holding
                state.holding = False
                state.grasp_xyz = None
                state.grasp_opening_m = None
                state.empty_grasp_pending = False
                state.slipped_pending = False
                state.consecutive_unreachable = 0
                state.consecutive_stalls = 0
                if was_holding:
                    state.released_recently = True
                    state.post_release_empty_moves = 0
            return None, None

        if tool_id == "grasp":
            pause: dict[str, Any] | None = None
            push: dict[str, Any] | None = None
            grasp_arms = self._grasp_arms(arguments)
            if not grasp_arms and isinstance(arms_block, Mapping):
                grasp_arms = [
                    a
                    for a in arms_block
                    if a in self._arms
                    and isinstance(arms_block[a], Mapping)
                    and "contact" in arms_block[a]
                ]
            for arm in grasp_arms:
                state = self._arms[arm]
                state.released_recently = False
                state.post_release_empty_moves = 0
                state.consecutive_unreachable = 0
                state.consecutive_stalls = 0
                entry = arms_block.get(arm) if isinstance(arms_block, Mapping) else None
                if not isinstance(entry, Mapping):
                    continue
                contact = entry.get("contact")
                opening = entry.get("opening_m")
                if self._deformable_regime:
                    # Cloth compresses to 0.00mm; never mark empty_grasp or grip-slip on cloth.
                    state.holding = False
                    state.empty_grasp_pending = False
                    state.slipped_pending = False
                    continue
                if (
                    contact is True
                    and not isinstance(opening, bool)
                    and isinstance(opening, (int, float))
                    and math.isfinite(opening)
                    and opening >= _GRASP_HOLD_MIN_OPENING_M
                ):
                    state.holding = True
                    state.grasp_xyz = state.pose[:3] if state.pose is not None else None
                    state.grasp_opening_m = float(opening)
                    state.empty_grasp_pending = False
                    state.slipped_pending = False
                elif contact is False:
                    state.holding = False
                    state.grasp_xyz = None
                    state.grasp_opening_m = None
                    state.empty_grasp_pending = True
                    if state.pose is not None:
                        defer = self._record_region_failure(
                            (state.pose[0], state.pose[1]),
                            is_grasp_fault=True,
                            steps_used=steps_used,
                        )
                        if defer is not None:
                            if is_relayed:
                                pause = defer
                            else:
                                push = defer
            return pause, push

        if tool_id == "move":
            return self._after_move(
                arguments=arguments,
                receipt=receipt,
                pre_poses=pre_poses,
                steps_used=steps_used,
                remaining_steps=remaining_steps,
                is_relayed=is_relayed,
            )

        return None, None

    def _after_move(
        self,
        *,
        arguments: Mapping[str, Any],
        receipt: Mapping[str, Any],
        pre_poses: Mapping[str, tuple[float, float, float, float, float, float] | None],
        steps_used: int,
        remaining_steps: int | None,
        is_relayed: bool,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        stop_reason = receipt.get("stop_reason")
        move_steps = receipt.get("steps_used")
        arms_block = receipt.get("arms")
        targets = self._move_targets(arguments)
        pause: dict[str, Any] | None = None
        push: dict[str, Any] | None = None

        # 1. Check grip slip during rigid carry (G-3).
        if self._config.empty_carry_guard and not self._deformable_regime:
            for arm, state in self._arms.items():
                if not state.holding or state.grasp_xyz is None or state.pose is None:
                    continue
                travel = _dist3(state.grasp_xyz, state.pose[:3])
                if (
                    travel >= _GRIP_SLIP_MIN_TRAVEL_M
                    and state.opening_m is not None
                    and state.opening_m <= _GRIP_SLIP_MAX_OPENING_M
                ):
                    state.holding = False
                    state.slipped_pending = True
                    grasp_xy = (state.grasp_xyz[0], state.grasp_xyz[1])
                    state.grasp_xyz = None
                    state.grasp_opening_m = None
                    self._counts["grip_slip_pauses"] += 1
                    if is_relayed:
                        self._counts["relay_pauses"] += 1
                    pause = {
                        "event": "grip_slip",
                        "arm": arm,
                        "hint": (
                            f"Object slipped from {arm} during motion (jaw closed); "
                            "stop carry, open gripper, and inspect scene."
                        ),
                    }
                    self._record_event("grip_slip", pause)
                    defer = self._record_region_failure(
                        grasp_xy, is_grasp_fault=True, steps_used=steps_used
                    )
                    if defer is not None:
                        push = defer
                    return pause, push

        # 2. Check unreachable moves (only record 6-DOF fault pose on single-arm calls
        # so bimanual IK failures do not poison an individual arm's later move).
        if stop_reason == "unreachable":
            single_arm = len(targets) == 1
            for arm, target_pose in targets.items():
                state = self._arms[arm]
                state.consecutive_unreachable += 1
                state.consecutive_stalls = 0
                if single_arm and not self._is_near_home(state, target_pose[:3]):
                    state.last_fault_pose = target_pose
                    state.last_fault_kind = "unreachable"
                    state.last_fault_age = 0
                defer = self._record_region_failure(
                    (target_pose[0], target_pose[1]),
                    is_grasp_fault=False,
                    steps_used=steps_used,
                )
                if defer is not None:
                    push = defer
                if (
                    self._config.motion_fault_guard
                    and single_arm
                    and state.consecutive_unreachable >= 2
                    and push is None
                ):
                    self._counts["consecutive_unreachable_pushes"] += 1
                    self._counts["push_hints"] += 1
                    push = {
                        "event": "consecutive_unreachable",
                        "arm": arm,
                        "hint": (
                            f"2+ unreachable moves on {arm}; switch arm, "
                            "adjust Z/yaw, or defer target."
                        ),
                    }
                    self._record_event("consecutive_unreachable", push)
            if is_relayed and push is not None and push.get("event") == "defer_target":
                pause, push = push, None
            return pause, push

        for arm in targets:
            self._arms[arm].consecutive_unreachable = 0

        # 3. Check stalls (non-preemptive on 1st stall so P1's bash stop_after_failure
        # recovery runs without extra LLM turns; record exact 6-DOF pose for severe stalls
        # so repeating the same colliding pose is zero-step blocked).
        if stop_reason == "stalled" and isinstance(arms_block, Mapping):
            single_arm = len(targets) == 1
            for arm, target_pose in targets.items():
                entry = arms_block.get(arm)
                if not isinstance(entry, Mapping):
                    continue
                err = entry.get("position_error_m")
                if (
                    isinstance(err, bool)
                    or not isinstance(err, (int, float))
                    or not math.isfinite(err)
                    or err <= _STALL_POS_ERROR_M
                ):
                    self._arms[arm].consecutive_stalls = 0
                    continue
                state = self._arms[arm]
                state.consecutive_stalls += 1
                if (
                    single_arm
                    and err > _SEVERE_STALL_POS_ERROR_M
                    and not self._is_near_home(state, target_pose[:3])
                ):
                    state.last_fault_pose = target_pose
                    state.last_fault_kind = "stalled"
                    state.last_fault_age = 0
                defer = self._record_region_failure(
                    (target_pose[0], target_pose[1]),
                    is_grasp_fault=False,
                    steps_used=steps_used,
                )
                if defer is not None:
                    push = defer
                if (
                    self._config.motion_fault_guard
                    and state.consecutive_stalls >= 2
                    and push is None
                ):
                    self._counts["consecutive_stall_pushes"] += 1
                    self._counts["push_hints"] += 1
                    push = {
                        "event": "consecutive_stall",
                        "arm": arm,
                        "hint": (
                            f"2+ stalls on {arm} ({err * 100:.1f}cm short); "
                            "lift clear +8cm vertically first, then re-plan pitch/path."
                        ),
                    }
                    self._record_event("consecutive_stall", push)
            if is_relayed and push is not None and push.get("event") == "defer_target":
                pause, push = push, None
            return pause, push

        for arm in targets:
            self._arms[arm].consecutive_stalls = 0

        # 4. Early non-blocking Push hint on any 2nd-hop post-release empty-hand move
        # (>= 6cm travel after release -> retreat), regardless of whether it targets home.
        if stop_reason == "reached":
            if (
                self._config.empty_transit_guard
                and len(targets) == 1
                and self._empty_transit_hints_sent < _EMPTY_TRANSIT_MAX_HINTS
                and (
                    remaining_steps is None or remaining_steps > _EMPTY_TRANSIT_MIN_REMAINING_STEPS
                )
                and steps_used - self._last_empty_transit_step >= _EMPTY_TRANSIT_COOLDOWN_STEPS
            ):
                arm, target_pose = next(iter(targets.items()))
                state = self._arms[arm]
                if not state.holding and state.released_recently:
                    state.post_release_empty_moves += 1
                    pre = pre_poses.get(arm)
                    travel = _dist3(pre[:3], target_pose[:3]) if pre is not None else 0.0
                    if (
                        state.post_release_empty_moves >= 2
                        and travel >= _EMPTY_TRANSIT_MIN_TRAVEL_M
                    ):
                        self._last_empty_transit_step = steps_used
                        self._empty_transit_hints_sent += 1
                        state.released_recently = False
                        self._counts["empty_transit_pushes"] += 1
                        self._counts["push_hints"] += 1
                        step_note = (
                            f" ({int(move_steps)} steps)"
                            if not isinstance(move_steps, bool)
                            and isinstance(move_steps, (int, float))
                            and math.isfinite(move_steps)
                            and move_steps > 0
                            else ""
                        )
                        push = {
                            "event": "empty_transit_overhead",
                            "arm": arm,
                            "hint": (
                                f"2nd-hop empty move after release{step_note}. "
                                "Fold retreat into next hover or bimanual move; "
                                "skip separate camera-clear park."
                            ),
                        }
                        self._record_event("empty_transit_overhead", push)
            else:
                for arm in targets:
                    state = self._arms[arm]
                    if not state.holding and state.released_recently:
                        state.post_release_empty_moves += 1

        return pause, push
