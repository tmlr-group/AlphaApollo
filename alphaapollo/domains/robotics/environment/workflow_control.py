"""Non-destructive deterministic telemetry workflow control plane (V3.2).

Data-driven, zero-LLM control plane refined across RoboDojo layout 0-1
trajectories (V1 -> V2/V2.1 -> V3/V3.1 -> V3.2). V3+ eliminates all pre-dispatch
``ToolError`` rejections (``mv_err == 0``) and hard Relay ``workflow_paused``
refusals (``RobotError == 0``) while surfacing concise non-blocking Push hints:

1. Zero pre-dispatch ``ToolError`` rejections (``before_tool`` always returns
   ``None``), guaranteeing ``mv_err == 0`` and eliminating ``KeyError: 'stop_reason'``
   script crashes on defensive hover moves or obstacle-cleared re-approaches.
2. Non-blocking rigid ``grip_slip`` and conditional ``empty_grasp_carry`` Push:
   detects rigid jaw collapse (``grasp_opening >= 8mm``, ``opening <= 3mm``,
   ``drop >= 6mm`` after ``>= 2.5cm`` travel) without refusing a bash script's
   cleanup ``release()``. Clears ``empty_grasp_pending`` after a prompt-prescribed
   vertical lift-check (``+2cm..+12cm`` reached, ``lateral <= 4cm``) or after
   bounded expiry (3 actions / 40 steps), and phrases ``empty_grasp_carry`` as a
   non-imperative observation so thin ``<4mm`` items or intentional pushes are
   never commanded to drop.
3. Full deformable/VLA guards (PR #887): never intercepts or pushes on ``vla_act``
   (only resyncs arm telemetry post-``vla_act``), disables ALL control-plane
   pushes when ``deformable_regime`` is classified at episode start, and disables
   rigid jaw-opening alerts whenever deformable/cloth material cues appear in the
   opening instruction.
4. Progress-aware ``unreachable`` / ``stalled`` Push hints: imports
   ``STALL_TOLERANCE_M`` directly from ``robot_relay``, uses ``unreachable_arms``
   when reported on bimanual moves, adds cooldown to ``consecutive_unreachable``,
   and excludes closed-jaw / non-holding contact presses from grasp/place stall
   accounting.
5. Progress-aware, time-windowed spatial ``DEFER`` Push (never hard-pauses bash):
   prunes faults older than 150 steps or 12 actions, clears clusters on grasp or
   transport release within 12cm, and uses neutral wording without assuming other
   untouched targets exist.
6. Direct-only, non-home 2nd-hop ``empty_transit_overhead`` Push: fires only on
   direct post-release empty-hand moves away from home pose (``>= 6cm`` travel,
   within 4 actions / 60 steps of release, ``remaining_steps > 150``, 100-step
   cooldown, max 3/episode).

Threshold provenance: numeric thresholds and step windows were tuned iteratively
on RoboDojo layout 0-1 episodes (default 400-1000 step budgets) across V1-V3.2.
Normal actions emit zero extra tokens. Every anomaly Push payload is bounded to
concise JSON (<= 50 tokens).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.environment.physical_form_routing import (
    classify_opening_physical_form,
    has_deformable_material_cue,
)
from alphaapollo.domains.robotics.environment.robot_relay import STALL_TOLERANCE_M

__all__ = [
    "WORKFLOW_CONTROL_IMPLEMENTATION_SHA256",
    "WORKFLOW_CONTROL_VERSION",
    "WorkflowControlConfig",
    "WorkflowTelemetryController",
    "parse_workflow_control_config",
]

WORKFLOW_CONTROL_VERSION = "workflow_control_v3_2"
WORKFLOW_CONTROL_IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[
    :16
]

_GRASP_HOLD_MIN_OPENING_M = 0.008
_GRIP_SLIP_MAX_OPENING_M = 0.003
_GRIP_SLIP_MIN_DROP_M = 0.006
_GRIP_SLIP_MIN_TRAVEL_M = 0.025
_EMPTY_CARRY_LATERAL_M = 0.04
_LIFT_CHECK_MIN_DZ_M = 0.02
_EMPTY_CARRY_UPWARD_MAX_M = 0.12
_EMPTY_GRASP_EXPIRE_ACTIONS = 3
_EMPTY_GRASP_EXPIRE_STEPS = 40
_CLOSED_JAW_PRESS_MAX_OPENING_M = 0.005
_VERTICAL_PRESS_MAX_OPENING_M = 0.015
_VERTICAL_PRESS_MAX_LATERAL_M = 0.02
_VERTICAL_PRESS_MIN_DOWN_DZ_M = 0.005
_STALL_POS_ERROR_M = STALL_TOLERANCE_M
_SEVERE_STALL_POS_ERROR_M = 0.03
_REPEAT_FAULT_POS_M = 0.015
_REPEAT_FAULT_ANGLE_RAD = 0.1745  # ~10 degrees
_PROGRESS_RESET_TRAVEL_M = 0.02
_CONSEC_UNREACH_COOLDOWN_ACTIONS = 4
_CONSEC_UNREACH_COOLDOWN_STEPS = 30
_DEFER_CLUSTER_RADIUS_M = 0.10
_DEFER_RESET_RADIUS_M = 0.12
_DEFER_MIN_FAILURES = 3
_DEFER_CONSECUTIVE_GRASP_FAILURES = 2
_DEFER_WINDOW_ACTIONS = 12
_DEFER_WINDOW_STEPS = 150
_DEFER_COOLDOWN_ACTIONS = 8
_DEFER_COOLDOWN_STEPS = 60
_RELEASED_RECENTLY_EXPIRE_ACTIONS = 4
_RELEASED_RECENTLY_EXPIRE_STEPS = 60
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
            "implementation_sha256": WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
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


def _receipt_not_executed(receipt: Mapping[str, Any], *, allow_unreachable: bool = False) -> bool:
    """Return True if a tool receipt indicates a rejected/failed/unexecuted call."""

    if receipt.get("ok") is False:
        return True
    if allow_unreachable and receipt.get("stop_reason") == "unreachable":
        return False
    err = receipt.get("error")
    if err is not None and err != "" and err is not False:
        return True
    return receipt.get("executed") is False


@dataclass
class _ArmState:
    pose: tuple[float, float, float, float, float, float] | None = None
    home_xyz: tuple[float, float, float] | None = None
    opening_m: float | None = None
    holding: bool = False
    holding_thin: bool = False
    grasp_xyz: tuple[float, float, float] | None = None
    grasp_opening_m: float | None = None
    empty_grasp_pending: bool = False
    empty_grasp_action: int = -999
    empty_grasp_step: int = -999
    consecutive_unreachable: int = 0
    consecutive_stalls: int = 0
    last_fault_pose: tuple[float, float, float, float, float, float] | None = None
    last_fault_kind: str | None = None
    last_fault_age: int = 999
    released_recently: bool = False
    release_action: int = -999
    release_step: int = -999
    post_release_empty_moves: int = 0


@dataclass(frozen=True, slots=True)
class _ClusterFault:
    action_index: int
    step_index: int
    is_grasp_fault: bool


@dataclass
class _RegionCluster:
    x: float
    y: float
    faults: list[_ClusterFault] = field(default_factory=list)


class WorkflowTelemetryController:
    """Per-episode non-destructive workflow state machine driven by public tool telemetry."""

    def __init__(self, config: WorkflowControlConfig) -> None:
        self._config = config
        self._arms: dict[str, _ArmState] = {"left": _ArmState(), "right": _ArmState()}
        self._deformable_regime: bool = False
        self._soft_material_cue: bool = False
        self._robot_actions: int = 0
        self._last_consec_unreach_action: int = -_CONSEC_UNREACH_COOLDOWN_ACTIONS
        self._last_consec_unreach_step: int = -_CONSEC_UNREACH_COOLDOWN_STEPS
        self._last_defer_action: int = -_DEFER_COOLDOWN_ACTIONS
        self._last_defer_step: int = -_DEFER_COOLDOWN_STEPS
        self._last_empty_transit_step: int = -_EMPTY_TRANSIT_COOLDOWN_STEPS
        self._empty_transit_hints_sent: int = 0
        self._clusters: list[_RegionCluster] = []
        self._counts: dict[str, int] = {
            "zero_step_blocks": 0,
            "relay_pauses": 0,
            "push_hints": 0,
            "empty_grasp_pushes": 0,
            "grip_slip_pushes": 0,
            "repeat_fault_pushes": 0,
            "consecutive_unreachable_pushes": 0,
            "consecutive_stall_pushes": 0,
            "defer_pushes": 0,
            "empty_transit_pushes": 0,
            "cluster_progress_resets": 0,
            "vla_bypassed": 0,
        }
        self._events: list[dict[str, Any]] = []

    @property
    def deformable_regime(self) -> bool:
        return self._deformable_regime

    @property
    def soft_material_cue(self) -> bool:
        return self._soft_material_cue

    def reset(self, *, instruction: str, initial_arms: Mapping[str, Any] | None = None) -> None:
        """Initialize episode state from opening instruction and initial arm telemetry."""

        self._arms = {"left": _ArmState(), "right": _ArmState()}
        decision = classify_opening_physical_form(instruction)
        self._deformable_regime = decision.regime == "deformable_manipulation"
        self._soft_material_cue = self._deformable_regime or has_deformable_material_cue(
            instruction
        )
        self._robot_actions = 0
        self._last_consec_unreach_action = -_CONSEC_UNREACH_COOLDOWN_ACTIONS
        self._last_consec_unreach_step = -_CONSEC_UNREACH_COOLDOWN_STEPS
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
            "implementation_sha256": WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
            "config": self._config.identity(),
            "deformable_regime": self._deformable_regime,
            "soft_material_cue": self._soft_material_cue,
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

    def _reset_clusters_near(self, xy: tuple[float, float]) -> None:
        """Clear fault clusters near a region where genuine manipulation progress occurred."""

        kept: list[_RegionCluster] = []
        reset_any = False
        for cluster in self._clusters:
            if _dist_xy((cluster.x, cluster.y), xy) <= _DEFER_RESET_RADIUS_M:
                if cluster.faults:
                    reset_any = True
                continue
            kept.append(cluster)
        self._clusters = kept
        if reset_any:
            self._counts["cluster_progress_resets"] += 1

    def _prune_cluster_faults(self, cluster: _RegionCluster, *, steps_used: int) -> None:
        cluster.faults = [
            f
            for f in cluster.faults
            if (self._robot_actions - f.action_index) <= _DEFER_WINDOW_ACTIONS
            and (steps_used - f.step_index) <= _DEFER_WINDOW_STEPS
        ]

    def _record_region_failure(
        self,
        xy: tuple[float, float],
        *,
        is_grasp_fault: bool,
        steps_used: int,
        allow_trigger: bool = True,
    ) -> dict[str, Any] | None:
        if not self._config.defer_guard or self._deformable_regime:
            return None
        # Prune stale faults across all clusters so earlier task phases never leak.
        active_clusters: list[_RegionCluster] = []
        for existing in self._clusters:
            self._prune_cluster_faults(existing, steps_used=steps_used)
            if existing.faults:
                active_clusters.append(existing)
        self._clusters = active_clusters

        cluster = None
        for existing in self._clusters:
            if _dist_xy((existing.x, existing.y), xy) <= _DEFER_CLUSTER_RADIUS_M:
                cluster = existing
                break
        if cluster is None:
            cluster = _RegionCluster(x=xy[0], y=xy[1])
            self._clusters.append(cluster)
        else:
            prev_n = len(cluster.faults)
            cluster.x = (cluster.x * prev_n + xy[0]) / (prev_n + 1)
            cluster.y = (cluster.y * prev_n + xy[1]) / (prev_n + 1)
        cluster.faults.append(
            _ClusterFault(
                action_index=self._robot_actions,
                step_index=steps_used,
                is_grasp_fault=is_grasp_fault,
            )
        )

        if not allow_trigger:
            return None

        total_faults = len(cluster.faults)
        grasp_faults = sum(1 for f in cluster.faults if f.is_grasp_fault)
        triggered = (
            total_faults >= _DEFER_MIN_FAILURES or grasp_faults >= _DEFER_CONSECUTIVE_GRASP_FAILURES
        )
        cooldown_ok = (
            self._robot_actions - self._last_defer_action >= _DEFER_COOLDOWN_ACTIONS
            and steps_used - self._last_defer_step >= _DEFER_COOLDOWN_STEPS
        )
        if not (triggered and cooldown_ok):
            return None

        self._last_defer_action = self._robot_actions
        self._last_defer_step = steps_used
        cluster.faults.clear()
        self._counts["defer_pushes"] += 1
        self._counts["push_hints"] += 1
        event = {
            "event": "defer_target",
            "region_xy": [round(cluster.x, 3), round(cluster.y, 3)],
            "hint": (
                f"Repeated faults near ({cluster.x:.2f},{cluster.y:.2f}); "
                "adjust approach/arm, or try another target first if one exists."
            ),
        }
        self._record_event("defer_target", event)
        return event

    # ------------------------------------------------------------------
    # Pre-dispatch hook (V3+: strictly non-blocking, zero ToolError rejections)
    # ------------------------------------------------------------------
    def before_tool(
        self,
        tool_id: str,
        arguments: Mapping[str, Any],
        *,
        is_relayed: bool = False,
    ) -> dict[str, Any] | None:
        """Non-destructive pre-dispatch hook; never rejects tools with ``ToolError``."""

        del arguments, is_relayed
        if tool_id == "vla_act":
            self._counts["vla_bypassed"] += 1
        return None

    # ------------------------------------------------------------------
    # Post-dispatch telemetry update & non-blocking Push generation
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
        """Update telemetry after a dispatched tool; returns ``(None, workflow_push)``."""

        # Hard guard (PR #887): NEVER intercept or push on vla_act; only resync
        # arm telemetry and clear stale rigid-grasp/fault flags after VLA control.
        if tool_id == "vla_act":
            self._counts["vla_bypassed"] += 1
            if isinstance(receipt, Mapping):
                arms_block = receipt.get("arms")
                if isinstance(arms_block, Mapping):
                    self._ingest_arms(arms_block)
            for state in self._arms.values():
                state.holding = False
                state.holding_thin = False
                state.grasp_xyz = None
                state.grasp_opening_m = None
                state.empty_grasp_pending = False
                state.empty_grasp_action = -999
                state.empty_grasp_step = -999
                state.consecutive_unreachable = 0
                state.consecutive_stalls = 0
                state.last_fault_pose = None
                state.last_fault_kind = None
                state.last_fault_age = 999
                state.released_recently = False
                state.release_action = -999
                state.release_step = -999
                state.post_release_empty_moves = 0
            self._clusters.clear()
            return None, None

        if not isinstance(receipt, Mapping):
            return None, None

        arms_block = receipt.get("arms")
        if tool_id in {"observe", "locate"}:
            if isinstance(arms_block, Mapping):
                self._ingest_arms(arms_block)
            return None, None

        # Ignore rejected/unexecuted receipts before mutating state (except unreachable moves).
        if _receipt_not_executed(receipt, allow_unreachable=(tool_id == "move")):
            if isinstance(arms_block, Mapping):
                self._ingest_arms(arms_block)
            return None, None

        if tool_id in {"move", "grasp", "release", "wait"}:
            self._robot_actions += 1
            for state in self._arms.values():
                state.last_fault_age += 1

        pre_poses = {name: state.pose for name, state in self._arms.items()}
        if isinstance(arms_block, Mapping):
            self._ingest_arms(arms_block)

        # Full deformable-regime guard: disable ALL rigid motion/grasp/DEFER/transit pushes.
        if self._deformable_regime:
            return None, None

        if tool_id == "release":
            for arm in self._grasp_arms(arguments) or list(self._arms):
                state = self._arms[arm]
                was_holding = state.holding or state.holding_thin
                state.holding = False
                state.holding_thin = False
                state.grasp_xyz = None
                state.grasp_opening_m = None
                state.empty_grasp_pending = False
                state.empty_grasp_action = -999
                state.empty_grasp_step = -999
                state.consecutive_unreachable = 0
                state.consecutive_stalls = 0
                state.last_fault_pose = None
                state.last_fault_kind = None
                state.last_fault_age = 999
                if was_holding:
                    state.released_recently = True
                    state.release_action = self._robot_actions
                    state.release_step = steps_used
                    state.post_release_empty_moves = 0
                    if state.pose is not None:
                        self._reset_clusters_near((state.pose[0], state.pose[1]))
            return None, None

        if tool_id == "grasp":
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
                state.release_action = -999
                state.release_step = -999
                state.post_release_empty_moves = 0
                state.consecutive_unreachable = 0
                state.consecutive_stalls = 0
                state.last_fault_pose = None
                state.last_fault_kind = None
                state.last_fault_age = 999
                entry = arms_block.get(arm) if isinstance(arms_block, Mapping) else None
                if not isinstance(entry, Mapping):
                    continue
                contact = entry.get("contact")
                opening = entry.get("opening_m")
                if self._soft_material_cue:
                    # Soft/cloth items compress to ~0mm; never mark empty_grasp or grip-slip.
                    state.holding = False
                    state.holding_thin = False
                    state.empty_grasp_pending = False
                    continue
                if (
                    contact is True
                    and not isinstance(opening, bool)
                    and isinstance(opening, (int, float))
                    and math.isfinite(opening)
                    and opening >= _GRASP_HOLD_MIN_OPENING_M
                ):
                    state.holding = True
                    state.holding_thin = False
                    state.grasp_xyz = state.pose[:3] if state.pose is not None else None
                    state.grasp_opening_m = float(opening)
                    state.empty_grasp_pending = False
                    if state.pose is not None:
                        self._reset_clusters_near((state.pose[0], state.pose[1]))
                elif contact is True:
                    # Valid thin-object grasp (opening < 8mm or missing): clear stale empty/holding
                    # flags so neither empty_grasp_carry nor grip_slip fires falsely, and reset
                    # nearby failure clusters to reflect genuine grasp progress.
                    state.holding = False
                    state.holding_thin = True
                    state.grasp_xyz = None
                    state.grasp_opening_m = None
                    state.empty_grasp_pending = False
                    if state.pose is not None:
                        self._reset_clusters_near((state.pose[0], state.pose[1]))
                elif contact is False:
                    state.holding = False
                    state.holding_thin = False
                    state.grasp_xyz = None
                    state.grasp_opening_m = None
                    state.empty_grasp_pending = True
                    state.empty_grasp_action = self._robot_actions
                    state.empty_grasp_step = steps_used
                    if state.pose is not None:
                        defer = self._record_region_failure(
                            (state.pose[0], state.pose[1]),
                            is_grasp_fault=True,
                            steps_used=steps_used,
                        )
                        if defer is not None:
                            push = defer
            return None, push

        if tool_id == "move":
            return None, self._after_move(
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
    ) -> dict[str, Any] | None:
        stop_reason = receipt.get("stop_reason")
        move_steps = receipt.get("steps_used")
        arms_block = receipt.get("arms")
        targets = self._move_targets(arguments)
        push: dict[str, Any] | None = None

        # Expire stale arm flags before evaluating any post-move rules.
        for state in self._arms.values():
            if state.empty_grasp_pending and (
                (self._robot_actions - state.empty_grasp_action) > _EMPTY_GRASP_EXPIRE_ACTIONS
                or (steps_used - state.empty_grasp_step) > _EMPTY_GRASP_EXPIRE_STEPS
            ):
                state.empty_grasp_pending = False
            if state.released_recently and (
                (self._robot_actions - state.release_action) > _RELEASED_RECENTLY_EXPIRE_ACTIONS
                or (steps_used - state.release_step) > _RELEASED_RECENTLY_EXPIRE_STEPS
            ):
                state.released_recently = False
                state.post_release_empty_moves = 0

        # 1. Conditional empty-grasp observation & in-transit rigid grip-slip Push (non-blocking).
        # Never blocks release() inside bash and disabled on deformable/soft-material tasks.
        if self._config.empty_carry_guard and not self._soft_material_cue:
            if stop_reason != "unreachable":
                for arm, target_pose in targets.items():
                    state = self._arms[arm]
                    if state.empty_grasp_pending:
                        pre = pre_poses.get(arm)
                        is_small_retract = False
                        is_lift_check = False
                        is_vertical_descent = False
                        if pre is not None:
                            lateral = math.hypot(target_pose[0] - pre[0], target_pose[1] - pre[1])
                            dz = target_pose[2] - pre[2]
                            is_small_retract = (
                                lateral <= _EMPTY_CARRY_LATERAL_M
                                and 0.0 <= dz <= _EMPTY_CARRY_UPWARD_MAX_M
                            )
                            is_lift_check = (
                                stop_reason == "reached"
                                and is_small_retract
                                and dz >= _LIFT_CHECK_MIN_DZ_M
                            )
                            is_vertical_descent = lateral <= _EMPTY_CARRY_LATERAL_M and dz < 0.0
                        if is_lift_check or is_vertical_descent:
                            # Prompt +3cm lift check completed, or vertical descent
                            # (re-approach / button press, not a lateral carry).
                            state.empty_grasp_pending = False
                        elif not is_small_retract:
                            state.empty_grasp_pending = False
                            if push is None:
                                self._counts["empty_grasp_pushes"] += 1
                                self._counts["push_hints"] += 1
                                push = {
                                    "event": "empty_grasp_carry",
                                    "arm": arm,
                                    "hint": (
                                        f"Note: {arm} grasp had contact=false; visually verify "
                                        "if holding (ignore for <4mm items or pushing)."
                                    ),
                                }
                                self._record_event("empty_grasp_carry", push)
            if push is not None:
                return push

            slip_push: dict[str, Any] | None = None
            for arm, state in self._arms.items():
                if (
                    not state.holding
                    or state.grasp_xyz is None
                    or state.grasp_opening_m is None
                    or state.pose is None
                ):
                    continue
                travel = _dist3(state.grasp_xyz, state.pose[:3])
                if (
                    travel >= _GRIP_SLIP_MIN_TRAVEL_M
                    and state.opening_m is not None
                    and state.opening_m <= _GRIP_SLIP_MAX_OPENING_M
                    and (state.grasp_opening_m - state.opening_m) >= _GRIP_SLIP_MIN_DROP_M
                ):
                    state.holding = False
                    grasp_xy = (state.grasp_xyz[0], state.grasp_xyz[1])
                    state.grasp_xyz = None
                    state.grasp_opening_m = None
                    if slip_push is None:
                        self._counts["grip_slip_pushes"] += 1
                        self._counts["push_hints"] += 1
                        slip_push = {
                            "event": "grip_slip",
                            "arm": arm,
                            "hint": (
                                f"Object slipped from {arm} during motion (jaw closed); "
                                "inspect scene and re-grasp before next target."
                            ),
                        }
                        self._record_event("grip_slip", slip_push)
                    self._record_region_failure(
                        grasp_xy,
                        is_grasp_fault=True,
                        steps_used=steps_used,
                        allow_trigger=False,
                    )
            if slip_push is not None:
                return slip_push

        # 2. Unreachable moves (non-blocking; uses unreachable_arms on bimanual calls).
        if stop_reason == "unreachable":
            raw_unreach = receipt.get("unreachable_arms")
            if isinstance(raw_unreach, (list, tuple)):
                faulted_arms = [a for a in raw_unreach if isinstance(a, str) and a in targets]
            else:
                faulted_arms = []
            if not faulted_arms:
                faulted_arms = list(targets)
            for arm in targets:
                if arm not in faulted_arms:
                    self._arms[arm].consecutive_unreachable = 0

            single_arm = len(targets) == 1
            for arm in faulted_arms:
                target_pose = targets[arm]
                state = self._arms[arm]
                is_repeat = (
                    self._config.motion_fault_guard
                    and single_arm
                    and state.last_fault_pose is not None
                    and state.last_fault_kind == "unreachable"
                    and state.last_fault_age <= 2
                    and not self._is_near_home(state, target_pose[:3])
                    and _dist3(state.last_fault_pose[:3], target_pose[:3]) <= _REPEAT_FAULT_POS_M
                    and _max_rot_diff(state.last_fault_pose, target_pose) <= _REPEAT_FAULT_ANGLE_RAD
                )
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
                consec_cd_ok = (
                    self._robot_actions - self._last_consec_unreach_action
                    >= _CONSEC_UNREACH_COOLDOWN_ACTIONS
                    and steps_used - self._last_consec_unreach_step
                    >= _CONSEC_UNREACH_COOLDOWN_STEPS
                )
                if defer is not None:
                    push = defer
                elif is_repeat:
                    self._counts["repeat_fault_pushes"] += 1
                    self._counts["push_hints"] += 1
                    push = {
                        "event": "repeat_unreachable",
                        "arm": arm,
                        "hint": (
                            f"Identical 6-DOF target unreachable again on {arm}; "
                            "change Z/yaw, switch arm, or adjust plan."
                        ),
                    }
                    self._record_event("repeat_unreachable", push)
                elif (
                    self._config.motion_fault_guard
                    and single_arm
                    and state.consecutive_unreachable >= 2
                    and consec_cd_ok
                    and push is None
                ):
                    self._last_consec_unreach_action = self._robot_actions
                    self._last_consec_unreach_step = steps_used
                    self._counts["consecutive_unreachable_pushes"] += 1
                    self._counts["push_hints"] += 1
                    push = {
                        "event": "consecutive_unreachable",
                        "arm": arm,
                        "hint": (
                            f"2+ unreachable moves on {arm}; switch arm, "
                            "adjust Z/yaw, or change approach."
                        ),
                    }
                    self._record_event("consecutive_unreachable", push)
            return push

        for arm in targets:
            self._arms[arm].consecutive_unreachable = 0

        # 3. Stalled moves during grasp/place approach (excludes closed-jaw press/push contact).
        if stop_reason == "stalled" and isinstance(arms_block, Mapping):
            single_arm = len(targets) == 1
            defer_push: dict[str, Any] | None = None
            repeat_candidate: tuple[str, float] | None = None
            consec_candidate: tuple[str, float] | None = None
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
                pre = pre_poses.get(arm)
                is_closed_jaw_press = (
                    not state.holding
                    and not state.holding_thin
                    and state.opening_m is not None
                    and state.opening_m <= _CLOSED_JAW_PRESS_MAX_OPENING_M
                )
                is_vertical_press = False
                if pre is not None and not state.holding and not state.holding_thin:
                    lateral = math.hypot(target_pose[0] - pre[0], target_pose[1] - pre[1])
                    dz = target_pose[2] - pre[2]
                    if (
                        lateral <= _VERTICAL_PRESS_MAX_LATERAL_M
                        and dz <= -_VERTICAL_PRESS_MIN_DOWN_DZ_M
                        and state.opening_m is not None
                        and state.opening_m <= _VERTICAL_PRESS_MAX_OPENING_M
                    ):
                        is_vertical_press = True
                if is_closed_jaw_press or is_vertical_press:
                    # Expected contact stall during intentional pressing/pushing with a
                    # non-holding closed/narrow gripper; do not count toward DEFER/stalls.
                    state.consecutive_stalls = 0
                    continue

                is_repeat = (
                    self._config.motion_fault_guard
                    and single_arm
                    and err > _SEVERE_STALL_POS_ERROR_M
                    and state.last_fault_pose is not None
                    and state.last_fault_kind == "stalled"
                    and state.last_fault_age <= 2
                    and not self._is_near_home(state, target_pose[:3])
                    and _dist3(state.last_fault_pose[:3], target_pose[:3]) <= _REPEAT_FAULT_POS_M
                    and _max_rot_diff(state.last_fault_pose, target_pose) <= _REPEAT_FAULT_ANGLE_RAD
                )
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
                    allow_trigger=defer_push is None,
                )
                if defer is not None:
                    defer_push = defer
                elif is_repeat and repeat_candidate is None:
                    repeat_candidate = (arm, float(err))
                elif (
                    self._config.motion_fault_guard
                    and state.consecutive_stalls >= 2
                    and consec_candidate is None
                ):
                    consec_candidate = (arm, float(err))
            if defer_push is not None:
                return defer_push
            if repeat_candidate is not None:
                arm, err = repeat_candidate
                self._counts["repeat_fault_pushes"] += 1
                self._counts["push_hints"] += 1
                push = {
                    "event": "repeat_stalled",
                    "arm": arm,
                    "hint": (
                        f"Identical 6-DOF target stalled again on {arm} "
                        f"({err * 100:.1f}cm short); lift +8cm clear, "
                        "change pitch/yaw, or adjust approach."
                    ),
                }
                self._record_event("repeat_stalled", push)
                return push
            if consec_candidate is not None:
                arm, err = consec_candidate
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
                return push
            return None

        # 4. Progress reset on reached moves + direct-only non-home 2nd-hop empty-transit Push.
        for arm in targets:
            state = self._arms[arm]
            state.consecutive_stalls = 0
            if stop_reason == "reached":
                pre = pre_poses.get(arm)
                if (
                    pre is not None
                    and state.pose is not None
                    and _dist3(pre[:3], state.pose[:3]) >= _PROGRESS_RESET_TRAVEL_M
                ):
                    state.last_fault_pose = None
                    state.last_fault_kind = None
                    state.last_fault_age = 999

        if stop_reason == "reached":
            if (
                self._config.empty_transit_guard
                and not is_relayed
                and len(targets) == 1
                and self._empty_transit_hints_sent < _EMPTY_TRANSIT_MAX_HINTS
                and (
                    remaining_steps is None or remaining_steps > _EMPTY_TRANSIT_MIN_REMAINING_STEPS
                )
                and steps_used - self._last_empty_transit_step >= _EMPTY_TRANSIT_COOLDOWN_STEPS
            ):
                arm, target_pose = next(iter(targets.items()))
                state = self._arms[arm]
                if not state.holding and not state.holding_thin and state.released_recently:
                    state.post_release_empty_moves += 1
                    pre = pre_poses.get(arm)
                    travel = _dist3(pre[:3], target_pose[:3]) if pre is not None else 0.0
                    if (
                        state.post_release_empty_moves >= 2
                        and travel >= _EMPTY_TRANSIT_MIN_TRAVEL_M
                        and not self._is_near_home(state, target_pose[:3])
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
                    if not state.holding and not state.holding_thin and state.released_recently:
                        state.post_release_empty_moves += 1

        return push
