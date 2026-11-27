# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Episode-scoped deterministic workflow telemetry & V4 orchestration controller."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from alphaapollo.domains.robotics.environment._workflow_control.capability import (
    PROFILE_OPENING_VLA,
    PROFILE_PRECISION_CONTACT_HYBRID,
    CapabilityProfile,
    classify_task_capability,
)
from alphaapollo.domains.robotics.environment._workflow_control.clusters import RegionFaultTracker
from alphaapollo.domains.robotics.environment._workflow_control.config import (
    CONSEC_UNREACH_COOLDOWN_ACTIONS,
    CONSEC_UNREACH_COOLDOWN_STEPS,
    EMPTY_TRANSIT_COOLDOWN_STEPS,
    GRASP_HOLD_MIN_OPENING_M,
    V4_DEFAULT_EPISODE_STEP_BUDGET,
    V4_ESCALATION_MIN_RELEASE_CYCLES,
    V4_ESCALATION_MIN_REMAINING_STEPS,
    V4_RECOVERY_COOLDOWN_STEPS,
    V4_RECOVERY_HOME_RESET_WINDOW_STEPS,
    V4_RECOVERY_MIN_REMAINING_STEPS,
    V4_RECOVERY_SEVERE_STALL_TRIGGER,
    V4_RECOVERY_STALL_RECENCY_STEPS,
    WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
    WorkflowControlConfig,
    handback_reserve_steps,
)
from alphaapollo.domains.robotics.environment._workflow_control.messages import (
    format_defer_target_push,
)
from alphaapollo.domains.robotics.environment._workflow_control.moves import evaluate_after_move
from alphaapollo.domains.robotics.environment._workflow_control.state import (
    ArmState,
    Point2,
    ingest_arms,
    parse_grasp_arms,
    receipt_not_executed,
)
from alphaapollo.domains.robotics.environment.physical_form_routing import (
    classify_opening_physical_form,
    has_deformable_material_cue,
)

_COUNT_KEYS = (
    "zero_step_blocks",
    "relay_pauses",
    "push_hints",
    "empty_grasp_pushes",
    "grip_slip_pushes",
    "repeat_fault_pushes",
    "consecutive_unreachable_pushes",
    "consecutive_stall_pushes",
    "defer_pushes",
    "empty_transit_pushes",
    "cluster_progress_resets",
    "vla_bypassed",
    "v4_vla_escalations",
    "v4_vla_chunks",
    "v4_vla_handbacks",
    "v4_stall_recoveries",
    "v4_home_resets",
)


class WorkflowTelemetryController:
    """Per-episode workflow state machine (V3.2 telemetry + V4 orchestration planning)."""

    def __init__(self, config: WorkflowControlConfig) -> None:
        self._config = config
        self._arms: dict[str, ArmState] = {"left": ArmState(), "right": ArmState()}
        self._deformable_regime: bool = False
        self._soft_material_cue: bool = False
        self._capability_profile: CapabilityProfile = classify_task_capability("")
        self._max_episode_steps: int | None = None
        self._robot_actions: int = 0
        self._last_consec_unreach_action: int = -CONSEC_UNREACH_COOLDOWN_ACTIONS
        self._last_consec_unreach_step: int = -CONSEC_UNREACH_COOLDOWN_STEPS
        self._last_empty_transit_step: int = -EMPTY_TRANSIT_COOLDOWN_STEPS
        self._empty_transit_hints_sent: int = 0
        self._open_loop_fault_score: int = 0
        self._open_loop_stall_steps: int = 0
        self._open_loop_release_cycles: int = 0
        self._escalations_used: int = 0
        self._last_escalation_step: int = -1000
        self._stall_recoveries_used: int = 0
        self._agent_called_vla: bool = False
        self._clusters = RegionFaultTracker()
        self._counts: dict[str, int] = {key: 0 for key in _COUNT_KEYS}
        self._events: list[dict[str, Any]] = []

    @property
    def config(self) -> WorkflowControlConfig:
        return self._config

    @property
    def deformable_regime(self) -> bool:
        return self._deformable_regime

    @property
    def soft_material_cue(self) -> bool:
        return self._soft_material_cue

    @property
    def capability_profile(self) -> CapabilityProfile:
        return self._capability_profile

    def set_step_budget(self, max_episode_steps: int | None) -> None:
        """Bind episode step horizon for budget-proportional V4 orchestration thresholds."""

        self._max_episode_steps = (
            int(max_episode_steps)
            if isinstance(max_episode_steps, int) and max_episode_steps > 0
            else None
        )

    def reset(
        self,
        *,
        instruction: str,
        initial_arms: Mapping[str, Any] | None = None,
        max_episode_steps: int | None = None,
    ) -> None:
        """Initialize episode state from opening instruction and initial arm telemetry."""

        self._arms = {"left": ArmState(), "right": ArmState()}
        decision = classify_opening_physical_form(instruction)
        self._deformable_regime = decision.regime == "deformable_manipulation"
        self._soft_material_cue = self._deformable_regime or has_deformable_material_cue(
            instruction
        )
        self._capability_profile = classify_task_capability(instruction)
        if max_episode_steps is not None:
            self.set_step_budget(max_episode_steps)
        self._robot_actions = 0
        self._last_consec_unreach_action = -CONSEC_UNREACH_COOLDOWN_ACTIONS
        self._last_consec_unreach_step = -CONSEC_UNREACH_COOLDOWN_STEPS
        self._last_empty_transit_step = -EMPTY_TRANSIT_COOLDOWN_STEPS
        self._empty_transit_hints_sent = 0
        self._open_loop_fault_score = 0
        self._open_loop_stall_steps = 0
        self._open_loop_release_cycles = 0
        self._escalations_used = 0
        self._last_escalation_step = -1000
        self._stall_recoveries_used = 0
        self._agent_called_vla = False
        self._clusters.reset()
        for key in self._counts:
            self._counts[key] = 0
        self._events = []
        if isinstance(initial_arms, Mapping):
            ingest_arms(self._arms, initial_arms, record_home=True)

    def snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "version": self._config.protocol_version,
            "implementation_sha256": WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
            "config": self._config.identity(),
            "deformable_regime": self._deformable_regime,
            "soft_material_cue": self._soft_material_cue,
            "capability_profile": self._capability_profile.to_evidence(),
            "counts": dict(self._counts),
            "events": list(self._events[-64:]),
        }
        return snap

    def _record_event(self, kind: str, payload: Mapping[str, Any]) -> None:
        if len(self._events) < 256:
            self._events.append({"kind": kind, **dict(payload)})

    def _emit_push(self, count_key: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._counts[count_key] += 1
        self._counts["push_hints"] += 1
        self._record_event(kind, payload)
        return payload

    def _note_open_loop_fault(self, *, weight: int = 1) -> None:
        self._open_loop_fault_score += max(0, int(weight))

    def _note_stall_steps(self, steps: int) -> None:
        if steps > 0:
            self._open_loop_stall_steps += int(steps)

    def _reset_clusters_near(self, xy: Point2) -> None:
        """Clear fault clusters near a region where genuine manipulation progress occurred."""

        if self._clusters.reset_near(xy):
            self._counts["cluster_progress_resets"] += 1

    def _record_region_failure(
        self,
        xy: Point2,
        *,
        is_grasp_fault: bool,
        steps_used: int,
        allow_trigger: bool = True,
    ) -> dict[str, Any] | None:
        if not self._config.defer_guard or self._deformable_regime:
            return None
        triggered_xy = self._clusters.record_failure(
            xy,
            is_grasp_fault=is_grasp_fault,
            robot_actions=self._robot_actions,
            steps_used=steps_used,
            allow_trigger=allow_trigger,
        )
        if triggered_xy is None:
            return None
        return self._emit_push(
            "defer_pushes",
            "defer_target",
            format_defer_target_push(triggered_xy[0], triggered_xy[1]),
        )

    # ------------------------------------------------------------------
    # V4 active closed-loop orchestration planning & accounting
    # ------------------------------------------------------------------
    def _effective_step_budget(self, steps_used: int, remaining_steps: int | None) -> int:
        if self._max_episode_steps is not None and self._max_episode_steps > 0:
            return self._max_episode_steps
        if remaining_steps is not None and remaining_steps >= 0:
            return max(1, steps_used + remaining_steps)
        return V4_DEFAULT_EPISODE_STEP_BUDGET

    def plan_active_orchestration(
        self,
        *,
        steps_used: int,
        remaining_steps: int | None,
        vla_available: bool,
    ) -> dict[str, Any] | None:
        """Return the next V4 closed-loop action to execute after a turn, or ``None``."""

        if not self._config.active_orchestration_enabled:
            return None

        budget = self._effective_step_budget(steps_used, remaining_steps)
        profile = self._capability_profile
        reserve = (
            0
            if profile.allow_vla_completion
            else handback_reserve_steps(budget, has_step_budget=remaining_steps is not None)
        )
        min_escalation_remaining = max(V4_ESCALATION_MIN_REMAINING_STEPS, reserve + 40)

        # Priority 1: Capability-driven bounded closed-loop VLA escalation.
        if (
            self._config.vla_escalation
            and vla_available
            and profile.escalation_eligible
            and self._escalations_used < self._config.max_escalations
            and not self._agent_called_vla
            and (remaining_steps is None or remaining_steps >= min_escalation_remaining)
            and (steps_used - self._last_escalation_step) >= 120
        ):
            stall_threshold = max(80, int(budget * profile.stall_step_fraction_trigger))
            trigger: str | None = None
            if (
                profile.profile == PROFILE_PRECISION_CONTACT_HYBRID
                and steps_used == 0
                and self._robot_actions == 0
            ):
                trigger = "precision_contact_clean_opening_vla"
            elif (
                profile.profile == PROFILE_OPENING_VLA
                and self._robot_actions >= 2
                and (
                    self._open_loop_fault_score >= profile.fault_trigger_threshold
                    or self._open_loop_stall_steps >= stall_threshold
                    or (
                        profile.budget_cycle_fraction_trigger is not None
                        and steps_used >= int(budget * profile.budget_cycle_fraction_trigger)
                    )
                )
            ):
                trigger = "opening_vla_open_loop_fallback"
            elif (
                profile.profile != PROFILE_OPENING_VLA
                and self._open_loop_fault_score >= profile.fault_trigger_threshold
                and self._open_loop_stall_steps >= stall_threshold
            ):
                trigger = "open_loop_fault_and_stall_lock"
            elif profile.profile == "precision_contact_hybrid" and (
                self._open_loop_fault_score >= profile.fault_trigger_threshold
                or self._open_loop_stall_steps >= stall_threshold
            ):
                trigger = "precision_contact_fault_burst"
            elif (
                profile.budget_cycle_fraction_trigger is not None
                and steps_used >= int(budget * profile.budget_cycle_fraction_trigger)
                and self._open_loop_release_cycles >= V4_ESCALATION_MIN_RELEASE_CYCLES
            ):
                trigger = "precision_contact_budget_cycle_stall"

            if trigger is not None:
                return {
                    "kind": "vla_escalation",
                    "trigger": trigger,
                    "profile": profile.profile,
                    "allow_vla_completion": profile.allow_vla_completion,
                    "max_chunks": profile.max_escalation_chunks,
                    "chunk_actions": self._config.vla_chunk_actions,
                    "episode_budget": budget,
                    "open_loop_fault_score": self._open_loop_fault_score,
                    "open_loop_stall_steps": self._open_loop_stall_steps,
                    "open_loop_release_cycles": self._open_loop_release_cycles,
                }

        # Priority 2: Active step-saving stall / singularity safe-retreat recovery.
        if (
            self._config.active_stall_recovery
            and not self._deformable_regime
            and self._stall_recoveries_used < self._config.max_stall_recoveries
            and (remaining_steps is None or remaining_steps >= V4_RECOVERY_MIN_REMAINING_STEPS)
        ):
            for arm_name in ("left", "right"):
                state = self._arms[arm_name]
                # Never auto-lift an arm holding an object (e.g. tight placement or
                # covering contact stalls); only recover empty arms stuck in singularity.
                if state.holding or state.holding_thin:
                    continue
                if state.consecutive_severe_stalls < V4_RECOVERY_SEVERE_STALL_TRIGGER:
                    continue
                if (steps_used - state.last_severe_stall_step) > V4_RECOVERY_STALL_RECENCY_STEPS:
                    continue
                if state.pose is None:
                    continue
                if (steps_used - state.last_recovery_step) < V4_RECOVERY_COOLDOWN_STEPS:
                    continue
                # If a recent vertical lift already failed to free an empty arm, escalate to
                # a singularity-free home_pose reset; otherwise perform a safe vertical clear.
                recently_lifted = (
                    steps_used - state.last_vertical_recovery_step
                    <= V4_RECOVERY_HOME_RESET_WINDOW_STEPS
                )
                has_home = state.home_pose is not None or state.home_xyz is not None
                mode = "home_reset" if (recently_lifted and has_home) else "vertical_lift"
                return {
                    "kind": "stall_recovery",
                    "arm": arm_name,
                    "mode": mode,
                    "current_pose": list(state.pose),
                    "home_pose": list(state.home_pose) if state.home_pose is not None else None,
                    "home_xyz": list(state.home_xyz) if state.home_xyz is not None else None,
                    "holding": False,
                }

        return None

    def arm_handoff_state(self) -> dict[str, dict[str, Any]]:
        """Expose current arm poses/holding/opening for V4 safe handoff preparation."""

        out: dict[str, dict[str, Any]] = {}
        for name, state in self._arms.items():
            out[name] = {
                "pose": list(state.pose) if state.pose is not None else None,
                "home_xyz": list(state.home_xyz) if state.home_xyz is not None else None,
                "opening_m": state.opening_m,
                "holding": state.holding or state.holding_thin,
            }
        return out

    def record_vla_escalation(
        self,
        *,
        steps_used: int,
        trigger: str,
        chunks: int,
        vla_steps: int,
        stop_reason: str,
        handed_back: bool,
    ) -> None:
        self._escalations_used += 1
        self._last_escalation_step = steps_used
        self._open_loop_fault_score = 0
        self._open_loop_stall_steps = 0
        self._open_loop_release_cycles = 0
        self._counts["v4_vla_escalations"] += 1
        self._counts["v4_vla_chunks"] += max(0, int(chunks))
        if handed_back:
            self._counts["v4_vla_handbacks"] += 1
        self._record_event(
            "v4_vla_escalation",
            {
                "trigger": trigger,
                "profile": self._capability_profile.profile,
                "chunks": chunks,
                "vla_steps": vla_steps,
                "stop_reason": stop_reason,
                "handed_back": handed_back,
            },
        )

    def record_stall_recovery(
        self,
        *,
        arm: str,
        mode: str,
        steps_used: int,
        stop_reason: str,
    ) -> None:
        self._stall_recoveries_used += 1
        self._counts["v4_stall_recoveries"] += 1
        if mode == "home_reset":
            self._counts["v4_home_resets"] += 1
        state = self._arms.get(arm)
        if state is not None:
            state.consecutive_severe_stalls = 0
            state.consecutive_stalls = 0
            state.clear_last_fault()
            state.last_recovery_step = steps_used
            if mode == "vertical_lift":
                state.last_vertical_recovery_step = steps_used
        self._record_event(
            "v4_stall_recovery",
            {"arm": arm, "mode": mode, "stop_reason": stop_reason},
        )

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
        is_orchestrated: bool = False,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Update telemetry after a dispatched tool; returns ``(None, workflow_push)``."""

        if tool_id == "vla_act":
            if not is_orchestrated:
                self._agent_called_vla = True
            self._after_vla_act(receipt, is_orchestrated=is_orchestrated)
            return None, None

        if not isinstance(receipt, Mapping):
            return None, None

        arms_block = receipt.get("arms")
        if tool_id in {"observe", "locate"}:
            if isinstance(arms_block, Mapping):
                ingest_arms(self._arms, arms_block)
            return None, None

        # Ignore rejected/unexecuted receipts before mutating state (except unreachable moves).
        if receipt_not_executed(receipt, allow_unreachable=(tool_id == "move")):
            if isinstance(arms_block, Mapping):
                ingest_arms(self._arms, arms_block)
            return None, None

        if tool_id in {"move", "grasp", "release", "wait"}:
            self._robot_actions += 1
            for state in self._arms.values():
                state.last_fault_age += 1

        pre_poses = {name: state.pose for name, state in self._arms.items()}
        if isinstance(arms_block, Mapping):
            ingest_arms(self._arms, arms_block)

        # Synthetic internal V4 actions only resync telemetry; they never emit recursive pushes.
        if is_orchestrated:
            if tool_id == "release":
                for arm in parse_grasp_arms(arguments, self._arms) or list(self._arms):
                    self._arms[arm].clear_holding()
                    self._arms[arm].clear_empty_grasp()
                    self._arms[arm].clear_faults()
            return None, None

        # Full deformable-regime guard: disable ALL rigid motion/grasp/DEFER/transit pushes.
        if self._deformable_regime:
            return None, None

        if tool_id == "release":
            self._after_release(arguments=arguments, steps_used=steps_used)
            return None, None

        if tool_id == "grasp":
            return None, self._after_grasp(
                arguments=arguments,
                arms_block=arms_block if isinstance(arms_block, Mapping) else None,
                steps_used=steps_used,
            )

        if tool_id == "move":
            return None, evaluate_after_move(
                self,
                arguments=arguments,
                receipt=receipt,
                pre_poses=pre_poses,
                steps_used=steps_used,
                remaining_steps=remaining_steps,
                is_relayed=is_relayed,
            )

        return None, None

    def _after_vla_act(
        self, receipt: Mapping[str, Any] | None, *, is_orchestrated: bool = False
    ) -> None:
        # Hard guard (PR #887): NEVER intercept or push on vla_act; only resync
        # arm telemetry and clear stale rigid-grasp/fault flags after VLA control.
        if not is_orchestrated:
            self._counts["vla_bypassed"] += 1
        if isinstance(receipt, Mapping):
            arms_block = receipt.get("arms")
            if isinstance(arms_block, Mapping):
                ingest_arms(self._arms, arms_block)
        for state in self._arms.values():
            state.reset_transient_flags()
        self._clusters.clear()

    def _after_release(self, *, arguments: Mapping[str, Any], steps_used: int) -> None:
        released_any_held = False
        for arm in parse_grasp_arms(arguments, self._arms) or list(self._arms):
            state = self._arms[arm]
            was_holding = state.holding or state.holding_thin
            state.clear_holding()
            state.clear_empty_grasp()
            state.clear_faults()
            if was_holding:
                released_any_held = True
                state.released_recently = True
                state.release_action = self._robot_actions
                state.release_step = steps_used
                state.post_release_empty_moves = 0
                if state.pose is not None:
                    self._reset_clusters_near((state.pose[0], state.pose[1]))
        if released_any_held:
            self._open_loop_release_cycles += 1

    def _after_grasp(
        self,
        *,
        arguments: Mapping[str, Any],
        arms_block: Mapping[str, Any] | None,
        steps_used: int,
    ) -> dict[str, Any] | None:
        push: dict[str, Any] | None = None
        grasp_arms = parse_grasp_arms(arguments, self._arms)
        if not grasp_arms and arms_block is not None:
            grasp_arms = [
                a
                for a in arms_block
                if a in self._arms
                and isinstance(arms_block[a], Mapping)
                and "contact" in arms_block[a]
            ]
        for arm in grasp_arms:
            state = self._arms[arm]
            state.clear_release_window()
            state.clear_faults()
            entry = arms_block.get(arm) if arms_block is not None else None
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
                and opening >= GRASP_HOLD_MIN_OPENING_M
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
                state.clear_holding()
                state.holding_thin = True
                state.empty_grasp_pending = False
                if state.pose is not None:
                    self._reset_clusters_near((state.pose[0], state.pose[1]))
            elif contact is False:
                state.clear_holding()
                state.empty_grasp_pending = True
                state.empty_grasp_action = self._robot_actions
                state.empty_grasp_step = steps_used
                self._note_open_loop_fault(weight=1)
                if state.pose is not None:
                    defer = self._record_region_failure(
                        (state.pose[0], state.pose[1]),
                        is_grasp_fault=True,
                        steps_used=steps_used,
                    )
                    if defer is not None:
                        push = defer
        return push
