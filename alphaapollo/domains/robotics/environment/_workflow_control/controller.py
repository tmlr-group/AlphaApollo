# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Episode-scoped deterministic workflow telemetry controller (V3.2)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from alphaapollo.domains.robotics.environment._workflow_control.clusters import RegionFaultTracker
from alphaapollo.domains.robotics.environment._workflow_control.config import (
    CONSEC_UNREACH_COOLDOWN_ACTIONS,
    CONSEC_UNREACH_COOLDOWN_STEPS,
    EMPTY_TRANSIT_COOLDOWN_STEPS,
    GRASP_HOLD_MIN_OPENING_M,
    WORKFLOW_CONTROL_IMPLEMENTATION_SHA256,
    WORKFLOW_CONTROL_VERSION,
    WorkflowControlConfig,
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
)


class WorkflowTelemetryController:
    """Per-episode non-destructive workflow state machine driven by public tool telemetry."""

    def __init__(self, config: WorkflowControlConfig) -> None:
        self._config = config
        self._arms: dict[str, ArmState] = {"left": ArmState(), "right": ArmState()}
        self._deformable_regime: bool = False
        self._soft_material_cue: bool = False
        self._robot_actions: int = 0
        self._last_consec_unreach_action: int = -CONSEC_UNREACH_COOLDOWN_ACTIONS
        self._last_consec_unreach_step: int = -CONSEC_UNREACH_COOLDOWN_STEPS
        self._last_empty_transit_step: int = -EMPTY_TRANSIT_COOLDOWN_STEPS
        self._empty_transit_hints_sent: int = 0
        self._clusters = RegionFaultTracker()
        self._counts: dict[str, int] = {key: 0 for key in _COUNT_KEYS}
        self._events: list[dict[str, Any]] = []

    @property
    def deformable_regime(self) -> bool:
        return self._deformable_regime

    @property
    def soft_material_cue(self) -> bool:
        return self._soft_material_cue

    def reset(self, *, instruction: str, initial_arms: Mapping[str, Any] | None = None) -> None:
        """Initialize episode state from opening instruction and initial arm telemetry."""

        self._arms = {"left": ArmState(), "right": ArmState()}
        decision = classify_opening_physical_form(instruction)
        self._deformable_regime = decision.regime == "deformable_manipulation"
        self._soft_material_cue = self._deformable_regime or has_deformable_material_cue(
            instruction
        )
        self._robot_actions = 0
        self._last_consec_unreach_action = -CONSEC_UNREACH_COOLDOWN_ACTIONS
        self._last_consec_unreach_step = -CONSEC_UNREACH_COOLDOWN_STEPS
        self._last_empty_transit_step = -EMPTY_TRANSIT_COOLDOWN_STEPS
        self._empty_transit_hints_sent = 0
        self._clusters.reset()
        for key in self._counts:
            self._counts[key] = 0
        self._events = []
        if isinstance(initial_arms, Mapping):
            ingest_arms(self._arms, initial_arms, record_home=True)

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

    def _emit_push(self, count_key: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._counts[count_key] += 1
        self._counts["push_hints"] += 1
        self._record_event(kind, payload)
        return payload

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

        if tool_id == "vla_act":
            self._after_vla_act(receipt)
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

    def _after_vla_act(self, receipt: Mapping[str, Any] | None) -> None:
        # Hard guard (PR #887): NEVER intercept or push on vla_act; only resync
        # arm telemetry and clear stale rigid-grasp/fault flags after VLA control.
        self._counts["vla_bypassed"] += 1
        if isinstance(receipt, Mapping):
            arms_block = receipt.get("arms")
            if isinstance(arms_block, Mapping):
                ingest_arms(self._arms, arms_block)
        for state in self._arms.values():
            state.reset_transient_flags()
        self._clusters.clear()

    def _after_release(self, *, arguments: Mapping[str, Any], steps_used: int) -> None:
        for arm in parse_grasp_arms(arguments, self._arms) or list(self._arms):
            state = self._arms[arm]
            was_holding = state.holding or state.holding_thin
            state.clear_holding()
            state.clear_empty_grasp()
            state.clear_faults()
            if was_holding:
                state.released_recently = True
                state.release_action = self._robot_actions
                state.release_step = steps_used
                state.post_release_empty_moves = 0
                if state.pose is not None:
                    self._reset_clusters_near((state.pose[0], state.pose[1]))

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
                if state.pose is not None:
                    defer = self._record_region_failure(
                        (state.pose[0], state.pose[1]),
                        is_grasp_fault=True,
                        steps_used=steps_used,
                    )
                    if defer is not None:
                        push = defer
        return push
