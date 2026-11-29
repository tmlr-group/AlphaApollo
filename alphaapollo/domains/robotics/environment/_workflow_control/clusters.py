# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Windowed spatial fault clustering and progress-aware DEFER decision policy."""

from __future__ import annotations

from dataclasses import dataclass, field

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    DEFER_CLUSTER_RADIUS_M,
    DEFER_CONSECUTIVE_GRASP_FAILURES,
    DEFER_COOLDOWN_ACTIONS,
    DEFER_COOLDOWN_STEPS,
    DEFER_MIN_FAILURES,
    DEFER_RESET_RADIUS_M,
    DEFER_WINDOW_ACTIONS,
    DEFER_WINDOW_STEPS,
)
from alphaapollo.domains.robotics.environment._workflow_control.state import Point2, dist_xy


@dataclass(frozen=True, slots=True)
class ClusterFault:
    action_index: int
    step_index: int
    is_grasp_fault: bool


@dataclass
class RegionCluster:
    x: float
    y: float
    faults: list[ClusterFault] = field(default_factory=list)


class RegionFaultTracker:
    """Tracks time-windowed XY fault clusters and gates ``defer_target`` triggers."""

    def __init__(self) -> None:
        self._clusters: list[RegionCluster] = []
        self._last_defer_action: int = -DEFER_COOLDOWN_ACTIONS
        self._last_defer_step: int = -DEFER_COOLDOWN_STEPS

    def reset(self) -> None:
        self._clusters = []
        self._last_defer_action = -DEFER_COOLDOWN_ACTIONS
        self._last_defer_step = -DEFER_COOLDOWN_STEPS

    def clear(self) -> None:
        self._clusters.clear()

    def reset_near(self, xy: Point2) -> bool:
        """Clear fault clusters near a region where manipulation progress occurred.

        Returns True if at least one cluster with active faults was cleared.
        """

        kept: list[RegionCluster] = []
        reset_any = False
        for cluster in self._clusters:
            if dist_xy((cluster.x, cluster.y), xy) <= DEFER_RESET_RADIUS_M:
                if cluster.faults:
                    reset_any = True
                continue
            kept.append(cluster)
        self._clusters = kept
        return reset_any

    def _prune_stale(self, *, robot_actions: int, steps_used: int) -> None:
        active_clusters: list[RegionCluster] = []
        for cluster in self._clusters:
            cluster.faults = [
                fault
                for fault in cluster.faults
                if (robot_actions - fault.action_index) <= DEFER_WINDOW_ACTIONS
                and (steps_used - fault.step_index) <= DEFER_WINDOW_STEPS
            ]
            if cluster.faults:
                active_clusters.append(cluster)
        self._clusters = active_clusters

    def record_failure(
        self,
        xy: Point2,
        *,
        is_grasp_fault: bool,
        robot_actions: int,
        steps_used: int,
        allow_trigger: bool = True,
    ) -> Point2 | None:
        """Record a fault at ``xy``; return the cluster centroid if DEFER should fire."""

        self._prune_stale(robot_actions=robot_actions, steps_used=steps_used)

        cluster = None
        for existing in self._clusters:
            if dist_xy((existing.x, existing.y), xy) <= DEFER_CLUSTER_RADIUS_M:
                cluster = existing
                break
        if cluster is None:
            cluster = RegionCluster(x=xy[0], y=xy[1])
            self._clusters.append(cluster)
        else:
            prev_n = len(cluster.faults)
            cluster.x = (cluster.x * prev_n + xy[0]) / (prev_n + 1)
            cluster.y = (cluster.y * prev_n + xy[1]) / (prev_n + 1)

        cluster.faults.append(
            ClusterFault(
                action_index=robot_actions,
                step_index=steps_used,
                is_grasp_fault=is_grasp_fault,
            )
        )

        if not allow_trigger:
            return None

        total_faults = len(cluster.faults)
        grasp_faults = sum(1 for fault in cluster.faults if fault.is_grasp_fault)
        triggered = (
            total_faults >= DEFER_MIN_FAILURES or grasp_faults >= DEFER_CONSECUTIVE_GRASP_FAILURES
        )
        cooldown_ok = (
            robot_actions - self._last_defer_action >= DEFER_COOLDOWN_ACTIONS
            and steps_used - self._last_defer_step >= DEFER_COOLDOWN_STEPS
        )
        if not (triggered and cooldown_ok):
            return None

        self._last_defer_action = robot_actions
        self._last_defer_step = steps_used
        cluster.faults.clear()
        return (cluster.x, cluster.y)
