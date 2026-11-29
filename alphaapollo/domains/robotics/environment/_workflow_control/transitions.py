# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Pure observation parsing, displacement, and transition merging for closed-loop control."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    STALL_RECOVERY_LIFT_DZ_M,
    VLA_ESCALATION_SAFE_CLEAR_DZ_M,
    VLA_ESCALATION_SAFE_CLEAR_Z_FLOOR_M,
)
from alphaapollo.domains.robotics.environment.projection import format_observation
from alphaapollo.tool_execution.environments import EnvironmentTransition

_HANDBACK_SYNC_KEYS = (
    "arms",
    "steps_remaining",
    "seconds_remaining",
    "remaining_steps",
    "episode_steps_used",
    "remaining_time_s",
)


def tool_action(call_id: str, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(dict(arguments))},
            }
        ],
    }


def parse_json_obs(observation_text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(observation_text)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def arm_poses_from_obs(
    obs_dict: Mapping[str, Any] | None,
) -> dict[str, tuple[float, float, float]]:
    if not isinstance(obs_dict, Mapping):
        return {}
    arms = obs_dict.get("arms")
    if not isinstance(arms, Mapping):
        return {}
    poses: dict[str, tuple[float, float, float]] = {}
    for arm, info in arms.items():
        if not isinstance(info, Mapping):
            continue
        pose = info.get("pose")
        if (
            isinstance(pose, (list, tuple))
            and len(pose) >= 3
            and all(
                not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
                for v in pose[:3]
            )
        ):
            poses[str(arm)] = (float(pose[0]), float(pose[1]), float(pose[2]))
    return poses


def total_displacement(
    before: Mapping[str, tuple[float, float, float]],
    after: Mapping[str, tuple[float, float, float]],
) -> float:
    total = 0.0
    for arm, p0 in before.items():
        p1 = after.get(arm)
        if p1 is not None:
            total += math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
    return total


def merge_terminal_transition(
    trigger_transition: EnvironmentTransition,
    last_transition: EnvironmentTransition,
    summary: Mapping[str, Any],
) -> EnvironmentTransition:
    """Attribute a terminal orchestrated outcome back to the Agent's triggering turn."""

    payload = deepcopy(last_transition.metadata.get("observation") or {})
    trigger_payload = trigger_transition.metadata.get("observation") or {}
    if isinstance(payload, dict) and isinstance(trigger_payload, Mapping):
        for key in ("tool", "planner_text", "agent_claim", "error"):
            if key in trigger_payload:
                payload[key] = deepcopy(trigger_payload[key])
            else:
                payload.pop(key, None)
        payload.update(
            environment_terminated=True,
            environment_success=None,
            next_action_required=False,
            workflow_closed_loop=deepcopy(dict(summary)),
        )

    obs_dict = parse_json_obs(last_transition.observation)
    if obs_dict is not None:
        obs_dict["workflow_closed_loop"] = deepcopy(dict(summary))
        obs_text = format_observation(obs_dict)
    else:
        obs_text = last_transition.observation

    metadata = deepcopy(dict(trigger_transition.metadata))
    for key in ("episode_steps_used", "turns_used", "session", "internal_error"):
        if key in last_transition.metadata:
            metadata[key] = deepcopy(last_transition.metadata[key])
    metadata.update(
        observation=payload,
        termination_reason=last_transition.termination_reason,
        workflow_closed_loop=deepcopy(dict(summary)),
    )
    return EnvironmentTransition(
        observation=obs_text,
        reward=last_transition.reward,
        done=True,
        success=last_transition.success,
        response_format_valid=trigger_transition.response_format_valid,
        env_action_valid=trigger_transition.env_action_valid,
        termination_reason=last_transition.termination_reason,
        metadata=metadata,
    )


def merge_handback_transition(
    robot: Any,
    trigger_transition: EnvironmentTransition,
    last_transition: EnvironmentTransition,
    orig_feedback: Any | None,
    summary: Mapping[str, Any],
) -> EnvironmentTransition:
    """Hand back control to P1 with fresh post-orchestration poses, budget, and images."""

    base_obs = parse_json_obs(trigger_transition.observation)
    latest_obs = parse_json_obs(last_transition.observation)
    if base_obs is not None:
        if latest_obs is not None:
            for key in _HANDBACK_SYNC_KEYS:
                if key in latest_obs:
                    base_obs[key] = deepcopy(latest_obs[key])
        base_obs["workflow_closed_loop"] = deepcopy(dict(summary))
        merged_text = format_observation(base_obs)
    elif trigger_transition.observation and trigger_transition.observation.strip():
        # Preserve non-JSON triggering tool output (e.g. bash/programs stdout) verbatim
        # and append fresh post-orchestration state + workflow_closed_loop summary.
        footer: dict[str, Any] = {"workflow_closed_loop": deepcopy(dict(summary))}
        if latest_obs is not None:
            for key in _HANDBACK_SYNC_KEYS:
                if key in latest_obs:
                    footer[key] = deepcopy(latest_obs[key])
        footer_text = format_observation(footer)
        merged_text = f"{trigger_transition.observation}\n\n[workflow_closed_loop]\n{footer_text}"
    elif latest_obs is not None:
        latest_obs["workflow_closed_loop"] = deepcopy(dict(summary))
        merged_text = format_observation(latest_obs)
    else:
        merged_text = last_transition.observation

    fresh_images = robot.last_image_blocks()
    if orig_feedback is not None:
        robot._feedback = replace(
            orig_feedback,
            observation_text=merged_text,
            image_blocks=fresh_images if fresh_images else orig_feedback.image_blocks,
        )

    metadata = deepcopy(dict(trigger_transition.metadata))
    for key in ("episode_steps_used", "turns_used", "session"):
        if key in last_transition.metadata:
            metadata[key] = deepcopy(last_transition.metadata[key])
    last_meta_obs = last_transition.metadata.get("observation")
    if isinstance(metadata.get("observation"), dict):
        if isinstance(last_meta_obs, Mapping):
            for key in ("remaining_steps", "episode_steps_used", "remaining_time_s"):
                if key in last_meta_obs:
                    metadata["observation"][key] = deepcopy(last_meta_obs[key])
        metadata["observation"]["workflow_closed_loop"] = deepcopy(dict(summary))
    metadata["workflow_closed_loop"] = deepcopy(dict(summary))
    return replace(trigger_transition, observation=merged_text, metadata=metadata)


def build_clear_targets(arms_info: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute safe upward clear targets for low arms prior to ``vla_act`` handoff."""

    targets: list[dict[str, Any]] = []
    for arm, info in arms_info.items():
        pose = info["pose"]
        home = info["home_xyz"]
        if pose is None:
            continue
        clear_floor = (
            home[2] - VLA_ESCALATION_SAFE_CLEAR_DZ_M
            if home is not None
            else VLA_ESCALATION_SAFE_CLEAR_Z_FLOOR_M
        )
        if pose[2] < clear_floor:
            target_z = pose[2] + VLA_ESCALATION_SAFE_CLEAR_DZ_M
            if home is not None:
                target_z = min(target_z, home[2])
            if target_z > pose[2] + 0.015:
                targets.append({"arm": arm, "pose": [pose[0], pose[1], target_z, *pose[3:]]})
    return targets


def build_stall_recovery_target(plan: Mapping[str, Any]) -> tuple[str, list[float]]:
    """Resolve effective recovery mode and 6-DOF target pose for a stalled empty arm."""

    mode = str(plan["mode"])
    pose = list(plan["current_pose"])
    home_pose = plan.get("home_pose")
    home = plan.get("home_xyz")
    if mode == "home_reset" and isinstance(home_pose, list) and len(home_pose) == 6:
        return mode, list(home_pose)
    if mode == "home_reset" and isinstance(home, list) and len(home) >= 3:
        return mode, [home[0], home[1], home[2], pose[3], pose[4], pose[5]]
    target_z = pose[2] + STALL_RECOVERY_LIFT_DZ_M
    if isinstance(home, list) and len(home) >= 3:
        target_z = min(target_z, home[2] + 0.05)
    return "vertical_lift", [pose[0], pose[1], target_z, pose[3], pose[4], pose[5]]


def build_escalation_summary(
    *,
    plan: Mapping[str, Any],
    prep_actions: list[str],
    chunks: int,
    vla_steps: int,
    total_steps: int,
    stop_reason: str,
    handed_back: bool,
) -> dict[str, Any]:
    return {
        "action": "vla_escalation_handback" if handed_back else "vla_escalation_completed",
        "trigger": plan["trigger"],
        "profile": plan["profile"],
        "prep": prep_actions,
        "chunks": chunks,
        "vla_steps": vla_steps,
        "total_orchestrated_steps": total_steps,
        "stop_reason": stop_reason,
        "hint": (
            "Bounded closed-loop VLA trial paused; inspect updated images and continue "
            "with vla_act if progressing or geometric tools otherwise."
            if handed_back
            else "Episode terminated during closed-loop VLA escalation."
        ),
    }


def build_stall_summary(
    *, arm: str, mode: str, stop_reason: str, steps_used: int
) -> dict[str, Any]:
    return {
        "action": f"stall_{mode}",
        "arm": arm,
        "stop_reason": stop_reason,
        "steps_used": steps_used,
        "hint": (
            f"Auto-cleared stalled {arm} arm ({mode}); inspect updated scene and "
            "re-plan approach with adjusted pitch/yaw or alternate arm."
        ),
    }


def classify_vla_chunk_stop(obs_dict: Mapping[str, Any] | None, *, delta_steps: int) -> str | None:
    """Return an early-stop reason for a ``vla_act`` chunk, or ``None`` to keep running."""

    nested_tool = obs_dict.get("tool") if isinstance(obs_dict, Mapping) else None
    if isinstance(obs_dict, Mapping) and (
        bool(obs_dict.get("error"))
        or (isinstance(nested_tool, Mapping) and bool(nested_tool.get("error")))
    ):
        return "vla_error"
    chunk_stop = obs_dict.get("stop_reason") if isinstance(obs_dict, Mapping) else None
    if chunk_stop in {"timeout", "no_steps_left"}:
        return f"vla_{chunk_stop}"
    actions_exec = (
        obs_dict.get("actions_executed")
        if isinstance(obs_dict, Mapping) and "actions_executed" in obs_dict
        else (obs_dict.get("steps_used") if isinstance(obs_dict, Mapping) else None)
    )
    if chunk_stop == "no_motion" or delta_steps == 0 or actions_exec == 0:
        return "vla_no_motion"
    return None
