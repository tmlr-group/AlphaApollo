# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Opt-in Workflow V4 active closed-loop orchestration wrapper.

Wraps a ``RobotEnvironment`` (mirroring :class:`IdleFallbackEnvironment`) ONLY when
V4 active orchestration flags (``vla_escalation`` or ``active_stall_recovery``) are
explicitly enabled. All orchestrated sub-steps run sequentially *after* the Agent's
turn completes through ``robot.step(..., consume_turn=False)`` so step budgets,
recorders, ``ExecutionTurnLedger``, ``HarnessJournal``, and fresh 3-camera images
stay 100% consistent without re-entering ``execute_step()``.

Every orchestration hook is guarded by a W7 fail-open circuit breaker: any unexpected
exception logs, records into ``execution_evidence["workflow_control"]["errors"]``,
disables the control plane for the remainder of the episode, and returns the latest
uncorrupted transition.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    V4_ESCALATION_CLOSED_OPENING_M,
    V4_ESCALATION_LOW_MOTION_M,
    V4_ESCALATION_MIN_ACTION_BUDGET,
    V4_ESCALATION_SAFE_CLEAR_DZ_M,
    V4_ESCALATION_SAFE_CLEAR_Z_FLOOR_M,
    V4_RECOVERY_LIFT_DZ_M,
    handback_reserve_steps,
)
from alphaapollo.domains.robotics.environment.projection import format_observation
from alphaapollo.tool_execution.environments import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentState,
    EnvironmentTransition,
)


def _tool_action(call_id: str, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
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


def _parse_json_obs(observation_text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(observation_text)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _arm_poses_from_obs(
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


def _total_displacement(
    before: Mapping[str, tuple[float, float, float]],
    after: Mapping[str, tuple[float, float, float]],
) -> float:
    total = 0.0
    for arm, p0 in before.items():
        p1 = after.get(arm)
        if p1 is not None:
            total += math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
    return total


class WorkflowV4Environment(BaseEnvironment[str, Any]):
    """Active closed-loop V4 orchestration wrapper around a ``RobotEnvironment``."""

    def __init__(
        self,
        environment: BaseEnvironment[str, Any],
        *,
        robot: Any,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._environment = environment
        self._robot = robot
        self._clock = clock
        self._synthetic_seq = 0
        self._latest_synthetic: EnvironmentTransition | None = None

    def _next_call_id(self, prefix: str) -> str:
        self._synthetic_seq += 1
        return f"wf-v4-{prefix}-{self._synthetic_seq}"

    def _vla_tool_spec(self) -> Any | None:
        for spec in self._robot.tool_specs():
            if getattr(spec, "tool_id", None) == "vla_act":
                return spec
        return None

    def _build_vla_arguments(self, spec: Any, max_actions: int) -> dict[str, Any]:
        params = getattr(spec, "parameters", None)
        props = params.get("properties", {}) if isinstance(params, Mapping) else {}
        args: dict[str, Any] = {"max_actions": int(max_actions)}
        if isinstance(props, Mapping) and "instruction" in props:
            args["instruction"] = str(self._robot._instruction)
        return args

    def _deadline_exceeded(self, margin_s: float = 15.0) -> bool:
        deadline = getattr(self._robot, "_deadline_monotonic", None)
        if deadline is None:
            return False
        return self._clock() + margin_s >= deadline

    def _synthetic_step(
        self,
        *,
        prefix: str,
        tool_name: str,
        arguments: Mapping[str, Any],
        phase: str,
        extra_scope: Mapping[str, Any] | None = None,
    ) -> EnvironmentTransition:
        scope_origin: dict[str, Any] = {"via": "workflow_v4", "phase": phase}
        if extra_scope:
            scope_origin.update(extra_scope)
        action = _tool_action(self._next_call_id(prefix), tool_name, arguments)
        transition = self._robot.step(
            action,
            workflow_scope={"origin": scope_origin},
            consume_turn=False,
        )
        self._latest_synthetic = transition
        return transition

    def _merge_terminal(
        self,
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
                workflow_v4=deepcopy(dict(summary)),
            )

        obs_dict = _parse_json_obs(last_transition.observation)
        if obs_dict is not None:
            obs_dict["workflow_v4"] = deepcopy(dict(summary))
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
            workflow_v4=deepcopy(dict(summary)),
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

    def _merge_handback(
        self,
        trigger_transition: EnvironmentTransition,
        last_transition: EnvironmentTransition,
        orig_feedback: Any | None,
        summary: Mapping[str, Any],
    ) -> EnvironmentTransition:
        """Hand back control to P1 with fresh post-orchestration poses, budget, and images."""

        base_obs = _parse_json_obs(trigger_transition.observation)
        latest_obs = _parse_json_obs(last_transition.observation)
        if base_obs is not None:
            if latest_obs is not None:
                for key in (
                    "arms",
                    "steps_remaining",
                    "seconds_remaining",
                    "remaining_steps",
                    "episode_steps_used",
                    "remaining_time_s",
                ):
                    if key in latest_obs:
                        base_obs[key] = deepcopy(latest_obs[key])
            base_obs["workflow_v4"] = deepcopy(dict(summary))
            merged_text = format_observation(base_obs)
        elif trigger_transition.observation and trigger_transition.observation.strip():
            # Preserve non-JSON triggering tool output (e.g. bash/programs stdout) verbatim
            # and append fresh post-orchestration state + workflow_v4 summary.
            footer: dict[str, Any] = {"workflow_v4": deepcopy(dict(summary))}
            if latest_obs is not None:
                for key in (
                    "arms",
                    "steps_remaining",
                    "seconds_remaining",
                    "remaining_steps",
                    "episode_steps_used",
                    "remaining_time_s",
                ):
                    if key in latest_obs:
                        footer[key] = deepcopy(latest_obs[key])
            merged_text = (
                f"{trigger_transition.observation}\n\n[workflow_v4]\n{format_observation(footer)}"
            )
        elif latest_obs is not None:
            latest_obs["workflow_v4"] = deepcopy(dict(summary))
            merged_text = format_observation(latest_obs)
        else:
            merged_text = last_transition.observation

        fresh_images = self._robot.last_image_blocks()
        if orig_feedback is not None:
            self._robot._feedback = replace(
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
            metadata["observation"]["workflow_v4"] = deepcopy(dict(summary))
        metadata["workflow_v4"] = deepcopy(dict(summary))
        return replace(
            trigger_transition,
            observation=merged_text,
            metadata=metadata,
        )

    def _run_vla_escalation(
        self,
        trigger_transition: EnvironmentTransition,
        orig_feedback: Any | None,
        plan: Mapping[str, Any],
    ) -> EnvironmentTransition:
        ctrl = self._robot._workflow_control
        vla_spec = self._vla_tool_spec()
        if ctrl is None or vla_spec is None or self._deadline_exceeded():
            return trigger_transition

        budget = int(plan["episode_budget"])
        allow_completion = bool(plan.get("allow_vla_completion", False))
        reserve_steps = (
            0
            if allow_completion
            else handback_reserve_steps(
                budget, has_step_budget=self._robot._max_episode_steps is not None
            )
        )
        # Never perform destructive Phase-1 release/clear unless enough step budget
        # remains above the handback reserve for at least one real VLA action chunk.
        rem_before = self._robot._remaining_steps()
        if (
            rem_before is not None
            and (rem_before - reserve_steps) < V4_ESCALATION_MIN_ACTION_BUDGET
        ):
            return trigger_transition

        steps_start = int(self._robot._steps_used)
        last: EnvironmentTransition = trigger_transition
        prep_actions: list[str] = []

        # Phase 1: Safe Handoff Preparation (release held/closed jaws + clear low arms).
        arms_info = ctrl.arm_handoff_state()
        arms_to_release = [
            arm
            for arm, info in arms_info.items()
            if info["holding"]
            or (
                info["opening_m"] is not None
                and info["opening_m"] <= V4_ESCALATION_CLOSED_OPENING_M
            )
        ]
        if arms_to_release and not self._deadline_exceeded():
            last = self._synthetic_step(
                prefix="rel",
                tool_name="release",
                arguments={"arms": arms_to_release},
                phase="safe_release",
            )
            prep_actions.append(f"release({','.join(arms_to_release)})")
            if last.done:
                summary = {
                    "action": "vla_escalation",
                    "trigger": plan["trigger"],
                    "profile": plan["profile"],
                    "prep": prep_actions,
                    "chunks": 0,
                    "vla_steps": 0,
                    "stop_reason": "episode_ended_in_prep",
                    "handed_back": False,
                }
                ctrl.record_vla_escalation(
                    steps_used=self._robot._steps_used,
                    trigger=str(plan["trigger"]),
                    chunks=0,
                    vla_steps=0,
                    stop_reason="episode_ended_in_prep",
                    handed_back=False,
                )
                return self._merge_terminal(trigger_transition, last, summary)

        arms_info = ctrl.arm_handoff_state()
        clear_targets: list[dict[str, Any]] = []
        for arm, info in arms_info.items():
            pose = info["pose"]
            home = info["home_xyz"]
            if pose is None:
                continue
            clear_floor = (
                home[2] - V4_ESCALATION_SAFE_CLEAR_DZ_M
                if home is not None
                else V4_ESCALATION_SAFE_CLEAR_Z_FLOOR_M
            )
            if pose[2] < clear_floor:
                target_z = pose[2] + V4_ESCALATION_SAFE_CLEAR_DZ_M
                if home is not None:
                    target_z = min(target_z, home[2])
                if target_z > pose[2] + 0.015:
                    clear_targets.append(
                        {"arm": arm, "pose": [pose[0], pose[1], target_z, *pose[3:]]}
                    )
        if clear_targets and not self._deadline_exceeded():
            last = self._synthetic_step(
                prefix="clr",
                tool_name="move",
                arguments={"targets": clear_targets},
                phase="safe_clear",
            )
            prep_actions.append(f"clear({','.join(t['arm'] for t in clear_targets)})")
            if last.done:
                summary = {
                    "action": "vla_escalation",
                    "trigger": plan["trigger"],
                    "profile": plan["profile"],
                    "prep": prep_actions,
                    "chunks": 0,
                    "vla_steps": 0,
                    "stop_reason": "episode_ended_in_prep",
                    "handed_back": False,
                }
                ctrl.record_vla_escalation(
                    steps_used=self._robot._steps_used,
                    trigger=str(plan["trigger"]),
                    chunks=0,
                    vla_steps=0,
                    stop_reason="episode_ended_in_prep",
                    handed_back=False,
                )
                return self._merge_terminal(trigger_transition, last, summary)

        # Phase 2: Bounded Closed-Loop vla_act Execution + Progress Check.
        # Bound by total VLA step budget (max_chunks * chunk_cap) with a safety call cap
        # so DefaultToolset._vla_hold_act "holding" interrupts (10-30 steps each) do not
        # prematurely abort a progressing multi-object carry mid-air.
        max_chunks = int(plan["max_chunks"])
        chunk_cap = int(plan["chunk_actions"])
        max_vla_steps = (
            max(budget, max_chunks * chunk_cap)
            if allow_completion
            else max(chunk_cap, max_chunks * chunk_cap)
        )
        max_calls = (
            max(24, (max_vla_steps // 20) + 4)
            if allow_completion
            else max(max_chunks, max_chunks * 4)
        )
        chunks_ran = 0
        vla_steps = 0
        low_motion_chunks = 0
        stop_reason = "step_budget_limit"

        for call_idx in range(1, max_calls + 1):
            if vla_steps >= max_vla_steps:
                stop_reason = "step_budget_limit"
                break
            if self._deadline_exceeded():
                stop_reason = "deadline"
                break
            remaining_vla_budget = max_vla_steps - vla_steps
            rem = self._robot._remaining_steps()
            if rem is not None:
                avail = rem - reserve_steps
                min_chunk = 1 if allow_completion else V4_ESCALATION_MIN_ACTION_BUDGET
                if avail < min_chunk:
                    stop_reason = "no_steps_left" if allow_completion else "handback_reserve"
                    break
                chunk_actions = min(chunk_cap, remaining_vla_budget, avail)
            else:
                chunk_actions = min(chunk_cap, remaining_vla_budget)

            pre_poses = _arm_poses_from_obs(_parse_json_obs(last.observation))
            before_steps = int(self._robot._steps_used)
            last = self._synthetic_step(
                prefix="vla",
                tool_name="vla_act",
                arguments=self._build_vla_arguments(vla_spec, chunk_actions),
                phase="vla_escalation",
                extra_scope={"chunk": call_idx},
            )
            chunks_ran += 1
            delta_steps = max(0, int(self._robot._steps_used) - before_steps)
            vla_steps += delta_steps
            if last.done:
                stop_reason = "episode_ended"
                break

            obs_dict = _parse_json_obs(last.observation)
            nested_tool = obs_dict.get("tool") if isinstance(obs_dict, Mapping) else None
            has_error = isinstance(obs_dict, Mapping) and (
                bool(obs_dict.get("error"))
                or (isinstance(nested_tool, Mapping) and bool(nested_tool.get("error")))
            )
            if has_error:
                stop_reason = "vla_error"
                break
            chunk_stop = obs_dict.get("stop_reason") if isinstance(obs_dict, Mapping) else None
            if chunk_stop in {"timeout", "no_steps_left"}:
                stop_reason = f"vla_{chunk_stop}"
                break
            actions_exec = (
                obs_dict.get("actions_executed")
                if isinstance(obs_dict, Mapping) and "actions_executed" in obs_dict
                else (obs_dict.get("steps_used") if isinstance(obs_dict, Mapping) else None)
            )
            if chunk_stop == "no_motion" or delta_steps == 0 or actions_exec == 0:
                stop_reason = "vla_no_motion"
                break

            post_poses = _arm_poses_from_obs(obs_dict)
            if pre_poses and post_poses:
                disp = _total_displacement(pre_poses, post_poses)
                if disp < V4_ESCALATION_LOW_MOTION_M:
                    low_motion_chunks += 1
                    if low_motion_chunks >= 2:
                        stop_reason = "vla_low_progress"
                        break
                else:
                    low_motion_chunks = 0
        else:
            stop_reason = "call_limit"

        handed_back = not last.done
        ctrl.record_vla_escalation(
            steps_used=self._robot._steps_used,
            trigger=str(plan["trigger"]),
            chunks=chunks_ran,
            vla_steps=vla_steps,
            stop_reason=stop_reason,
            handed_back=handed_back,
        )
        summary = {
            "action": "vla_escalation_handback" if handed_back else "vla_escalation_completed",
            "trigger": plan["trigger"],
            "profile": plan["profile"],
            "prep": prep_actions,
            "chunks": chunks_ran,
            "vla_steps": vla_steps,
            "total_orchestrated_steps": max(0, int(self._robot._steps_used) - steps_start),
            "stop_reason": stop_reason,
            "hint": (
                "Bounded closed-loop VLA trial paused; inspect updated images and continue "
                "with vla_act if progressing or geometric tools otherwise."
                if handed_back
                else "Episode terminated during closed-loop VLA escalation."
            ),
        }
        if last.done:
            return self._merge_terminal(trigger_transition, last, summary)
        return self._merge_handback(trigger_transition, last, orig_feedback, summary)

    def _run_stall_recovery(
        self,
        trigger_transition: EnvironmentTransition,
        orig_feedback: Any | None,
        plan: Mapping[str, Any],
    ) -> EnvironmentTransition:
        ctrl = self._robot._workflow_control
        if ctrl is None or self._deadline_exceeded():
            return trigger_transition

        arm = str(plan["arm"])
        mode = str(plan["mode"])
        pose = list(plan["current_pose"])
        home_pose = plan.get("home_pose")
        home = plan.get("home_xyz")
        if mode == "home_reset" and isinstance(home_pose, list) and len(home_pose) == 6:
            # Command full 6-DOF home orientation for an empty arm to unwind singular wrists.
            target_pose = list(home_pose)
        elif mode == "home_reset" and isinstance(home, list) and len(home) >= 3:
            target_pose = [home[0], home[1], home[2], pose[3], pose[4], pose[5]]
        else:
            mode = "vertical_lift"
            target_z = pose[2] + V4_RECOVERY_LIFT_DZ_M
            if isinstance(home, list) and len(home) >= 3:
                target_z = min(target_z, home[2] + 0.05)
            target_pose = [pose[0], pose[1], target_z, pose[3], pose[4], pose[5]]

        before_steps = int(self._robot._steps_used)
        last = self._synthetic_step(
            prefix="rec",
            tool_name="move",
            arguments={"targets": [{"arm": arm, "pose": target_pose}]},
            phase=f"stall_{mode}",
        )
        obs_dict = _parse_json_obs(last.observation)
        move_stop = str((obs_dict or {}).get("stop_reason") or "unknown")
        ctrl.record_stall_recovery(
            arm=arm,
            mode=mode,
            steps_used=self._robot._steps_used,
            stop_reason=move_stop,
        )
        summary = {
            "action": f"stall_{mode}",
            "arm": arm,
            "stop_reason": move_stop,
            "steps_used": max(0, int(self._robot._steps_used) - before_steps),
            "hint": (
                f"Auto-cleared stalled {arm} arm ({mode}); inspect updated scene and "
                "re-plan approach with adjusted pitch/yaw or alternate arm."
            ),
        }
        if last.done:
            return self._merge_terminal(trigger_transition, last, summary)
        return self._merge_handback(trigger_transition, last, orig_feedback, summary)

    def _maybe_orchestrate(self, transition: EnvironmentTransition) -> EnvironmentTransition:
        if transition.done or self._robot is None:
            return transition
        ctrl = getattr(self._robot, "_workflow_control", None)
        if ctrl is None:
            return transition
        orig_feedback = getattr(self._robot, "_feedback", None)
        self._latest_synthetic = None
        try:
            plan = ctrl.plan_active_orchestration(
                steps_used=int(self._robot._steps_used),
                remaining_steps=self._robot._remaining_steps(),
                vla_available=self._vla_tool_spec() is not None,
            )
            if plan is None:
                return transition
            if plan["kind"] == "vla_escalation":
                return self._run_vla_escalation(transition, orig_feedback, plan)
            if plan["kind"] == "stall_recovery":
                return self._run_stall_recovery(transition, orig_feedback, plan)
            return transition
        except Exception as exc:  # noqa: BLE001 - W7 fail-open circuit breaker
            self._robot.fail_open_workflow_control("v4_orchestrator", exc)
            latest = self._latest_synthetic
            if latest is not None and latest.done:
                return self._merge_terminal(
                    transition,
                    latest,
                    {"action": "v4_fail_open_terminal", "error": type(exc).__name__},
                )
            if (
                getattr(self._robot, "state", None) is not EnvironmentState.ACTIVE
                and latest is not None
            ):
                return latest
            if orig_feedback is not None:
                self._robot._feedback = orig_feedback
            return transition
        finally:
            self._latest_synthetic = None

    # ------------------------------------------------------------------
    # BaseEnvironment forwarding contract (mirrors IdleFallbackEnvironment)
    # ------------------------------------------------------------------
    @property
    def state(self) -> EnvironmentState:
        return getattr(self._environment, "state", self._robot.state)

    @property
    def session(self) -> Any:
        inner = getattr(self._environment, "session", None)
        return inner if inner is not None else getattr(self._robot, "session", None)

    @property
    def execution_evidence(self) -> dict[str, Any]:
        return getattr(self._environment, "execution_evidence", self._robot.execution_evidence)

    def current_input(self) -> EnvironmentInitResult:
        fn = getattr(self._environment, "current_input", None)
        return fn() if callable(fn) else self._robot.current_input()

    def last_image_blocks(self) -> tuple[Mapping[str, Any], ...]:
        fn = getattr(self._environment, "last_image_blocks", None)
        return fn() if callable(fn) else self._robot.last_image_blocks()

    def tool_specs(self) -> tuple[Any, ...]:
        return self._environment.tool_specs()

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        return self._environment.init(context)

    def step(self, action: Any) -> EnvironmentTransition:
        transition = self._environment.step(action)
        return self._maybe_orchestrate(transition)

    def reject_tool_call(self, action: Any) -> EnvironmentTransition:
        return self._environment.reject_tool_call(action)

    def agent_exited(self, reason: str) -> EnvironmentTransition | None:
        if getattr(self._robot, "state", None) is not EnvironmentState.ACTIVE:
            return None
        hook = getattr(self._environment, "agent_exited", None)
        if callable(hook):
            return hook(reason)
        return None

    @property
    def records_compaction_summary(self) -> bool:
        return self._environment.records_compaction_summary

    @property
    def compaction_guide(self) -> str | None:
        return getattr(self._environment, "compaction_guide", None)

    def record_compaction_summary(self, summary: str) -> bool:
        return self._environment.record_compaction_summary(summary)

    def project_termination_reason(self, reason: str) -> str:
        return self._environment.project_termination_reason(reason)

    def project_response(self, response: object) -> Any:
        return self._environment.project_response(response)

    def continuation_messages(
        self,
        response: object,
        transition: object,
    ) -> tuple[Mapping[str, Any], ...]:
        return self._environment.continuation_messages(response, transition)

    def terminate(self, reason: str) -> None:
        self._environment.terminate(reason)

    def close(self) -> None:
        self._environment.close()
