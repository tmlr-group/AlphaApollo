# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Opt-in active closed-loop workflow orchestration wrapper.

Wraps a ``RobotEnvironment`` (mirroring :class:`IdleFallbackEnvironment`) ONLY when
Active orchestration flags (``vla_escalation`` or ``active_stall_recovery``) are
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

import time
from collections.abc import Callable, Mapping
from typing import Any

from alphaapollo.domains.robotics.environment._workflow_control.config import (
    VLA_ESCALATION_CLOSED_OPENING_M,
    VLA_ESCALATION_LOW_MOTION_M,
    VLA_ESCALATION_MIN_ACTION_BUDGET,
    handback_reserve_steps,
)
from alphaapollo.domains.robotics.environment._workflow_control.transitions import (
    arm_poses_from_obs,
    build_clear_targets,
    build_escalation_summary,
    build_stall_recovery_target,
    build_stall_summary,
    classify_vla_chunk_stop,
    merge_handback_transition,
    merge_terminal_transition,
    parse_json_obs,
    tool_action,
    total_displacement,
)
from alphaapollo.tool_execution.environments import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentState,
    EnvironmentTransition,
)


class ClosedLoopWorkflowEnvironment(BaseEnvironment[str, Any]):
    """Active closed-loop orchestration wrapper around a ``RobotEnvironment``."""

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
        return f"wf-closed-loop-{prefix}-{self._synthetic_seq}"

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
        scope_origin: dict[str, Any] = {"via": "workflow_closed_loop", "phase": phase}
        if extra_scope:
            scope_origin.update(extra_scope)
        action = tool_action(self._next_call_id(prefix), tool_name, arguments)
        transition = self._robot.step(
            action,
            workflow_scope={"origin": scope_origin},
            consume_turn=False,
        )
        self._latest_synthetic = transition
        return transition

    def _merge_handback(
        self,
        trigger_transition: EnvironmentTransition,
        last_transition: EnvironmentTransition,
        orig_feedback: Any | None,
        summary: Mapping[str, Any],
    ) -> EnvironmentTransition:
        return merge_handback_transition(
            self._robot, trigger_transition, last_transition, orig_feedback, summary
        )

    def _prepare_vla_handoff(
        self,
        ctrl: Any,
        trigger_transition: EnvironmentTransition,
    ) -> tuple[EnvironmentTransition, list[str]]:
        """Open held/closed grippers and lift low arms clear before invoking ``vla_act``."""

        last = trigger_transition
        prep_actions: list[str] = []
        arms_info = ctrl.arm_handoff_state()
        arms_to_release = [
            arm
            for arm, info in arms_info.items()
            if info["holding"]
            or (
                info["opening_m"] is not None
                and info["opening_m"] <= VLA_ESCALATION_CLOSED_OPENING_M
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
                return last, prep_actions

        clear_targets = build_clear_targets(ctrl.arm_handoff_state())
        if clear_targets and not self._deadline_exceeded():
            last = self._synthetic_step(
                prefix="clr",
                tool_name="move",
                arguments={"targets": clear_targets},
                phase="safe_clear",
            )
            prep_actions.append(f"clear({','.join(t['arm'] for t in clear_targets)})")
        return last, prep_actions

    def _execute_vla_chunks(
        self,
        *,
        vla_spec: Any,
        last: EnvironmentTransition,
        plan: Mapping[str, Any],
        allow_completion: bool,
        reserve_steps: int,
    ) -> tuple[EnvironmentTransition, int, int, str]:
        """Run progress-gated closed-loop ``vla_act`` chunks bounded by step budget."""

        budget = int(plan["episode_budget"])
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
                min_chunk = 1 if allow_completion else VLA_ESCALATION_MIN_ACTION_BUDGET
                if avail < min_chunk:
                    stop_reason = "no_steps_left" if allow_completion else "handback_reserve"
                    break
                chunk_actions = min(chunk_cap, remaining_vla_budget, avail)
            else:
                chunk_actions = min(chunk_cap, remaining_vla_budget)

            pre_poses = arm_poses_from_obs(parse_json_obs(last.observation))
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

            obs_dict = parse_json_obs(last.observation)
            early_stop = classify_vla_chunk_stop(obs_dict, delta_steps=delta_steps)
            if early_stop is not None:
                stop_reason = early_stop
                break

            post_poses = arm_poses_from_obs(obs_dict)
            if pre_poses and post_poses:
                if total_displacement(pre_poses, post_poses) < VLA_ESCALATION_LOW_MOTION_M:
                    low_motion_chunks += 1
                    if low_motion_chunks >= 2:
                        stop_reason = "vla_low_progress"
                        break
                else:
                    low_motion_chunks = 0
        else:
            stop_reason = "call_limit"
        return last, chunks_ran, vla_steps, stop_reason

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
        rem_before = self._robot._remaining_steps()
        if (
            rem_before is not None
            and (rem_before - reserve_steps) < VLA_ESCALATION_MIN_ACTION_BUDGET
        ):
            return trigger_transition

        steps_start = int(self._robot._steps_used)
        last, prep_actions = self._prepare_vla_handoff(ctrl, trigger_transition)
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
            return merge_terminal_transition(trigger_transition, last, summary)

        last, chunks_ran, vla_steps, stop_reason = self._execute_vla_chunks(
            vla_spec=vla_spec,
            last=last,
            plan=plan,
            allow_completion=allow_completion,
            reserve_steps=reserve_steps,
        )
        handed_back = not last.done
        ctrl.record_vla_escalation(
            steps_used=self._robot._steps_used,
            trigger=str(plan["trigger"]),
            chunks=chunks_ran,
            vla_steps=vla_steps,
            stop_reason=stop_reason,
            handed_back=handed_back,
        )
        summary = build_escalation_summary(
            plan=plan,
            prep_actions=prep_actions,
            chunks=chunks_ran,
            vla_steps=vla_steps,
            total_steps=max(0, int(self._robot._steps_used) - steps_start),
            stop_reason=stop_reason,
            handed_back=handed_back,
        )
        if last.done:
            return merge_terminal_transition(trigger_transition, last, summary)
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
        mode, target_pose = build_stall_recovery_target(plan)
        before_steps = int(self._robot._steps_used)
        last = self._synthetic_step(
            prefix="rec",
            tool_name="move",
            arguments={"targets": [{"arm": arm, "pose": target_pose}]},
            phase=f"stall_{mode}",
        )
        obs_dict = parse_json_obs(last.observation)
        move_stop = str((obs_dict or {}).get("stop_reason") or "unknown")
        ctrl.record_stall_recovery(
            arm=arm,
            mode=mode,
            steps_used=self._robot._steps_used,
            stop_reason=move_stop,
        )
        summary = build_stall_summary(
            arm=arm,
            mode=mode,
            stop_reason=move_stop,
            steps_used=max(0, int(self._robot._steps_used) - before_steps),
        )
        if last.done:
            return merge_terminal_transition(trigger_transition, last, summary)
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
            self._robot.fail_open_workflow_control("closed_loop_orchestrator", exc)
            latest = self._latest_synthetic
            if latest is not None and latest.done:
                return merge_terminal_transition(
                    transition,
                    latest,
                    {"action": "closed_loop_fail_open_terminal", "error": type(exc).__name__},
                )
            if (
                getattr(self._robot, "state", None) is not EnvironmentState.ACTIVE
                and latest is not None
            ):
                return latest
            if latest is not None:
                return self._merge_handback(
                    transition,
                    latest,
                    orig_feedback,
                    {"action": "closed_loop_fail_open_handback", "error": type(exc).__name__},
                )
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
        if hasattr(self._environment, "state"):
            return self._environment.state
        return self._robot.state

    @property
    def session(self) -> Any:
        inner = getattr(self._environment, "session", None)
        return inner if inner is not None else getattr(self._robot, "session", None)

    @property
    def execution_evidence(self) -> dict[str, Any]:
        if hasattr(self._environment, "execution_evidence"):
            return self._environment.execution_evidence
        return self._robot.execution_evidence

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
