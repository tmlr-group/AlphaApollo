"""Opt-in, backend-declared motion policies over the existing native step path."""

from __future__ import annotations

import json
import math
import threading
from copy import deepcopy
from dataclasses import replace

import numpy as np

from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.grasp_geometry import read_grasp_geometry
from alphaapollo.domains.robotics.runtime.motion_declaration import (
    RecoveryCheckEvidence,
    read_motion_declaration,
)
from alphaapollo.domains.robotics.runtime.motion_intent import (
    GripperCompletionEvidence,
    MotionBudget,
    MotionIntentError,
    PoseSnapshot,
    RecoveryBinding,
    RecoveryState,
    ToolOrientation,
    UntilCondition,
    admit_until,
    evaluate_until,
    resolve_profile,
)
from alphaapollo.domains.robotics.runtime.pose import (
    local_to_world,
    rotate_quaternion,
    rotation_error,
)
from alphaapollo.domains.robotics.tools._shared import thaw_json
from alphaapollo.domains.robotics.tools.act import ACT_SPEC, ActRefusal, ActResponse, _GuardedMotion
from alphaapollo.domains.robotics.tools.motion_act import MotionIntentActTools, motion_act_spec
from alphaapollo.domains.robotics.tools.primitives import (
    _POS_COMMAND_CLIP,
    _POS_METERS_PER_UNIT,
    _ROT_COMMAND_CLIP,
    _ROT_RADIANS_PER_UNIT,
    _clip,
)
from alphaapollo.tool_execution.tools.base import ToolError
from alphaapollo.tool_execution.tools.registry import ToolCatalog


def policy_act_spec(spec, episode):
    spec = motion_act_spec(spec, episode)
    if spec.tool_id != "act":
        return spec
    declaration = read_motion_declaration(episode)
    parameters = thaw_json(spec.parameters)
    properties = parameters["properties"]
    if declaration.contract.profiles:
        properties["profile"] = {
            "type": "string",
            "enum": sorted(declaration.contract.profiles),
            "description": "Declared target increments/tolerances, not physical speed/Hz: "
            + "; ".join(
                f"{name}: translation<={p.translation_step_m}m, "
                f"rotation<={p.rotation_step_rad}rad, "
                f"arrival<={p.position_tolerance_m}m/{p.orientation_tolerance_rad}rad"
                for name, p in sorted(declaration.contract.profiles.items())
            ),
        }
    if declaration.contract.until_kinds:
        properties["until"] = {
            "type": "string",
            "enum": sorted(declaration.contract.until_kinds),
            "description": (
                "Final-waypoint stopping predicate; non-reached requires an explicit profile. "
                "Criterion satisfaction is not pose or task success."
            ),
        }
    if (
        "gripper_commands" in properties
        and "eef_pose" in declaration.contract.motion_domains
        and any(p.semantic_axes is not None for p in declaration.control_points.values())
    ):
        targets = ["previous"]
        if "eef_pose" in declaration.contract.homes or declaration.scoped_home_routes:
            targets.append("home")
        properties["recover"] = {
            "type": "string",
            "enum": targets,
            "description": (
                "Exclusive with waypoints/gripper overrides. Hold current validated raw commands. "
                "Previous requires a positive ACK from a non-recovery admission; "
                "home requires a backend-qualified route."
            )
            + " "
            + " ".join(
                dict.fromkeys(
                    route.semantics for route in declaration.scoped_home_routes if route.semantics
                )
            ),
        }
        parameters["required"] = [name for name in parameters["required"] if name != "waypoints"]
    return replace(
        spec,
        parameters=parameters,
        description=spec.description.replace(
            "Profiles, non-pose completion predicates, and recovery are not enabled by this slice.",
            "This explicit policy mode enables only backend-declared profiles, completion "
            "conditions and scoped recovery routes.",
        ),
    )


class _PolicyMotion(_GuardedMotion):
    def __init__(self, episode, owner):
        super().__init__(episode)
        self.owner = owner

    def _step(self, *args, **kwargs):
        self._native_before_step = self.episode.status().episode_steps_used
        self.owner._assert_stationary(self.owner._observed_step)
        return super()._step(*args, **kwargs)

    def _consume_steps(self, used, transition, *, limit):
        after = self.episode.status().episode_steps_used
        count = transition.simulator_steps_executed
        if type(count) is not int or count != 1 or after - self._native_before_step != count:
            self._action_in_flight = True
            raise ActRefusal("execution_uncertain")
        consumed = used + count
        self.owner._acknowledge(count, after)
        if consumed > limit:
            self.owner._invalidate_recovery()
            raise ActRefusal("native_step_grant_violation")
        return consumed

    def _servo_position(self, request, target, **options):
        index = self.owner._waypoint_index
        self.owner._waypoint_index += 1
        condition = (
            self.owner._condition
            if index == self.owner._waypoints - 1
            else UntilCondition("reached")
        )
        limits = self.owner._limits
        if limits is None:
            response = super()._servo_position(request, target, **options)
            out = json.loads(response.stdout)
            self.owner._decisions.append(
                {
                    "criterion_satisfied": out["reached"]
                    and out["stop_reason"] == "target_reached",
                    "stop_reason": out["stop_reason"],
                }
            )
            return response
        orientation = options["orientation"]
        target_point = np.asarray(target) + local_to_world(self.owner._tool_point, orientation)
        start = self._eef_pos()
        used = 0
        best = math.inf
        last_progress = 0
        while True:
            self.owner._guard()
            state_q = self._eef_quat()
            point = np.asarray(self._eef_pos()) + local_to_world(self.owner._tool_point, state_q)
            pe = float(np.linalg.norm(target_point - point))
            oe = float(np.linalg.norm(rotation_error(orientation, state_q)))
            status = self.episode.status()
            total = status.episode_steps_used - self._episode_steps_before
            evidence = None
            if condition.kind == "gripper_done":
                observation = self.episode.observe()
                try:
                    evidence = self.owner._declaration.completion_reader(
                        observation, status.episode_steps_used
                    )
                    if not isinstance(evidence, GripperCompletionEvidence):
                        evidence = None
                except Exception:
                    evidence = None
                self.owner._assert_stationary(status.episode_steps_used)
            decision = evaluate_until(
                condition,
                budget=self.owner._budget,
                native_steps=total,
                episode_step=status.episode_steps_used,
                now=self.owner.clock(),
                limits=limits,
                position_error_m=pe,
                orientation_error_rad=oe,
                command_acknowledged=bool(used) or not self._grip_change_required(request),
                backend_terminal=status.done,
                gripper_evidence=evidence,
            )
            if decision is not None:
                stop = decision.reason
                satisfied = decision.criterion_satisfied
                break
            normalized = max(
                pe / limits.position_tolerance_m, oe / limits.orientation_tolerance_rad
            )
            if normalized < best - 0.05:
                best, last_progress = normalized, total
            elif (
                (pe > limits.position_tolerance_m or oe > limits.orientation_tolerance_rad)
                and limits.stall_native_steps is not None
                and total - last_progress >= limits.stall_native_steps
            ):
                stop, satisfied = "stalled", False
                break
            if used >= options["max_steps"]:
                stop, satisfied = "step_limit", False
                break
            next_point = limits.next_position(
                tuple(float(v) for v in point), tuple(float(v) for v in target_point)
            )
            angular = limits.bounded_rotation(
                tuple(float(v) for v in rotation_error(orientation, state_q))
            )
            next_q = rotate_quaternion(state_q, angular)
            next_link = np.asarray(next_point) - local_to_world(self.owner._tool_point, next_q)
            # The existing qualified primitive's normalized OSC encoding is
            # reused only after its ordinary capability gate. Named absolute
            # controllers consume the same bounded pose target directly.
            current = self._eef_pos()
            rotation = rotation_error(next_q, state_q)
            command = (
                [
                    _clip(
                        float(next_link[i] - current[i]) / _POS_METERS_PER_UNIT, _POS_COMMAND_CLIP
                    )
                    for i in range(3)
                ]
                + [_clip(float(v) / _ROT_RADIANS_PER_UNIT, _ROT_COMMAND_CLIP) for v in rotation]
                + [options["grip"]]
            )
            transition = self._step(
                request.tool_id, command, position=next_link.tolist(), orientation=next_q
            )
            used = self._consume_steps(used, transition, limit=options["max_steps"])
        reached = pe <= limits.position_tolerance_m and oe <= limits.orientation_tolerance_rad
        self.owner._decisions.append({"criterion_satisfied": satisfied, "stop_reason": stop})
        return self._result(
            request,
            reached=reached,
            error=pe,
            simulator_steps_executed=used,
            stop_reason=stop,
            extra={
                "position_error_m": pe,
                "orientation_error_rad": oe,
                "initial_eef_pos": list(start),
                "profile": self.owner._profile,
                "criterion_satisfied": satisfied,
            },
        )


class MotionPolicyActTools(MotionIntentActTools):
    """Serial episode-owned policy consumer; no automatic retry or resynchronization."""

    def __init__(self, episode, **options):
        super().__init__(episode, **options)
        self.motion = _PolicyMotion(episode, self)
        self._states = {}
        self._generation = self._observed_step = None
        self._uncertain = False
        self._policy_deadline = None
        self._pending = None
        self._policy_closed = False
        self._policy_lock = threading.Lock()

    def _guard(self):
        if self._policy_closed:
            raise ActRefusal("episode_closed")
        super()._guard()
        if self._policy_deadline is not None and self.clock() >= self._policy_deadline:
            raise ActRefusal("timeout")

    def _binding(self, args):
        declared = self._declaration
        if self._snapshot.arms and args.get("arm") not in self._snapshot.arms:
            raise ActRefusal("unsupported_arm")
        names = (args["arm"],) if self._snapshot.arms else declared.contract.effector_ids
        if len(names) != 1:
            raise ActRefusal("unsupported_recovery_effectors")
        return RecoveryBinding(
            declared.episode_generation,
            declared.robot_identity,
            declared.geometry_identity,
            args["frame"],
            args["control_point"],
            names,
        )

    def _state(self, binding):
        key = (binding.frame, binding.control_point, binding.effector_ids)
        if key not in self._states:
            self._states[key] = RecoveryState(binding)
        if self._states[key].binding != binding:
            raise ActRefusal("stale_recovery_binding")
        return self._states[key]

    def _pose(self, args, binding):
        point = self._declaration.control_points.get(args["control_point"])
        if point is None or point.frame != args["frame"] or point.semantic_axes is None:
            raise ActRefusal("unsupported_control_point")
        state = (
            self._snapshot.arms.get(args.get("arm"))
            if self._snapshot.arms
            else self._snapshot.proprioception
        )
        if (
            state is None
            or state.end_effector_frame != point.frame
            or state.end_effector_position_m is None
            or state.end_effector_quaternion_xyzw is None
        ):
            raise ActRefusal("measured_pose_unavailable")
        q = state.end_effector_quaternion_xyzw
        xyz = np.asarray(state.end_effector_position_m) + local_to_world(
            point.tool_point_local_m, q
        )
        axes = point.semantic_axes
        return {
            binding.effector_ids[0]: PoseSnapshot(
                tuple(float(v) for v in xyz),
                ToolOrientation(
                    tuple(float(v) for v in local_to_world(axes.approach_local, q)),
                    tuple(float(v) for v in local_to_world(axes.lateral_local, q)),
                ),
            )
        }

    def _prepare(self, request, context):
        self._guard()
        self._snapshot = self.episode.observe()
        self._declaration = read_motion_declaration(self.episode)
        current = self.episode.status().episode_steps_used
        if self._generation != self._declaration.episode_generation:
            self._states.clear()
            self._uncertain = False
        elif (
            self._observed_step is not None
            and current != self._observed_step
            and not self._uncertain
        ):
            # Other admitted tools invalidated the old pre-tool bookmark.
            self._states.clear()
        self._generation = self._declaration.episode_generation
        self._observed_step = current
        if self._uncertain:
            raise ActRefusal("execution_uncertain")
        args = thaw_json(request.arguments)
        if "waypoints" not in args and "recover" not in args:
            raise ActRefusal("invalid_arguments")
        if "waypoints" in args and "recover" in args:
            raise ActRefusal("conflicting_recovery_arguments")
        self._profile = args.get("profile")
        self._limits = (
            resolve_profile(self._profile, contract=self._declaration.contract)
            if self._profile is not None
            else None
        )
        self._condition = admit_until(
            args.get("until", "reached"), contract=self._declaration.contract
        )
        if self._condition.kind != "reached" and self._limits is None:
            raise ActRefusal("profile_required")
        if (
            args.get("recover") == "home"
            and "eef_pose" not in self._declaration.contract.homes
            and not self._declaration.scoped_home_routes
        ):
            raise ActRefusal("unsupported_home")
        policy_spec = policy_act_spec(ACT_SPEC, self.episode)
        if "recover" in args and "recover" not in policy_spec.parameters["properties"]:
            raise ActRefusal("unsupported_recovery")
        if isinstance(ToolCatalog((policy_spec,)).resolve(request), ToolError):
            raise ActRefusal("invalid_arguments")
        if self._limits is not None:
            for key, limit in (
                ("tolerance_m", self._limits.position_tolerance_m),
                ("tolerance_rad", self._limits.orientation_tolerance_rad),
            ):
                args[key] = min(args.get(key, limit), limit)
            self._limits = replace(
                self._limits,
                position_tolerance_m=args["tolerance_m"],
                orientation_tolerance_rad=args["tolerance_rad"],
            )
        maximum = context.effective_max_steps(int(args["max_steps"]))
        if maximum is None or maximum <= 0:
            raise ActRefusal("step_limit")
        self._budget = MotionBudget(maximum, self._policy_deadline)
        self._recovery_target = args.pop("recover", None)
        self._verified_recovery_checks = frozenset()
        self._home_qualification_id = None
        self._home_semantics = None
        binding = self._binding(args)
        point = self._declaration.control_points.get(args["control_point"])
        if point is None or point.frame != args["frame"]:
            raise ActRefusal("unsupported_control_point")
        expected_point = (0, 0, 0)
        if args["control_point"] == "grasp_control_point":
            expected_point = read_grasp_geometry(
                self.episode, observation=self._snapshot
            ).tool_point_local_m
        if tuple(point.tool_point_local_m) != tuple(expected_point):
            raise ActRefusal("unsupported_control_point")
        can_bookmark = point is not None and point.semantic_axes is not None
        self._recovery = self._state(binding) if can_bookmark else None
        self._recovery_binding = binding
        self._recovery_poses = self._pose(args, binding) if can_bookmark else None
        if self._recovery_target is not None:
            if self._recovery is None:
                raise ActRefusal("unsupported_recovery")
            if "waypoints" in args or any(
                k in args
                for k in ("gripper_commands", "hold_gripper_closed", "other_grippers_closed")
            ):
                raise ActRefusal("conflicting_recovery_arguments")
            read = getattr(self.episode, "native_gripper_commands", None)
            known = read() if callable(read) else {}
            home = self._declaration.home_route(binding)
            recovery_contract = self._declaration.contract
            if self._recovery_target == "home" and home is not None:
                recovery_contract = replace(
                    recovery_contract,
                    homes={**recovery_contract.homes, binding.domain: home},
                )
            checks = frozenset()
            if (
                self._recovery_target == "home"
                and home is not None
                and self._declaration.recovery_check_reader is not None
            ):
                try:
                    evidence = self._declaration.recovery_check_reader(home, self._snapshot)
                except Exception as error:
                    raise ActRefusal("recovery_checks_unavailable") from error
                if not isinstance(evidence, RecoveryCheckEvidence) or (
                    evidence.qualification_id,
                    evidence.geometry_identity,
                    evidence.frame,
                    evidence.control_point,
                    evidence.native_step,
                ) != (
                    home.qualification_id,
                    binding.geometry_identity,
                    binding.frame,
                    binding.control_point,
                    current,
                ):
                    raise ActRefusal("recovery_checks_unavailable")
                if any(value is False for value in evidence.checks.values()):
                    raise ActRefusal("recovery_check_failed")
                checks = frozenset(name for name, value in evidence.checks.items() if value is True)
            plan = self._recovery.resolve(
                self._recovery_target,
                binding=binding,
                contract=recovery_contract,
                current_gripper_commands=known,
                budget=self._budget,
                verified_checks=checks,
                backend_terminal=self.episode.status().done,
            )
            self._verified_recovery_checks = plan.checked_requirements
            self._home_qualification_id = plan.qualification_id
            if self._recovery_target == "home" and home is not None:
                self._home_semantics = home.semantics
            args["waypoints"] = []
            for waypoint in plan.waypoints:
                pose = waypoint[binding.effector_ids[0]]
                q = self._declaration.orientation_converter(
                    pose.orientation.approach_frame, pose.orientation.lateral_frame
                )
                args["waypoints"].append(
                    {
                        "mode": "absolute",
                        "position_m": list(pose.position_m),
                        "quaternion_xyzw": list(q),
                    }
                )
            args["gripper_commands"] = {
                name: {"mode": "hold_command"} for name in plan.current_gripper_commands
            }
        for key in ("profile", "until"):
            args.pop(key, None)
        self._waypoints = len(args["waypoints"])
        if self._waypoints > 1 and "reached" not in self._declaration.contract.until_kinds:
            raise ActRefusal("unsupported_until")
        self._waypoint_index = 0
        return replace(request, arguments=args)

    def _admit(self, request, *, observation=None):
        try:
            resolved, point, grip = super()._admit(request, observation=self._snapshot)
        finally:
            self._assert_stationary(self._admission_step)
        self._tool_point = point
        if self._recovery is not None and not request.arguments.get("check_only", False):
            self._pending = self._recovery.begin(
                self._recovery_binding,
                self._recovery_poses,
                recovery=self._recovery_target is not None,
            )
        return resolved, point, grip

    def _acknowledge(self, count, after):
        if self._pending is not None:
            self._recovery.acknowledge(self._pending, native_steps_executed=count)
        self._observed_step = after

    def _invalidate_recovery(self):
        self._uncertain = True
        for state in self._states.values():
            state.clear_unknown()

    def _assert_stationary(self, expected_step):
        if self.episode.status().episode_steps_used != expected_step:
            self._invalidate_recovery()
            raise ActRefusal("unexpected_native_progress")

    @record_handler
    def execute(self, request, context):
        if not self._policy_lock.acquire(blocking=False):
            return ActResponse(
                request,
                {
                    "code": "motion_admission_in_progress",
                    "stop_reason": "motion_admission_in_progress",
                    "reached": None,
                    "criterion_satisfied": None,
                    "simulator_steps_executed": 0,
                },
                failed=True,
            )
        try:
            return self._execute_serial(request, context)
        finally:
            self._policy_lock.release()

    def _execute_serial(self, request, context):
        self._decisions = []
        self._pending = None
        before = None
        started = self.clock()
        timeout = context.effective_timeout_s()
        deadlines = [
            v
            for v in (self._episode_deadline, None if timeout is None else started + timeout)
            if v is not None
        ]
        self._policy_deadline = min(deadlines) if deadlines else None
        try:
            if self._uncertain:
                raise ActRefusal("execution_uncertain")
            before = self.episode.status().episode_steps_used
            self._admission_step = before
            try:
                prepared = self._prepare(request, context)
            finally:
                self._assert_stationary(before)
            # The policy public entry already owns the handler audit boundary.
            response = super()._execute(prepared, context)
            payload = deepcopy(response.public_receipt)
            uncertain = payload.get("progress_uncertain", False)
            if uncertain:
                self._invalidate_recovery()
                payload.update(reached=None, criterion_satisfied=None)
            elif payload.get("code") == "unexpected_native_progress":
                payload.update(reached=None, criterion_satisfied=None)
            elif self._decisions and "code" not in payload:
                payload["criterion_satisfied"] = self._decisions[-1]["criterion_satisfied"]
                if self._condition.kind == "reached" and payload.get("reached") is not True:
                    payload["criterion_satisfied"] = False
            elif payload.get("check_only"):
                payload["criterion_satisfied"] = None
            else:
                payload["criterion_satisfied"] = False
            payload["motion_policy"] = {
                "profile": self._profile,
                "until": self._condition.kind,
                "recover": self._recovery_target,
                "task_success": "unknown",
                "recovery_qualification_id": self._home_qualification_id,
                "recovery_semantics": self._home_semantics,
                "verified_recovery_checks": sorted(self._verified_recovery_checks),
            }
            failed = bool(response.exit_code)
            if "code" not in payload and not payload.get("check_only"):
                failed = payload.get("criterion_satisfied") is not True
            return ActResponse(request, payload, failed=failed)
        except Exception as error:
            code = (
                error.code
                if isinstance(error, (ActRefusal, MotionIntentError))
                else "runtime_error"
            )
            payload = {
                "code": code,
                "stop_reason": code,
                "reached": False,
                "criterion_satisfied": False,
            }
            try:
                after = self.episode.status().episode_steps_used
                if before is None or after < before:
                    raise ValueError("unavailable progress")
                payload.update(simulator_steps_executed=after - before, episode_steps_used=after)
            except Exception:
                payload.update(progress_uncertain=True, reached=None, criterion_satisfied=None)
            if code == "execution_uncertain":
                payload.update(progress_uncertain=True, reached=None, criterion_satisfied=None)
                payload.pop("simulator_steps_executed", None)
                payload.pop("episode_steps_used", None)
            elif code == "unexpected_native_progress":
                payload.update(reached=None, criterion_satisfied=None)
            return ActResponse(request, payload, failed=True)
        finally:
            if self._pending is not None:
                self._recovery.finish(self._pending)
            self._pending = None
            self._policy_deadline = None

    def resynchronize_recovery(self):
        """Trusted operator only; never a model tool or an automatic retry."""
        if not self._policy_lock.acquire(blocking=False):
            raise ActRefusal("motion_admission_in_progress")
        try:
            self._guard()
            self.episode.observe()
            declaration = read_motion_declaration(self.episode)
            status = self.episode.status()
            if status.done:
                raise ActRefusal("episode_terminal")
            self._states.clear()
            self._uncertain = False
            self._generation = declaration.episode_generation
            self._observed_step = status.episode_steps_used
        finally:
            self._policy_lock.release()

    def close(self):
        self._policy_closed = True
        for state in self._states.values():
            state.close()
        self._states.clear()
        super().close()
