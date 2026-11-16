"""Plan bounded grasps using public depth and backend-qualified robot geometry."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from uuid import uuid4

import numpy as np

from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.grasp_geometry import (
    GRASP_REQUIREMENTS,
    ParallelJawGraspGeometry,
    read_grasp_geometry,
)
from alphaapollo.domains.robotics.runtime.pose import local_to_world
from alphaapollo.domains.robotics.tools._shared import (
    ToolArgumentError,
    back_project_pixel,
    jaw_openings_m,
    object_schema,
    runtime_failure,
    thaw_json,
)
from alphaapollo.domains.robotics.tools.primitives import PrimitiveTools
from alphaapollo.tool_execution.tools.base import ToolError, ToolRequest, ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.registry import ToolCatalog

_PIXEL = object_schema(
    {k: {"type": "integer", "minimum": 0} for k in ("x", "y")}, required=("x", "y")
)
_REF = object_schema(
    {
        "camera": {"type": "string"},
        "pixel": _PIXEL,
        "episode_steps_used": {"type": "integer", "minimum": 0},
    },
    required=("camera", "pixel", "episode_steps_used"),
)
_SOURCE = "Backend-qualified calibrated parallel-jaw grasp tools"
_ARM = {"type": "string"}
GRASP_PLAN = ToolSpec(
    tool_id="grasp_plan",
    source=_SOURCE,
    description=(
        "Plan qualified gripper-control-point approaches from the calibrated RGB-D view. "
        "Pass a current target_ref and arm. Optionally mark two opposing object edges across "
        "the intended jaws. Returns metric poses and widths for geometric candidates. "
        "If geometry is rejected, inspect edge_check before remeasuring. "
        "Check reachability and clearance before execution. "
        "Without edges the nominal opening is a clearance allowance. One turn, no motion."
    ),
    parameters=object_schema(
        {
            "target_ref": _REF,
            "arm": _ARM,
            "edge_pixels": {"type": "array", "minItems": 2, "maxItems": 2, "items": _PIXEL},
            "rigid": {
                "type": "boolean",
                "description": "Enable empty-close checks only for rigid targets.",
            },
            "inset_m": {
                "type": "number",
                "minimum": 0,
                "maximum": 0.035,
                "description": "Pad depth below the visible surface, in metres (default zero).",
            },
        },
        required=("arm", "target_ref"),
    ),
)
EXECUTE_GRASP = ToolSpec(
    tool_id="execute_grasp",
    source=_SOURCE,
    description=(
        "Open, approach, descend, close and test-lift. Pass target (arm and current target_ref) "
        "to measure and plan internally, or a current candidate_id returned by grasp_plan. "
        "Returns each stage and measured jaw/depth evidence. A stationary measured rigid target "
        "with a qualified measured jaw separation can trigger one alternate approach. "
        "Execution completion is separate from grasp outcome. Closed jaws or contact do not "
        "prove held; absent public object-following evidence the result remains uncertain. "
        "One turn; max_steps bounds both attempts together (default 180). Other arms hold pose."
    ),
    parameters=object_schema(
        {
            "candidate_id": {"type": "string"},
            "target": GRASP_PLAN.parameters,
            "other_gripper_closed": {
                "type": "boolean",
                "description": "Legacy command for exactly one non-selected arm.",
            },
            "other_grippers_closed": {
                "type": "object",
                "additionalProperties": True,
                "description": "Commands for every non-selected arm; empty for a single arm.",
            },
            "retry_empty": {
                "type": "boolean",
                "description": "Retry once on empty-close evidence (default true).",
            },
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 400},
        },
        required=(),
    ),
)
GRASP_SPECS = (GRASP_PLAN, EXECUTE_GRASP)
# Grants that need simulator metric depth. They form an ablation outside the
# compliant RGB-only main setting and select the grounded primitive contract.
GROUNDED_TOOL_IDS = frozenset({"back_project", "grasp_plan", "execute_grasp"})
_CATALOG = ToolCatalog(GRASP_SPECS)


def grasp_spec(spec: ToolSpec, geometry: ParallelJawGraspGeometry) -> ToolSpec:
    """Narrow the model and Environment catalog after reset.

    Two-arm catalogs publish the required scalar other-arm command. Larger
    robots publish the required named map; single-arm execution needs neither.
    The underlying handler retains both existing input forms, while the public
    catalog exposes one unambiguous form for the qualified robot.
    """
    parameters = thaw_json(spec.parameters)
    target = parameters if spec.tool_id == "grasp_plan" else parameters["properties"]["target"]
    target["properties"]["arm"]["enum"] = list(geometry.arm_names)
    target["properties"]["target_ref"]["properties"]["camera"]["enum"] = [geometry.camera]
    if spec.tool_id == "execute_grasp":
        arm_count = len(geometry.arm_names)
        if arm_count == 2:
            parameters["properties"]["other_gripper_closed"]["description"] = (
                "Required explicit command for the one non-selected arm. "
                "False commands its gripper open; true commands it closed."
            )
            parameters["properties"].pop("other_grippers_closed")
            parameters.setdefault("required", []).append("other_gripper_closed")
            override = "other_gripper_closed for the one non-selected arm"
        else:
            parameters["properties"].pop("other_gripper_closed", None)
            parameters["properties"]["other_grippers_closed"] = object_schema(
                {arm: {"type": "boolean"} for arm in geometry.arm_names} if arm_count > 1 else {},
                required=(),
            )
            if arm_count > 1:
                parameters.setdefault("required", []).append("other_grippers_closed")
            override = "other_grippers_closed for every non-selected arm"
        if arm_count > 1:
            return replace(
                spec,
                parameters=parameters,
                description=spec.description + f" Specify {override}; false is a valid command.",
            )
    return replace(spec, parameters=parameters)


@dataclass
class Plan:
    arm: str
    step: int
    timestamp: str
    samples: list
    rigid: bool
    candidates: list
    geometry: ParallelJawGraspGeometry


def _selection_failure(code: str, detail: str) -> dict:
    # All selection checks precede the first motion command.
    return {"selection_error": code, "error": detail, "simulator_steps_executed": 0}


class GraspTools:
    action_requirements = GRASP_REQUIREMENTS

    def __init__(self, episode, *, cancelled: Callable[[], bool] | None = None):
        self.episode = episode
        self.cancelled = cancelled or (lambda: False)
        self.motion = PrimitiveTools(episode, grounded=True)
        self.motion.cancelled = self.cancelled
        self.plan = None

    def close(self):
        self.plan = None

    def _sample(self, pixel, geometry):
        if self.cancelled():
            raise InterruptedError("grasp cancelled before reading evidence")
        return back_project_pixel(self.episode, geometry.camera, pixel)

    def _plan(self, args, geometry):
        self.plan = None
        ref = args["target_ref"]
        if args["arm"] not in geometry.arm_names or ref["camera"] != geometry.camera:
            raise ToolArgumentError("target must use a qualified arm and calibrated camera")
        step = self.episode.status().episode_steps_used
        if ref["episode_steps_used"] != step:
            raise ToolArgumentError("target_ref must come from the current step")
        pixels = [ref["pixel"], *args.get("edge_pixels", [])]
        samples = [self._sample(pixel, geometry) for pixel in pixels]
        point = samples[0]
        if any(
            (p.steps_used, p.observation_timestamp) != (step, point.observation_timestamp)
            for p in samples
        ):
            raise ToolArgumentError("observation changed during grasp planning")
        xyz = np.array(point.world_xyz)
        up = np.asarray(geometry.up_world)
        preferred_forward = np.asarray(geometry.preferred_forward_world)
        jaw = np.cross(preferred_forward, up)
        span = None
        if len(samples) == 3:
            left, right = (np.asarray(p.world_xyz) for p in samples[1:])
            delta = right - left
            span = float(np.linalg.norm(delta))
            midpoint_distance = float(np.linalg.norm((left + right) / 2 - xyz))
            low, high = geometry.span_limits_m
            if not low <= span <= high:
                edge_check = f"opposing_edges_must_span_{low * 1000:g}_to_{high * 1000:g}_mm"
            elif abs(np.dot(delta, up)) > math.sin(math.radians(geometry.max_edge_tilt_deg)) * span:
                edge_check = f"edge_inclination_exceeds_{geometry.max_edge_tilt_deg:g}_deg"
            elif midpoint_distance > 0.5 * span:
                edge_check = "target_far_from_edge_midpoint"
            else:
                edge_check = None
            if edge_check:
                return {
                    "candidates": [],
                    "stop_reason": "edge_geometry_outside_grasp_range",
                    "edge_check": edge_check,
                    "measured_span_m": span,
                    "target_to_edge_midpoint_m": midpoint_distance,
                }
            jaw = delta / span
        # Prefer the backend-qualified forward direction without changing the measured jaw tilt.
        forward = np.cross(up, jaw)
        forward /= np.linalg.norm(forward)
        if np.dot(forward, preferred_forward) < 0:
            forward = -forward
            jaw = -jaw
        # Project downward into the plane normal to the measured jaw direction.
        # On an inclined board both pads must follow the tilt.
        downward = np.cross(forward, jaw)
        xyz -= up * args.get("inset_m", 0.0)
        candidates = []
        token = uuid4().hex[:16]
        for i, angle in enumerate(geometry.approach_angles_deg):
            theta = math.radians(angle)
            approach = forward * math.cos(theta) + downward * math.sin(theta)
            lateral = -jaw
            q = geometry.orientation(approach.tolist(), lateral.tolist())
            candidates.append(
                {
                    "candidate_id": f"{token}-{i}",
                    "pregrasp_position_m": (xyz + up * geometry.pregrasp_clearance_m).tolist(),
                    "grasp_position_m": xyz.tolist(),
                    "quaternion_xyzw": q,
                    "jaw_width_m": min(
                        geometry.planning_opening_m, span + geometry.opening_clearance_m
                    )
                    if span is not None
                    else geometry.planning_opening_m,
                }
            )
        self.plan = Plan(
            args["arm"],
            step,
            point.observation_timestamp,
            samples,
            args.get("rigid", False),
            candidates,
            geometry,
        )
        return {
            "candidates": candidates,
            "arm": args["arm"],
            "frame": "environment_origin",
            "pose_point": "grasp_control_point",
            "tool_point_local_m": list(geometry.tool_point_local_m),
            "measured_span_m": span,
            "stop_reason": "planned",
        }

    @record_handler
    def execute(self, request, context):
        try:
            deadline = (
                time.monotonic() + context.timeout_s if context.timeout_s is not None else None
            )
            invalid = _CATALOG.resolve(request)
            if isinstance(invalid, ToolError):
                raise ToolArgumentError(invalid.message)
            if self.episode.status().done:
                raise ToolArgumentError("episode is terminal")
            geometry = read_grasp_geometry(self.episode)
            if request.tool_id == GRASP_PLAN.tool_id:
                payload = self._plan(request.arguments, geometry)
            else:
                payload = self._execute(request, context, geometry, deadline)
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(payload),
                exit_code=int(
                    "selection_error" in payload
                    or payload.get("stop_reason")
                    in {"stage_failed", "execution_uncertain", "status_read_failed"}
                ),
            )
        except Exception as exc:
            return runtime_failure(request, exc)

    def _execute(self, request, context, geometry, deadline):
        args = request.arguments
        if ("candidate_id" in args) == ("target" in args):
            return _selection_failure(
                "ambiguous_target" if "target" in args else "missing_target",
                "provide exactly one of candidate_id or target",
            )
        if "target" in args:
            planned = self._plan(args["target"], geometry)
            if not planned["candidates"]:
                return {**planned, "attempts": 0, "stages": [], "simulator_steps_executed": 0}
            candidate_id = planned["candidates"][0]["candidate_id"]
        else:
            candidate_id = args["candidate_id"]
        plan = self.plan
        if plan is None or plan.step != self.episode.status().episode_steps_used:
            return _selection_failure(
                "stale_candidate", "plan missing or stale; measure and plan again"
            )
        if plan.geometry != geometry:
            return _selection_failure(
                "stale_candidate", "grasp geometry changed; measure and plan again"
            )
        if self.episode.observe().observation_timestamp != plan.timestamp:
            return _selection_failure("stale_candidate", "plan belongs to a different observation")
        candidate = next((c for c in plan.candidates if c["candidate_id"] == candidate_id), None)
        if candidate is None:
            return _selection_failure("unknown_candidate", "unknown candidate_id")
        other_names = set(self.episode.observe().arms) - {plan.arm}
        holds = args.get("other_grippers_closed", {})
        if "other_gripper_closed" in args:
            if len(other_names) != 1 or "other_grippers_closed" in args:
                raise ToolArgumentError("use one gripper override form for the opposite arm")
            holds = dict.fromkeys(other_names, args["other_gripper_closed"])
        if set(holds) != other_names or any(type(v) is not bool for v in holds.values()):
            raise ToolArgumentError("specify gripper commands for every non-selected arm")
        alternatives = [candidate, *[c for c in plan.candidates if c is not candidate]]
        cap = context.effective_max_steps(int(args.get("max_steps", 180)))
        stages = []
        outcome = "retention_unverified"
        used = 0
        attempts = 0
        for attempt, c in enumerate(alternatives, 1):
            pose = dict(
                tool_point_local_m=list(geometry.tool_point_local_m),
                quaternion_xyzw=c["quaternion_xyzw"],
                tolerance_m=geometry.position_tolerance_m,
            )
            for stage in ("open", "approach", "descend", "close", "test_lift"):
                time_left = None if deadline is None else deadline - time.monotonic()
                if self.cancelled() or used >= cap or (time_left is not None and time_left <= 0):
                    outcome = (
                        "cancelled"
                        if self.cancelled()
                        else ("step_limit" if used >= cap else "timeout")
                    )
                    break
                params = {"arm": plan.arm, "other_grippers_closed": holds}
                if stage in ("open", "close"):
                    tool = "set_gripper"
                    params.update(open=stage == "open", steps=geometry.gripper_steps)
                else:
                    tool = "move_to"
                    xyz = c["pregrasp_position_m"] if stage == "approach" else c["grasp_position_m"]
                    xyz = list(xyz)
                    if stage == "test_lift":
                        xyz = (
                            np.asarray(xyz) + np.asarray(geometry.up_world) * geometry.test_lift_m
                        ).tolist()
                    params.update(
                        pose,
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                        hold_gripper_closed=stage == "test_lift",
                        max_steps=min(cap - used, 200),
                    )
                sub = ToolRequest(
                    call_id=f"{request.call_id}-{attempt}-{stage}", tool_id=tool, arguments=params
                )
                before = self._measured_state(plan, plan.step + used)
                if self.cancelled():
                    outcome = "cancelled"
                    break
                time_left = None if deadline is None else deadline - time.monotonic()
                if time_left is not None and time_left <= 0:
                    outcome = "timeout"
                    break
                stage_context = replace(context, max_steps=cap - used, timeout_s=time_left)
                dispatched = False

                def on_first_dispatch(attempt_number=attempt):
                    nonlocal attempts, dispatched
                    # A lost acknowledgement cannot make a dispatched candidate reusable.
                    self.plan = None
                    attempts = attempt_number
                    dispatched = True

                response = self.motion.execute(
                    sub, stage_context, deadline=deadline, on_first_dispatch=on_first_dispatch
                )
                receipt = json.loads(response.stdout)
                if not dispatched and deadline is not None and time.monotonic() >= deadline:
                    outcome = "timeout"
                    break
                uncertain = bool(receipt.get("progress_uncertain"))
                used += receipt.get("simulator_steps_executed", 0)
                stages.append(
                    {
                        "attempt": attempt,
                        "stage": stage,
                        "requested_gripper_closed": stage in {"close", "test_lift"},
                        "measured_before": before,
                        "measured_after": {}
                        if uncertain
                        else self._measured_state(plan, plan.step + used),
                        **{
                            k: receipt[k]
                            for k in (
                                "stop_reason",
                                "reached",
                                "simulator_steps_executed",
                                "position_error_m",
                                "jaw_opening_m",
                                "commanded_grippers",
                                "measured_jaw_openings_m",
                                "error",
                            )
                            if k in receipt
                        },
                    }
                )
                if stage == "test_lift":
                    start = before.get("tool_point_position_m")
                    end = stages[-1]["measured_after"].get("tool_point_position_m")
                    stages[-1]["requested_lift_m"] = geometry.test_lift_m
                    stages[-1]["measured_lift_m"] = (
                        float(np.dot(np.asarray(end) - np.asarray(start), geometry.up_world))
                        if start is not None and end is not None
                        else None
                    )
                    measured = stages[-1]["measured_lift_m"]
                    stages[-1]["verification_lift_satisfied"] = (
                        measured is not None
                        and measured >= geometry.test_lift_m - geometry.position_tolerance_m
                    )
                if uncertain:
                    return {
                        "execution_status": "uncertain",
                        "grasp_outcome": self._outcome("execution_uncertain"),
                        "stages": stages,
                        "attempts": attempts,
                        "arm": plan.arm,
                        "error": "motion acknowledgement lost during " + stage,
                        "progress_uncertain": True,
                        "stop_reason": "execution_uncertain",
                    }
                if response.exit_code:
                    outcome = "cancelled" if self.cancelled() else "stage_failed"
                    break
                try:
                    done = self.episode.status().done
                except Exception:  # noqa: BLE001 - this stage already acknowledged its motion
                    outcome = "status_read_failed"
                    break
                if done or not receipt.get("reached"):
                    outcome = "cancelled" if self.cancelled() else receipt["stop_reason"]
                    break
            else:
                if self.cancelled() or (deadline is not None and time.monotonic() >= deadline):
                    outcome = "cancelled" if self.cancelled() else "timeout"
                    break
                outcome = self._lift_evidence(plan, stages[-1], deadline=deadline)
                stages[-1]["grasp_evidence"] = outcome
                if outcome == "empty_close" and attempt == 1 and args.get("retry_empty", True):
                    continue
            break
        payload = {
            "arm": plan.arm,
            "stages": stages,
            "stop_reason": outcome,
            "attempts": attempts,
            "execution_status": "completed"
            if outcome in {"empty_close", "retention_unverified"}
            else "interrupted",
            "grasp_outcome": self._outcome(outcome),
        }
        if outcome == "stage_failed":
            payload["error"] = str(receipt.get("error", f"{stage} failed"))
        payload.update(simulator_steps_executed=used, episode_steps_used=plan.step + used)
        return payload

    @staticmethod
    def _outcome(reason):
        return {
            "state": "empty" if reason == "empty_close" else "uncertain",
            "evidence": "rigid_source_stationary_with_closed_metric_jaw"
            if reason == "empty_close"
            else reason,
            "held_evidence_available": False,
            "closure_obstructed": None,
        }

    def _measured_state(self, plan, confirmed_step):
        try:
            return self._read_measured_state(plan, confirmed_step)
        except Exception:  # noqa: BLE001 - optional stage telemetry
            # An optional observation failure does not undo an acknowledged action.
            return {}

    def _read_measured_state(self, plan, confirmed_step):
        observation = self.episode.observe()
        arm = observation.arms[plan.arm]
        result = {
            "episode_steps_used": confirmed_step,
            "observation_timestamp": observation.observation_timestamp,
            "jaw_opening_m": self._metric_gap(plan.arm),
        }
        position = getattr(arm, "end_effector_position_m", None)
        orientation = getattr(arm, "end_effector_quaternion_xyzw", None)
        if position is not None and orientation is not None:
            measured = np.asarray(position) + local_to_world(
                plan.geometry.tool_point_local_m, orientation
            )
            if measured.shape == (3,) and np.isfinite(measured).all():
                result["tool_point_position_m"] = measured.tolist()
        return result

    def _metric_gap(self, arm):
        try:
            gap = jaw_openings_m(self.episode).get(arm)
        except (ValueError, RuntimeError, AttributeError):
            return None
        return gap if type(gap) in (int, float) and math.isfinite(gap) and gap >= 0 else None

    def _lift_evidence(self, plan, receipt, *, deadline=None):
        # Thin material can be retained at an apparently closed jaw. Check only
        # a rigid, measured span and require three stationary calibrated-camera samples.
        if not receipt["verification_lift_satisfied"]:
            return "retention_unverified"
        gap = self._metric_gap(plan.arm)
        if gap is None:
            return "retention_unverified"
        receipt["jaw_opening_m"] = gap
        if not plan.rigid or len(plan.samples) != 3 or gap > plan.geometry.empty_jaw_gap_m:
            return "retention_unverified"
        try:
            drift = []
            step = self.episode.status().episode_steps_used
            timestamp = self.episode.observe().observation_timestamp
            for old in plan.samples:
                if self.cancelled():
                    return "cancelled"
                if deadline is not None and time.monotonic() >= deadline:
                    return "timeout"
                point = self._sample({"x": old.pixel_x, "y": old.pixel_y}, plan.geometry)
                if (point.steps_used, point.observation_timestamp) != (step, timestamp):
                    return "retention_unverified"
                drift.append(math.dist(old.world_xyz, point.world_xyz))
        except InterruptedError:
            return "cancelled"
        except Exception:  # noqa: BLE001 - optional evidence after acknowledged motion
            return "retention_unverified"
        receipt["source_surface_displacement_m"] = drift
        width = math.dist(plan.samples[1].world_xyz, plan.samples[2].world_xyz)
        return (
            "empty_close"
            if (
                width >= plan.geometry.empty_min_width_m
                and max(drift) < plan.geometry.stationary_tolerance_m
            )
            else "retention_unverified"
        )
