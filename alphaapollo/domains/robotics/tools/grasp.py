"""Plan and execute bounded RoboDojo X5 grasps from public fixed-camera depth."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from uuid import uuid4

import numpy as np

from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.pose import x5_orientation
from alphaapollo.domains.robotics.tools._shared import (
    ToolArgumentError,
    jaw_openings_m,
    object_schema,
    runtime_failure,
)
from alphaapollo.domains.robotics.tools.primitives import NAMED_ARM_REQUIREMENTS, PrimitiveTools
from alphaapollo.tool_execution.tools.base import ToolError, ToolRequest, ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.registry import ToolCatalog

_PIXEL = object_schema(
    {k: {"type": "integer", "minimum": 0} for k in ("x", "y")}, required=("x", "y")
)
_REF = object_schema(
    {
        "camera": {"type": "string", "enum": ["fixed_camera"]},
        "pixel": _PIXEL,
        "episode_steps_used": {"type": "integer", "minimum": 0},
    },
    required=("camera", "pixel", "episode_steps_used"),
)
_SOURCE = "RoboDojo calibrated X5 grasp tools"
_ARM = {"type": "string", "enum": ["left", "right"]}
GRASP_PLAN = ToolSpec(
    tool_id="grasp_plan",
    source=_SOURCE,
    description=(
        "Plan two X5 pad-centre approaches to a visible surface from the fixed RGB-D view. "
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
        "Open, approach, descend, close and test-lift 5 cm. Pass either a current candidate_id "
        "or target with the same arguments as grasp_plan to measure and use the first candidate. "
        "Returns each stage and measured jaw/depth evidence. A stationary measured rigid target "
        "with measured pad separation at most 3 mm can trigger one alternate approach. "
        "Inspect retention after lift. "
        "One turn; max_steps bounds both attempts together (default 180). Other arm holds pose."
    ),
    parameters=object_schema(
        {
            "candidate_id": {"type": "string"},
            "target": GRASP_PLAN.parameters,
            "other_gripper_closed": {
                "type": "boolean",
                "description": "Explicit command for the non-selected arm.",
            },
            "retry_empty": {
                "type": "boolean",
                "description": "Retry once on empty-close evidence (default true).",
            },
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 400},
        },
        required=("other_gripper_closed",),
    ),
)
GRASP_SPECS = (GRASP_PLAN, EXECUTE_GRASP)
_CATALOG = ToolCatalog(GRASP_SPECS)
_PAD = [0.1493, 0, -0.00085]


@dataclass
class Plan:
    arm: str
    step: int
    timestamp: str
    samples: list
    rigid: bool
    candidates: list


class GraspTools:
    action_requirements = NAMED_ARM_REQUIREMENTS

    def __init__(self, episode):
        self.episode = episode
        self.motion = PrimitiveTools(episode)
        self.plan = None

    def close(self):
        self.plan = None

    def _sample(self, pixel):
        return self.episode.back_project(
            camera="fixed_camera", pixel_x=pixel["x"], pixel_y=pixel["y"]
        )

    def _plan(self, args):
        self.plan = None
        ref = args["target_ref"]
        step = self.episode.status().episode_steps_used
        if ref["episode_steps_used"] != step:
            raise ToolArgumentError("target_ref must come from the current step")
        point = self._sample(ref["pixel"])
        samples = [point, *[self._sample(p) for p in args.get("edge_pixels", [])]]
        if any(
            (p.steps_used, p.observation_timestamp) != (step, point.observation_timestamp)
            for p in samples
        ):
            raise ToolArgumentError("observation changed during grasp planning")
        xyz = np.array(point.world_xyz)
        jaw = np.array([1.0, 0.0, 0.0])
        span = None
        if len(samples) == 3:
            left, right = (np.asarray(p.world_xyz) for p in samples[1:])
            delta = right - left
            span = float(np.linalg.norm(delta))
            midpoint_distance = float(np.linalg.norm((left + right) / 2 - xyz))
            if not 0.004 <= span <= 0.076:
                edge_check = "opposing_edges_must_span_4_to_76_mm"
            elif abs(delta[2]) > math.sin(math.radians(45)) * span:
                edge_check = "edge_inclination_exceeds_45_deg"
            elif midpoint_distance > 0.5 * span:
                edge_check = "target_far_from_edge_midpoint"
            else:
                edge_check = None
            if edge_check:
                return {
                    "candidates": [],
                    "stop_reason": "edge_geometry_outside_x5_grasp_range",
                    "edge_check": edge_check,
                    "measured_span_m": span,
                    "target_to_edge_midpoint_m": midpoint_distance,
                }
            jaw = delta / span
        # Choose the sign closest to the initial forward X5 approach (+scene Y).
        forward = np.cross([0.0, 0.0, 1.0], jaw)
        forward /= np.linalg.norm(forward)
        if forward[1] < 0:
            forward = -forward
            jaw = -jaw
        # Project downward into the plane normal to the measured jaw direction.
        # On an inclined board both pads must follow the tilt.
        downward = np.cross(forward, jaw)
        xyz[2] -= args.get("inset_m", 0.0)
        candidates = []
        token = uuid4().hex[:16]
        for i, angle in enumerate((55, 80)):
            theta = math.radians(angle)
            approach = forward * math.cos(theta) + downward * math.sin(theta)
            lateral = -jaw
            q = x5_orientation(approach, lateral)
            candidates.append(
                {
                    "candidate_id": f"{token}-{i}",
                    "pregrasp_position_m": (xyz + [0, 0, 0.065]).tolist(),
                    "grasp_position_m": xyz.tolist(),
                    "quaternion_xyzw": q,
                    "jaw_width_m": min(0.08, span + 0.008) if span is not None else 0.08,
                }
            )
        self.plan = Plan(
            args["arm"],
            step,
            point.observation_timestamp,
            samples,
            args.get("rigid", False),
            candidates,
        )
        return {
            "candidates": candidates,
            "arm": args["arm"],
            "frame": "environment_origin",
            "pose_point": "finger_pad_centre",
            "measured_span_m": span,
            "stop_reason": "planned",
        }

    @record_handler
    def execute(self, request, context):
        try:
            invalid = _CATALOG.resolve(request)
            if isinstance(invalid, ToolError):
                raise ToolArgumentError(invalid.message)
            if self.episode.status().done:
                raise ToolArgumentError("episode is terminal")
            if request.tool_id == GRASP_PLAN.tool_id:
                payload = self._plan(request.arguments)
            else:
                payload = self._execute(request, context)
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(payload),
                exit_code=int(
                    payload.get("stop_reason") in {"stage_failed", "execution_uncertain"}
                ),
            )
        except Exception as exc:
            return runtime_failure(request, exc)

    def _execute(self, request, context):
        args = request.arguments
        deadline = time.monotonic() + context.timeout_s if context.timeout_s is not None else None
        if ("candidate_id" in args) == ("target" in args):
            raise ToolArgumentError("provide exactly one of candidate_id or target")
        if "target" in args:
            planned = self._plan(args["target"])
            if not planned["candidates"]:
                return {**planned, "attempts": 0, "stages": [], "simulator_steps_executed": 0}
            candidate_id = planned["candidates"][0]["candidate_id"]
        else:
            candidate_id = args["candidate_id"]
        plan = self.plan
        if plan is None or plan.step != self.episode.status().episode_steps_used:
            raise ToolArgumentError("plan missing or stale; measure and plan again")
        if self.episode.observe().observation_timestamp != plan.timestamp:
            raise ToolArgumentError("plan belongs to a different observation")
        candidate = next((c for c in plan.candidates if c["candidate_id"] == candidate_id), None)
        if candidate is None:
            raise ToolArgumentError("unknown candidate_id")
        self.plan = None  # Consume before any motion, including a partially executed attempt.
        alternatives = [candidate, *[c for c in plan.candidates if c is not candidate]]
        cap = context.effective_max_steps(args.get("max_steps", 180))
        stages = []
        outcome = "retention_unverified"
        used = 0
        for attempt, c in enumerate(alternatives, 1):
            pose = dict(
                tool_point_local_m=_PAD, quaternion_xyzw=c["quaternion_xyzw"], tolerance_m=0.008
            )
            for stage in ("open", "approach", "descend", "close", "test_lift"):
                time_left = None if deadline is None else deadline - time.monotonic()
                if used >= cap or (time_left is not None and time_left <= 0):
                    outcome = "step_limit" if used >= cap else "timeout"
                    break
                params = {"arm": plan.arm, "other_gripper_closed": args["other_gripper_closed"]}
                if stage in ("open", "close"):
                    tool = "set_gripper"
                    params.update(open=stage == "open", steps=12)
                else:
                    tool = "move_to"
                    xyz = c["pregrasp_position_m"] if stage == "approach" else c["grasp_position_m"]
                    xyz = list(xyz)
                    if stage == "test_lift":
                        xyz[2] += 0.05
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
                response = self.motion.execute(
                    sub, replace(context, max_steps=cap - used, timeout_s=time_left)
                )
                receipt = json.loads(response.stdout)
                uncertain = bool(receipt.get("progress_uncertain"))
                used += receipt.get("simulator_steps_executed", 0)
                stages.append(
                    {
                        "attempt": attempt,
                        "stage": stage,
                        **{
                            k: receipt[k]
                            for k in (
                                "stop_reason",
                                "reached",
                                "simulator_steps_executed",
                                "position_error_m",
                                "error",
                            )
                            if k in receipt
                        },
                    }
                )
                if uncertain:
                    return {
                        "stages": stages,
                        "attempts": attempt,
                        "arm": plan.arm,
                        "error": "motion acknowledgement lost during " + stage,
                        "progress_uncertain": True,
                        "stop_reason": "execution_uncertain",
                    }
                if response.exit_code or self.episode.status().done or not receipt.get("reached"):
                    outcome = "stage_failed" if response.exit_code else receipt["stop_reason"]
                    break
            else:
                outcome = self._lift_evidence(plan, stages[-1])
                stages[-1]["grasp_evidence"] = outcome
                if outcome == "empty_close" and attempt == 1 and args.get("retry_empty", True):
                    continue
            break
        payload = {"arm": plan.arm, "stages": stages, "stop_reason": outcome, "attempts": attempt}
        if outcome == "stage_failed":
            payload["error"] = str(receipt.get("error", f"{stage} failed"))
        payload.update(simulator_steps_executed=used, episode_steps_used=plan.step + used)
        return payload

    def _lift_evidence(self, plan, receipt):
        # Thin material can be retained at an apparently closed jaw. Check only
        # a rigid, measured span and require three stationary fixed-camera samples.
        gap = jaw_openings_m(self.episode).get(plan.arm)
        if gap is None:
            return "retention_unverified"
        receipt["jaw_opening_m"] = gap
        if not plan.rigid or len(plan.samples) != 3 or gap > 0.003:
            return "retention_unverified"
        try:
            drift = [
                math.dist(
                    old.world_xyz, self._sample({"x": old.pixel_x, "y": old.pixel_y}).world_xyz
                )
                for old in plan.samples
            ]
        except (ValueError, RuntimeError):
            return "retention_unverified"
        receipt["source_surface_displacement_m"] = drift
        width = math.dist(plan.samples[1].world_xyz, plan.samples[2].world_xyz)
        return "empty_close" if width >= 0.012 and max(drift) < 0.003 else "retention_unverified"
