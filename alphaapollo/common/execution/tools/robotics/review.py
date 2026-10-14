"""Episode-scoped VLA proposals reviewed before one bounded execution or correction.

Request parsing and action planning are separate from prediction and execution.
One owner keeps proposal consumption, uncertain progress and feedback in the same lifecycle.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from alphaapollo.common.execution.robotics import RobotAction, RobotEpisode, is_robot_episode
from alphaapollo.common.execution.robotics.body import BODY_COMMAND_FIELDS, body_command
from alphaapollo.common.execution.robotics.evidence import (
    actions_from_occurrence,
    current_execution_parent,
    occurrence,
    record_handler,
)
from alphaapollo.common.execution.robotics.pose import quaternion, rotation_error, vector
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.robotics._shared import (
    ToolArgumentError,
    json_mapping,
    object_schema,
    public_observation_payload,
    runtime_failure,
)
from alphaapollo.common.execution.tools.robotics.control_body import CONTROL_BODY_SPEC
from alphaapollo.common.execution.tools.robotics.vla import VLAProvider, VLARequest

_EXECUTION_STATUSES = ("not_started", "progressing", "failed", "uncertain", "recovered")
_INTENT_STATUSES = ("aligned", "misaligned", "uncertain")
_ASSESSMENT_TEXT = (
    "current_subgoal",
    "execution_evidence",
    "expected_next_intent",
    "predicted_next_intent",
    "intent_evidence",
)


def reviewed_control_specs(*, body_control: bool = False) -> tuple[ToolSpec, ...]:
    """Publish only granted corrections under one propose/review/execute contract."""
    text = {"type": "string"}
    progress = object_schema(
        {
            "verified_completed": {"type": "array", "items": text},
            "currently_attempting": text,
            "remaining": {"type": "array", "items": text},
        },
        required=("verified_completed", "currently_attempting", "remaining"),
    )
    assessment = object_schema(
        {
            "task_progress": progress,
            **{key: text for key in _ASSESSMENT_TEXT},
            "execution_status": {"type": "string", "enum": list(_EXECUTION_STATUSES)},
            "intent_status": {"type": "string", "enum": list(_INTENT_STATUSES)},
        },
        required=("task_progress", *_ASSESSMENT_TEXT, "execution_status", "intent_status"),
    )
    common = {
        "episode_steps_used": {"type": "integer", "minimum": 0},
        "proposal_id": text,
        "reason": text,
        "assessment": assessment,
    }
    execute = object_schema(
        {
            **common,
            "operation": {"enum": ["propose", "execute"], "type": "string"},
            "steps": {"type": "integer", "minimum": 1, "maximum": 15},
        },
        required=("operation", "episode_steps_used"),
    )

    def array(size: int) -> dict[str, Any]:
        return {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}

    arm = {**common, "steps": {"type": "integer", "minimum": 1, "maximum": 5}}
    arm_schema = object_schema(
        {
            **arm,
            "mode": {"enum": ["eef", "edit"], "type": "string"},
            "position": array(3),
            "quaternion_xyzw": array(4),
            "gripper_closed": {"type": "boolean"},
            "delta_position": array(3),
            "delta_rotation_vector": array(3),
            "gripper": {"type": "string", "enum": ["keep", "open", "closed"]},
        },
        required=(*arm, "mode"),
    )
    specs = (
        ToolSpec(
            tool_id="vla_act",
            source="AlphaApollo reviewed VLA control",
            description="Propose the full VLA chunk using the unchanged original instruction, "
            "without moving. Then execute 1–15 steps of that exact reviewed proposal. "
            "propose accepts only operation/episode_steps_used. execute additionally requires "
            "proposal_id/steps/assessment/reason. Every execution or correction needs a fresh "
            "proposal; inspect its limitations.",
            parameters=execute,
        ),
        ToolSpec(
            tool_id="control_arm",
            source="AlphaApollo reviewed VLA control",
            description="Consume a fresh VLA proposal for 1–5 correction steps, only after "
            "observed execution failure or misaligned next intent. eef uses absolute world "
            "XYZ/xyzw; edit offsets each proposed controller target in the world frame. "
            "eef requires position/quaternion_xyzw/gripper_closed; edit requires "
            "delta_position/delta_rotation_vector/gripper. Do not include the other mode's fields. "
            "Offsets and corrected targets relative to each measured EEF are bounded to "
            "0.05 m/0.35 rad. Zero offsets with keep replay the native proposal unchanged. "
            "Uncertainty alone is insufficient. edit requires a world-frame target preview; "
            "for mobile_commands use eef replacement (neutral body) or control_body.",
            parameters=arm_schema,
        ),
    )
    if not body_control:
        return specs
    return (
        *specs,
        ToolSpec(
            tool_id="control_body",
            source="AlphaApollo reviewed VLA control",
            description=(
                CONTROL_BODY_SPEC.description.replace("1–10", "1–5")
                + " Consume a fresh proposal_id with "
                "assessment and reason, only for observed execution failure or misaligned "
                "next intent. Execute 1–5 correction steps, replacing the student arm/body "
                "commands; the arm follows the body with zero arm increments. Propose again "
                "afterward. Uncertainty alone does not permit correction."
            ),
            parameters=object_schema(
                {
                    **common,
                    "steps": {"type": "integer", "minimum": 1, "maximum": 5},
                    **{
                        name: CONTROL_BODY_SPEC.parameters["properties"][name]
                        for name in BODY_COMMAND_FIELDS
                    },
                },
                required=(*common, "steps", *BODY_COMMAND_FIELDS),
            ),
        ),
    )


@dataclass(frozen=True)
class _Proposal:
    proposal_id: str
    steps_used: int
    fingerprint: str
    actions: tuple[RobotAction, ...]
    preview: dict[str, Any]


@dataclass(frozen=True)
class _ReviewRequest:
    operation: Literal["propose", "student", "eef", "edit", "body"]
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class _ExecutionPlan:
    actions: tuple[RobotAction, ...]
    source: Literal["student", "gpt_eef", "gpt_body"]
    replays_proposal: bool


@dataclass
class _CallProgress:
    """Per-call evidence must survive exceptions from proposal creation or execution."""

    used: int = 0
    in_flight: bool = False
    inference_calls: int = 0
    inference_metadata: list[dict[str, Any]] = field(default_factory=list)


class ReviewedVLAControl:
    """One owner binds a proposal to one public observation and consumes it once."""

    def __init__(
        self,
        provider: VLAProvider,
        episode: RobotEpisode,
        instruction: str,
        prediction_horizon: int,
        preview_actions: Callable[[tuple[RobotAction, ...]], dict[str, Any]],
        poison: Callable[[BaseException], None] | None = None,
    ) -> None:
        if not isinstance(provider, VLAProvider) or not is_robot_episode(episode):
            raise TypeError("provider and episode must implement their public robot contracts")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be non-empty")
        if type(prediction_horizon) is not int or not 1 <= prediction_horizon <= 50:
            raise ValueError("prediction_horizon must be an integer from 1 to 50")
        if not callable(preview_actions) or (poison is not None and not callable(poison)):
            raise TypeError("preview_actions and poison must be callable")
        self.provider, self.episode = provider, episode
        self.instruction, self.prediction_horizon = instruction, prediction_horizon
        self.preview_actions, self.poison = preview_actions, poison
        self._proposal: _Proposal | None = None
        self._previous_result: dict[str, Any] | None = None
        self._fatal: BaseException | None = None

    def _snapshot(self) -> tuple[int, str, Any]:
        status = self.episode.status()
        if status.done:
            raise ToolArgumentError("the episode is already terminal")
        observation = self.episode.observe()
        payload = public_observation_payload(observation)
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return status.episode_steps_used, fingerprint, observation

    @staticmethod
    def _assessment(value: Any, steps_used: int, *, correction: bool) -> dict[str, Any]:
        if not isinstance(value, Mapping) or set(value) != {
            "task_progress",
            *_ASSESSMENT_TEXT,
            "execution_status",
            "intent_status",
        }:
            raise ToolArgumentError(
                "assessment requires exactly the declared progress/evidence fields"
            )
        progress = value["task_progress"]
        if not isinstance(progress, Mapping) or set(progress) != {
            "verified_completed",
            "currently_attempting",
            "remaining",
        }:
            raise ToolArgumentError("task_progress requires completed/current/remaining fields")
        for key in ("verified_completed", "remaining"):
            if (
                not isinstance(progress[key], list)
                or len(progress[key]) > 20
                or any(
                    not isinstance(item, str) or not item.strip() or len(item) > 500
                    for item in progress[key]
                )
            ):
                raise ToolArgumentError(f"task_progress.{key} must be a list of nonempty strings")
        for item in [progress["currently_attempting"], *(value[key] for key in _ASSESSMENT_TEXT)]:
            if not isinstance(item, str) or not item.strip() or len(item) > 1000:
                raise ToolArgumentError("assessment evidence and current subgoal must be nonempty")
        execution, intent = value["execution_status"], value["intent_status"]
        if execution not in _EXECUTION_STATUSES or intent not in _INTENT_STATUSES:
            raise ToolArgumentError("unknown execution_status or intent_status")
        if (steps_used == 0) != (execution == "not_started"):
            raise ToolArgumentError("not_started is required only before the first native step")
        if correction and execution != "failed" and intent != "misaligned":
            raise ToolArgumentError("correction requires observed failure or misaligned intent")
        # Like the upstream gate, evidence permits takeover but never forces it;
        # the planner may still select a student prefix for self-recovery.
        return json_mapping(value, path="$.assessment")

    @staticmethod
    def _response(request: ToolRequest, payload: dict[str, Any]) -> ToolResponse:
        payload["review_protocol"] = "gpt6_vla_review_v1"
        public = {key: value for key, value in payload.items() if key != "inference_metadata"}
        if len(json.dumps(public, sort_keys=True).encode()) > 64 * 1024:
            raise ValueError("review feedback exceeds the 64 KiB public result limit")
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(payload, sort_keys=True),
        )

    @staticmethod
    def _target(value: Mapping[str, Any]) -> dict[str, Any]:
        if set(value) != {"position", "quaternion_xyzw", "gripper_closed"}:
            raise ValueError("controller target requires position/quaternion_xyzw/gripper_closed")
        if type(value["gripper_closed"]) is not bool:
            raise ValueError("gripper_closed must be a boolean")
        return {
            "position": vector(value["position"], 3, "position").tolist(),
            "quaternion_xyzw": quaternion(value["quaternion_xyzw"]).tolist(),
            "gripper_closed": value["gripper_closed"],
        }

    @staticmethod
    def _mobile_preview_step(value: Mapping[str, Any]) -> dict[str, Any]:
        fields = {"arm_command", "base_command", "torso_command", "base_mode", "gripper_closed"}
        if not isinstance(value, Mapping) or set(value) != fields:
            raise ValueError("mobile preview requires the complete named controller commands")
        base = value["base_command"]
        if not isinstance(base, Mapping) or set(base) != {"x", "y", "yaw"}:
            raise ValueError("mobile preview base_command requires x/y/yaw")
        if any(type(value[key]) is not bool for key in ("base_mode", "gripper_closed")):
            raise ValueError("mobile preview gripper and base_mode must be boolean")
        return {
            "arm_command": vector(value["arm_command"], 6, "arm_command").tolist(),
            "base_command": dict(
                zip(
                    ("x", "y", "yaw"),
                    vector([base[key] for key in ("x", "y", "yaw")], 3, "base_command").tolist(),
                    strict=True,
                )
            ),
            "torso_command": float(vector([value["torso_command"]], 1, "torso_command")[0]),
            "base_mode": value["base_mode"],
            "gripper_closed": value["gripper_closed"],
        }

    def _targets(self, args: Mapping[str, Any], proposal: _Proposal) -> list[dict[str, Any]]:
        if args["mode"] == "eef":
            target = self._target(
                {key: args[key] for key in ("position", "quaternion_xyzw", "gripper_closed")}
            )
            return [target] * args["steps"]
        if proposal.preview["kind"] == "mobile_commands":
            raise ValueError("edit requires a world target preview; use eef or control_body")
        delta = vector(args["delta_position"], 3, "delta_position")
        rotation = vector(args["delta_rotation_vector"], 3, "delta_rotation_vector")
        angle = float(np.linalg.norm(rotation))
        if np.linalg.norm(delta) > 0.05 + 1e-9 or angle > 0.35 + 1e-9:
            raise ValueError("edit exceeds 0.05 m / 0.35 rad")
        if args["gripper"] not in ("keep", "open", "closed"):
            raise ValueError("gripper must be keep, open, or closed")
        r = np.r_[
            np.zeros(3) if angle < 1e-12 else rotation / angle * math.sin(angle / 2),
            math.cos(angle / 2),
        ]
        targets = []
        for raw in proposal.preview["steps"][: args["steps"]]:
            target = self._target(raw)
            q = np.asarray(target["quaternion_xyzw"])
            target["position"] = (np.asarray(target["position"]) + delta).tolist()
            target["quaternion_xyzw"] = np.r_[
                r[3] * q[:3] + q[3] * r[:3] + np.cross(r[:3], q[:3]),
                r[3] * q[3] - np.dot(r[:3], q[:3]),
            ].tolist()
            if args["gripper"] != "keep":
                target["gripper_closed"] = args["gripper"] == "closed"
            targets.append(target)
        return targets

    def _check_target(self, target: Mapping[str, Any]) -> None:
        proprio = self.episode.observe().proprioception
        if proprio is None:
            raise ToolArgumentError("control_arm requires measured EEF proprioception")
        delta = vector(target["position"], 3, "position") - vector(
            proprio.end_effector_position_m, 3, "current_position"
        )
        rotation = rotation_error(target["quaternion_xyzw"], proprio.end_effector_quaternion_xyzw)
        if np.linalg.norm(delta) > 0.05 + 1e-9 or np.linalg.norm(rotation) > 0.35 + 1e-9:
            raise ToolArgumentError(
                "target exceeds 0.05 m / 0.35 rad from the current measured EEF"
            )

    @staticmethod
    def _parse_request(request: ToolRequest) -> _ReviewRequest:
        args = request.arguments
        fields = {"proposal_id", "episode_steps_used", "steps", "assessment", "reason"}
        if request.tool_id == "vla_act" and args.get("operation") == "propose":
            operation = "propose"
            fields = {"operation", "episode_steps_used"}
        elif request.tool_id == "control_body":
            operation = "body"
            fields |= set(BODY_COMMAND_FIELDS)
        elif request.tool_id == "control_arm":
            operation = args.get("mode")
            fields |= {"mode"}
            if operation == "eef":
                fields |= {"position", "quaternion_xyzw", "gripper_closed"}
            elif operation == "edit":
                fields |= {"delta_position", "delta_rotation_vector", "gripper"}
            else:
                raise ToolArgumentError("control_arm mode must be eef or edit")
        elif request.tool_id == "vla_act" and args.get("operation") == "execute":
            operation = "student"
            fields |= {"operation"}
        else:
            raise ToolArgumentError(
                "expected vla_act propose/execute, control_arm eef/edit or control_body"
            )
        if set(args) != fields:
            raise ToolArgumentError("provide exactly the arguments declared for this operation")
        return _ReviewRequest(operation, args)

    def _create_proposal(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        snapshot: tuple[int, str, Any],
        deadline: float | None,
        progress: _CallProgress,
    ) -> ToolResponse:
        before, fingerprint, observation = snapshot
        if self._proposal is not None:
            if (self._proposal.steps_used, self._proposal.fingerprint) == (
                before,
                fingerprint,
            ):
                raise ToolArgumentError(
                    "review or consume the existing proposal before proposing again"
                )
            self._proposal = None
        progress.inference_calls = 1
        provider_request = VLARequest(
            self.instruction,
            observation,
            self.prediction_horizon,
            timeout_s=context.effective_timeout_s(),
        )
        with occurrence(
            "provider",
            input=provider_request.to_payload(),
            remote_model_evidence="unavailable",
        ) as provider_scope:
            prediction = self.provider.predict(provider_request)
        if provider_scope is not None:
            provider_scope.journal.update(
                provider_scope.parent_id,
                exposed_action_count=len(prediction.actions),
                provider=prediction.provider,
                model=prediction.model,
            )
        progress.inference_metadata.append(
            json_mapping(prediction.metadata, path="$.inference_metadata[0]")
        )
        if len(prediction.actions) != self.prediction_horizon:
            raise ValueError("provider must return the complete configured prediction horizon")
        candidates = []
        for action in prediction.actions:
            if action.kind != "continuous" or set(action.arguments) != {"values"}:
                raise ValueError("reviewed VLA requires continuous native action vectors")
            values = action.arguments["values"]
            if not 1 <= len(values) <= 32:
                raise ValueError("candidate action width must be 1..32")
            candidates.append(
                {
                    "kind": action.kind,
                    "values": vector(values, len(values), "candidate values").tolist(),
                }
            )
        preview = json_mapping(self.preview_actions(prediction.actions), path="$.preview")
        if (
            set(preview) != {"kind", "frame", "steps", "limitations"}
            or preview.get("kind") not in ("controller_targets", "robot_fk", "mobile_commands")
            or preview.get("frame")
            != ("robot_base" if preview.get("kind") == "mobile_commands" else "world")
            or not isinstance(preview.get("steps"), list)
            or len(preview["steps"]) != len(prediction.actions)
            or not isinstance(preview.get("limitations"), str)
            or not preview["limitations"].strip()
        ):
            raise ValueError(
                "preview must provide one declared target or mobile command per "
                "proposed action, with the matching frame and limitations"
            )
        if preview["kind"] == "mobile_commands":
            preview["steps"] = [self._mobile_preview_step(step) for step in preview["steps"]]
        else:
            preview["steps"] = [self._target(target) for target in preview["steps"]]
        if self._snapshot()[:2] != (before, fingerprint):
            raise RuntimeError("observation changed while preparing the proposal")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("reviewed proposal exceeded the tool timeout")
        proposal = _Proposal(
            uuid.uuid4().hex,
            before,
            fingerprint,
            actions_from_occurrence(prediction.actions, provider_scope),
            preview,
        )
        payload = {
            "phase": "proposed",
            "proposal_id": proposal.proposal_id,
            "episode_steps_used": before,
            "simulator_steps_executed": 0,
            "candidate_actions": candidates,
            "preview": preview,
            "previous_result": self._previous_result,
            "vla_inference_calls": 1,
            "action_chunks": 0,
            "inference_metadata": progress.inference_metadata,
        }
        response = self._response(request, payload)
        self._proposal = proposal
        return response

    def _prepare_execution(self, reviewed: _ReviewRequest, proposal: _Proposal) -> _ExecutionPlan:
        """Choose actions and reporting semantics without consuming the proposal."""
        args = reviewed.arguments
        if reviewed.operation == "student":
            return _ExecutionPlan(proposal.actions, "student", replays_proposal=True)
        try:
            if reviewed.operation == "body":
                body = {name: args[name] for name in BODY_COMMAND_FIELDS}
                body_command(body)
            else:
                targets = self._targets(args, proposal)
                unchanged_edit = (
                    reviewed.operation == "edit"
                    and not any(args["delta_position"])
                    and not any(args["delta_rotation_vector"])
                    and args["gripper"] == "keep"
                )
                if not unchanged_edit:
                    self._check_target(targets[0])
        except (ValueError, TypeError, KeyError) as exc:
            raise ToolArgumentError(str(exc)) from exc
        if reviewed.operation == "body":
            actions = tuple(
                RobotAction(
                    kind="body_command",
                    arguments=body,
                    provenance={
                        "provider": "direct_body",
                        "tool": "control_body",
                        "reason": args["reason"],
                        "proposal_id": proposal.proposal_id,
                    },
                )
                for _ in range(args["steps"])
            )
            return _ExecutionPlan(actions, "gpt_body", replays_proposal=False)
        if unchanged_edit:
            # Correction labels remain distinct even when the native actions are identical.
            return _ExecutionPlan(proposal.actions, "gpt_eef", replays_proposal=True)
        actions = tuple(
            RobotAction(
                kind="eef_pose",
                arguments=target,
                provenance={
                    "provider": "direct_eef",
                    "tool": "control_arm",
                    "reason": args["reason"],
                    "proposal_id": proposal.proposal_id,
                    "mode": args["mode"],
                },
            )
            for target in targets
        )
        return _ExecutionPlan(actions, "gpt_eef", replays_proposal=False)

    def _run_execution(
        self,
        proposal: _Proposal,
        plan: _ExecutionPlan,
        limit: int,
        deadline: float | None,
        progress: _CallProgress,
    ) -> None:
        while progress.used < limit:
            if deadline is not None and time.monotonic() >= deadline:
                if progress.used == 0:
                    raise TimeoutError("reviewed control timed out before execution")
                break
            action = plan.actions[progress.used]
            if action.kind == "eef_pose":
                self._check_target(action.arguments)
            if current_execution_parent():
                action_data = action.to_dict()
                action_data["provenance"].update(
                    proposal_id=proposal.proposal_id,
                    inference_execution=proposal.actions[progress.used]
                    .to_dict()["provenance"]
                    .get("inference_execution"),
                    chunk_index=progress.used,
                )
                action = RobotAction(**action_data)
            self._proposal = None
            progress.in_flight = True
            transition = self.episode.execute(action)
            if transition.simulator_steps_executed != 1:
                raise RuntimeError("reviewed control requires one native step per action")
            progress.used += 1
            if self.episode.status().episode_steps_used != proposal.steps_used + progress.used:
                raise RuntimeError(
                    "episode step accounting differs from confirmed reviewed actions"
                )
            # A returned action is not confirmed until both step counts agree.
            progress.in_flight = False
            if transition.done:
                break

    @staticmethod
    def _execution_payload(
        reviewed: _ReviewRequest,
        proposal: _Proposal,
        plan: _ExecutionPlan,
        assessment: dict[str, Any],
        used: int,
    ) -> dict[str, Any]:
        return {
            "phase": "executed",
            "mode": reviewed.operation,
            "proposal_id": proposal.proposal_id,
            "reason": reviewed.arguments["reason"],
            "assessment": assessment,
            "actions_requested": reviewed.arguments["steps"],
            "actions_executed": used,
            "simulator_steps_executed": used,
            "episode_steps_used": proposal.steps_used + used,
            "vla_inference_calls": 0,
            "action_chunks": 1 if plan.source == "student" else 0,
            "inference_metadata": [],
            "source": plan.source,
            "discarded_proposal_steps": len(proposal.actions)
            - (used if plan.replays_proposal else 0),
        }

    def _consume_proposal(
        self,
        reviewed: _ReviewRequest,
        context: ExecutionContext,
        snapshot: tuple[int, str],
        deadline: float | None,
        progress: _CallProgress,
    ) -> dict[str, Any]:
        args = reviewed.arguments
        before, fingerprint = snapshot
        proposal = self._proposal
        if proposal is None or args["proposal_id"] != proposal.proposal_id:
            raise ToolArgumentError(
                "unknown or consumed proposal_id; propose again from the latest observation"
            )
        if (proposal.steps_used, proposal.fingerprint) != (before, fingerprint):
            self._proposal = None
            raise ToolArgumentError("proposal observation is stale; obtain a fresh proposal")
        correction = reviewed.operation != "student"
        cap = 5 if correction else 15
        if type(args["steps"]) is not int or not 1 <= args["steps"] <= min(
            cap, len(proposal.actions)
        ):
            raise ToolArgumentError(f"steps must be 1..{min(cap, len(proposal.actions))}")
        if (
            not isinstance(args["reason"], str)
            or not args["reason"].strip()
            or len(args["reason"]) > 1000
        ):
            raise ToolArgumentError("reason must be nonempty and at most 1000 characters")
        assessment = self._assessment(args["assessment"], before, correction=correction)
        plan = self._prepare_execution(reviewed, proposal)
        limit = context.effective_max_steps(args["steps"])
        if limit is None or limit < 1:
            raise TimeoutError("no native-step budget remains")
        self._run_execution(proposal, plan, limit, deadline, progress)
        payload = self._execution_payload(reviewed, proposal, plan, assessment, progress.used)
        self._previous_result = {
            key: value for key, value in payload.items() if key != "inference_metadata"
        }
        return payload

    def _failure_response(
        self, request: ToolRequest, exc: Exception, progress: _CallProgress
    ) -> ToolResponse:
        if progress.in_flight:
            self._fatal = exc
            self._proposal = None
            if self.poison is not None:
                self.poison(exc)
        if progress.used:
            self._previous_result = {
                "phase": "execution_error",
                "error": str(exc)[:1000],
                "actions_executed": progress.used,
                "simulator_steps_executed": progress.used,
            }
        return runtime_failure(
            request,
            exc,
            progress_uncertain=progress.in_flight,
            executed={
                "simulator_steps_executed": progress.used,
                "actions_executed": progress.used,
                "vla_inference_calls": progress.inference_calls,
                "inference_metadata": progress.inference_metadata,
            },
        )

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        progress = _CallProgress()
        try:
            timeout = context.effective_timeout_s()
            deadline = None if timeout is None else time.monotonic() + timeout
            if self._fatal is not None:
                raise RuntimeError(
                    "reviewed control stopped after an uncertain action"
                ) from self._fatal
            reviewed = self._parse_request(request)
            snapshot = self._snapshot()
            steps_used = reviewed.arguments["episode_steps_used"]
            if type(steps_used) is not int or steps_used != snapshot[0]:
                raise ToolArgumentError("stale episode_steps_used; inspect the latest observation")
            if reviewed.operation == "propose":
                return self._create_proposal(request, context, snapshot, deadline, progress)
            payload = self._consume_proposal(reviewed, context, snapshot[:2], deadline, progress)
            return self._response(request, payload)
        except Exception as exc:
            return self._failure_response(request, exc, progress)

    def close(self) -> None:
        """The episode and provider belong to the evaluation runtime."""
        self._proposal = None
