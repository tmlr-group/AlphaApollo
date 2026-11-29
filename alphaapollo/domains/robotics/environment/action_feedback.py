"""Opt-in public action feedback. No task verdict, scene truth or action admission policy."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict, deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from threading import RLock

from alphaapollo.domains.robotics.tools._shared import object_schema, thaw_json

ACTION_TOOL_IDS = frozenset(
    {
        "move_to",
        "retreat",
        "rotate_wrist",
        "set_gripper",
        "control_arm",
        "control_body",
        "navigate_to",
        "vla_act",
    }
)
EXPECT_SCHEMA = object_schema(
    {
        "description": {
            "type": "string",
            "description": "Optional declared intent; unmeasurable text remains uncertain.",
        },
        "arm": {"type": "string"},
        "frame": {"type": "string"},
        "position_m": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}},
        "position_tolerance_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.1},
        "jaw_opening_m": {"type": "number", "minimum": 0},
        "jaw_tolerance_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.1},
        "grasp": {"type": "string", "enum": ["held", "empty", "uncertain"]},
    }
)


def feedback_spec(spec):
    if spec.tool_id not in ACTION_TOOL_IDS:
        return spec
    parameters = thaw_json(spec.parameters)
    parameters["properties"]["expect"] = deepcopy(EXPECT_SCHEMA)
    return replace(spec, parameters=parameters)


def without_expect(request):
    if request.tool_id not in ACTION_TOOL_IDS or "expect" not in request.arguments:
        return request
    arguments = thaw_json(request.arguments)
    arguments.pop("expect")
    return replace(request, arguments=arguments)


def validate_expectation(value):
    """Cross-field checks supplement the supported scalar JSON schema before dispatch."""
    if value is None:
        return
    if not isinstance(value, Mapping) or not value or set(value) - set(EXPECT_SCHEMA["properties"]):
        raise ValueError("invalid expectation fields")
    if "description" in value and (
        not isinstance(value["description"], str) or not 1 <= len(value["description"]) <= 512
    ):
        raise ValueError("expect description must contain 1..512 characters")
    for field in ("arm", "frame"):
        if field in value and (
            not isinstance(value[field], str) or not 1 <= len(value[field]) <= 128
        ):
            raise ValueError("expect names must contain 1..128 characters")
    if "position_m" in value:
        p = value["position_m"]
        if not isinstance(p, (list, tuple)) or len(p) != 3 or not all(_number(x) for x in p):
            raise ValueError("expect position requires three finite meter values")
        if "frame" not in value or "position_tolerance_m" not in value:
            raise ValueError("expect position requires frame and explicit tolerance")
    elif "frame" in value or "position_tolerance_m" in value:
        raise ValueError("expect position fields require position_m")
    if "jaw_opening_m" in value:
        if (
            not _number(value["jaw_opening_m"])
            or value["jaw_opening_m"] < 0
            or "jaw_tolerance_m" not in value
        ):
            raise ValueError("expect aperture requires nonnegative meters and explicit tolerance")
    elif "jaw_tolerance_m" in value:
        raise ValueError("expect jaw tolerance requires jaw_opening_m")
    for key in ("position_tolerance_m", "jaw_tolerance_m"):
        if key in value and (not _number(value[key]) or not 0 < value[key] <= 0.1):
            raise ValueError("expect tolerance must be finite positive meters at most .1")
    if "grasp" in value and value["grasp"] not in {"held", "empty", "uncertain"}:
        raise ValueError("invalid declared grasp expectation")
    if not set(value) & {"description", "position_m", "jaw_opening_m", "grasp"}:
        raise ValueError("expect requires a declared criterion or description")


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _pose(observation, arm):
    if observation is None:
        return None
    if observation.arms:
        if arm is None:
            return None
        return observation.arms.get(arm)
    return observation.proprioception if arm is None else None


def _moved(before, after):
    """Only measured motion is progress; absent observations do not prove stagnation."""
    if before is None or after is None:
        return None
    states = []
    if before.arms or after.arms:
        if set(before.arms) != set(after.arms):
            return None
        states = [(before.arms[name], after.arms[name]) for name in before.arms]
    elif before.proprioception is not None and after.proprioception is not None:
        states = [(before.proprioception, after.proprioception)]
    if not states:
        return None
    measurable = False
    incomplete = False
    for a, b in states:
        pa, pb = a.end_effector_position_m, b.end_effector_position_m
        qa, qb = a.end_effector_quaternion_xyzw, b.end_effector_quaternion_xyzw
        if pa is not None and pb is not None and all(_number(v) for v in (*pa, *pb)):
            distance = math.dist(pa, pb)
            if not math.isfinite(distance):
                incomplete = True
            else:
                measurable = True
                if distance > 1e-4:
                    return True
        else:
            incomplete = True
        if qa is not None and qb is not None and all(_number(v) for v in (*qa, *qb)):
            norm = math.sqrt(sum(x * x for x in qa) * sum(x * x for x in qb))
            if not math.isfinite(norm) or norm <= 1e-12:
                incomplete = True
                continue
            measurable = True
            cosine = min(1.0, abs(sum(x * y for x, y in zip(qa, qb, strict=True))) / norm)
            if 2 * math.acos(cosine) > 1e-3:
                return True
        else:
            incomplete = True
    return False if measurable and not incomplete else None


def _public_grasp(result):
    value = result.get("grasp_outcome")
    if not isinstance(value, Mapping) or value.get("state") not in {"held", "empty", "uncertain"}:
        return "uncertain"
    # A geometry/command completion is never itself held evidence.
    if value["state"] == "held" and value.get("held_evidence_available") is not True:
        return "uncertain"
    return value["state"]


def _outcome(expected, observation, result, known):
    grasp = _public_grasp(result)
    checks = []
    if expected is None:
        return {
            "grasp": grasp if known else "uncertain",
            "expected": None,
            "matched": None,
            "checks": [],
            "reason": "not_requested",
        }
    state = _pose(observation, expected.get("arm"))
    if "position_m" in expected:
        position = None if state is None else state.end_effector_position_m
        frame = None if state is None else state.end_effector_frame
        error = (
            math.dist(position, expected["position_m"])
            if position is not None and frame == expected["frame"]
            else None
        )
        if error is not None and not math.isfinite(error):
            error = None
        checks.append(
            {
                "criterion": "position_m",
                "matched": None
                if error is None or not known
                else error <= expected["position_tolerance_m"],
                "position_error_m": error if known else None,
            }
        )
    if "jaw_opening_m" in expected:
        metrics = result.get("measured_jaw_openings_m", {})
        value = metrics.get(expected.get("arm")) if isinstance(metrics, Mapping) else None
        if value is None and result.get("arm") == expected.get("arm"):
            value = result.get("jaw_opening_m")
        value = float(value) if _number(value) and value >= 0 and known else None
        checks.append(
            {
                "criterion": "jaw_opening_m",
                "matched": None
                if value is None
                else abs(value - expected["jaw_opening_m"]) <= expected["jaw_tolerance_m"],
                "measured_jaw_opening_m": value,
            }
        )
    if "grasp" in expected:
        match = None if grasp == "uncertain" or not known else grasp == expected["grasp"]
        checks.append(
            {"criterion": "grasp", "matched": match, "observed": grasp if known else "uncertain"}
        )
    values = [check["matched"] for check in checks]
    matched = False if False in values else None if not values or None in values else True
    return {
        "grasp": grasp if known else "uncertain",
        "expected": deepcopy(expected),
        "matched": matched,
        "checks": checks,
        "reason": "unmeasurable" if matched is None else "public_measurement",
    }


@dataclass(frozen=True, slots=True)
class _ExecutionSummary:
    execution: dict
    result: Mapping
    known: bool
    action_executed: bool | None
    reached: object
    stop: str
    check_only: bool
    cancelled: bool


def _extract_execution_state(
    public_tool,
    *,
    before_steps,
    after_steps,
    after_observation,
    dispatched,
    remaining_steps,
    uncertain,
):
    tool = public_tool if isinstance(public_tool, Mapping) else {}
    result = tool.get("result", {})
    result = result if isinstance(result, Mapping) else {}
    reported = result.get("simulator_steps_executed", tool.get("simulator_steps_executed"))
    uncertain = bool(
        uncertain
        or result.get("progress_uncertain")
        or tool.get("progress_uncertain")
        or result.get("code") == "execution_uncertain"
        or tool.get("code") == "execution_uncertain"
    )
    delta = (
        None if after_steps is None or after_steps < before_steps else after_steps - before_steps
    )
    if dispatched and tool.get("isError") and reported is None:
        uncertain = True
    if type(reported) is int and delta is not None and reported != delta:
        uncertain = True
    known = dispatched and not uncertain and delta is not None and after_observation is not None
    reached = result.get("reached")
    stop = result.get("stop_reason", result.get("code", tool.get("status", "unknown")))
    stop = stop[:64] if isinstance(stop, str) and stop.replace("_", "").isalnum() else "unknown"
    check_only = result.get("check_only") is True or stop == "check_only"
    cancelled = stop == "cancelled"
    # Preflight and refused/no-op requests are not physically executed failures.
    # Only confirmed positive native progress can establish an action occurred.
    action_executed = None if not known else delta > 0
    if not dispatched:
        action_executed = False
    if check_only and known and delta > 0:
        known = False
        uncertain = True
        action_executed = None
    execution_state = (
        "uncertain"
        if uncertain
        else "rejected"
        if not dispatched
        else "checked"
        if check_only and known
        else "cancelled"
        if cancelled and known
        else "rejected"
        if tool.get("isError") and delta == 0
        else "not_executed"
        if known and delta == 0
        else "incomplete"
        if reached is False or tool.get("isError")
        else "completed"
        if known
        else "uncertain"
    )
    execution = {
        "status": execution_state,
        "stop_reason": stop,
        "acknowledged": None if uncertain else known,
        "action_executed": action_executed,
        "steps_used": delta if known else 0 if not dispatched else None,
        "episode_steps_used": after_steps if known else None,
        "remaining_steps": remaining_steps,
    }
    return _ExecutionSummary(
        execution=execution,
        result=result,
        known=known,
        action_executed=action_executed,
        reached=reached,
        stop=stop,
        check_only=check_only,
        cancelled=cancelled,
    )


def _evaluate_action_outcome(request, after_observation, summary: _ExecutionSummary):
    expected = thaw_json(request.arguments.get("expect")) if "expect" in request.arguments else None
    try:
        validate_expectation(expected)
    except ValueError:
        expected = None
    outcome = _outcome(expected, after_observation, summary.result, summary.known)
    outcome["basis"] = (
        "after_execution"
        if summary.action_executed is True
        else "current_measurement"
        if summary.known
        else "unavailable"
    )
    return outcome


def _is_definite_failure(request, summary: _ExecutionSummary, progress) -> bool:
    # Policy segments and successful no-ops/holds are legitimate continuations.
    return bool(
        summary.known
        and summary.action_executed is True
        and not summary.check_only
        and not summary.cancelled
        and request.tool_id not in {"vla_act", "set_gripper"}
        and summary.reached is False
        and (progress is False or summary.stop == "stalled")
    )


def _intent_fingerprint(request) -> str | None:
    args = thaw_json(request.arguments)
    # Freshness counters bind validation, not physical intent. They remain
    # unchanged in the dispatched request and private request record.
    args.pop("episode_steps_used", None)
    target = args.get("target")
    if isinstance(target, dict) and isinstance(target.get("target_ref"), dict):
        target["target_ref"].pop("episode_steps_used", None)
    try:
        return hashlib.sha256(
            json.dumps(
                {"tool": request.tool_id, "arguments": args},
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
    except (TypeError, ValueError):
        return None


class ActionFeedbackLedger:
    """Episode-local exact-intent history. Warnings run after dispatch and never refuse it."""

    def __init__(self):
        self._lock = RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self.sequence = 0
            self.groups = OrderedDict()
            self.entries = deque(maxlen=128)
            self.evicted_groups = 0

    def record(self, request, **kwargs):
        with self._lock:
            return self._record(request, **kwargs)

    def _update_attempt_history(
        self,
        fingerprint: str | None,
        *,
        summary: _ExecutionSummary,
        outcome_matched,
        definite_failure: bool,
        progress,
    ):
        previous = None
        count = 1
        failures = int(definite_failure)
        warning = None
        recent = []
        if fingerprint is not None:
            group = self.groups.pop(fingerprint, None)
            if group is not None:
                previous = group["last_sequence"]
                count = group["attempts"] + 1
                failures = (
                    group["definite_failures"] + 1
                    if definite_failure
                    else 0
                    if summary.known
                    else group["definite_failures"]
                )
                recent = list(group["recent"])
            if definite_failure and failures >= 2:
                warning = {
                    "code": "repeated_incomplete_outcome",
                    "previous_attempt": group["last_failure_sequence"],
                    "definite_failures": failures,
                    "message": (
                        "The same declared action again had a measured incomplete outcome. "
                        "This is a warning; the action was not blocked."
                    ),
                }
            row = {
                "sequence": self.sequence,
                "execution": summary.execution["status"],
                "matched": outcome_matched,
                "known_incomplete_outcome": definite_failure,
                "steps_used": summary.execution["steps_used"],
            }
            recent = (recent + [row])[-4:]
            self.groups[fingerprint] = {
                "last_sequence": self.sequence,
                "last_failure_sequence": self.sequence
                if definite_failure
                else group["last_failure_sequence"]
                if group
                else None,
                "attempts": count,
                "definite_failures": failures,
                "recent": recent,
            }
            if len(self.groups) > 512:
                self.groups.popitem(last=False)
                self.evicted_groups += 1
        return {
            "sequence": self.sequence,
            "fingerprint": fingerprint,
            "previous_same_attempt": previous,
            "retained_same_attempts": count,
            "retained_definite_failures": failures,
            "measured_pose_progress": progress,
            "recent_same_attempts": recent,
            "warning": warning,
            "history_evicted_groups": self.evicted_groups,
        }

    def _record(
        self,
        request,
        *,
        public_tool,
        before_observation,
        after_observation,
        before_steps,
        after_steps,
        dispatched,
        remaining_steps,
        uncertain=False,
    ):
        self.sequence += 1
        summary = _extract_execution_state(
            public_tool,
            before_steps=before_steps,
            after_steps=after_steps,
            after_observation=after_observation,
            dispatched=dispatched,
            remaining_steps=remaining_steps,
            uncertain=uncertain,
        )
        outcome = _evaluate_action_outcome(request, after_observation, summary)
        progress = _moved(before_observation, after_observation) if summary.known else None
        definite_failure = _is_definite_failure(request, summary, progress)
        attempt = self._update_attempt_history(
            _intent_fingerprint(request),
            summary=summary,
            outcome_matched=outcome["matched"],
            definite_failure=definite_failure,
            progress=progress,
        )
        feedback = {
            "schema_version": 1,
            "execution": summary.execution,
            "outcome": outcome,
            "attempt": attempt,
        }
        self.entries.append(deepcopy(feedback))
        return feedback

    def snapshot(self):
        with self._lock:
            return {
                "schema_version": 1,
                "scope": "bounded_current_episode",
                "attempts_observed": self.sequence,
                "retained_entries": deepcopy(list(self.entries)),
                "evicted_groups": self.evicted_groups,
                "warning_policy": "after_dispatch_only_never_refuse",
            }
