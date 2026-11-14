"""Independent diagnostic conditions over the existing episode's tool bridge."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from uuid import uuid4

from alphaapollo.domains.robotics.planning.policy_program import run_policy_program
from alphaapollo.domains.robotics.tools._shared import object_schema
from alphaapollo.tool_execution.tools.base import ToolSpec

_ROBOT_TOOLS = frozenset(
    {
        "inspect_image",
        "back_project",
        "grasp_plan",
        "execute_grasp",
        "move_to",
        "set_gripper",
        "control_arm",
        "vla_act",
    }
)
_MOTION = frozenset({"execute_grasp", "move_to", "set_gripper", "control_arm", "vla_act"})
_SOURCE = "RoboDojo planner diagnostic"
_POLICY = ToolSpec(
    tool_id="run_policy",
    source=_SOURCE,
    description=(
        "Run a bounded Python policy over the declared robot tools in one planner turn. "
        "Call tools by name with keyword arguments. Each returns its public result dict. "
        "Use assignments, dict/list literals, indexing, numeric + - *, and if/else. "
        "Branch on stop_reason before a dependent movement and inspect a grasp after lifting. "
        "Up to eight serial calls; any error or terminal response stops execution. "
        "The last receipt includes its camera views. No imports, loops, or native Python."
    ),
    parameters=object_schema(
        {"program": {"type": "string", "maxLength": 4096}}, required=("program",)
    ),
)
_COLLECT = ToolSpec(
    tool_id="collect_action",
    source=_SOURCE,
    description=(
        "Wait for the pending action and read its actual receipt and images. Until collected, "
        "observations predate the motion and further tool calls are rejected. No native steps."
    ),
    parameters=object_schema({}),
)


class PlannerReceipt:
    def __init__(self, payload, last=None):
        self.payload = payload
        self.last = last

    def observation_payload(self):
        return dict(self.payload)

    def content_blocks(self):
        media = self.last.content_blocks()[1:] if self.last is not None else ()
        return ({"type": "text", "text": json.dumps(self.payload)}, *media)


class _StopProgram(Exception):
    pass


def validate_robot_grant(tool_ids):
    tools = frozenset(tool_ids)
    if not tools or not tools <= _ROBOT_TOOLS or not tools & _MOTION:
        raise ValueError("robot planner experiments require a robot motion grant")


class RobotPlannerBridge:
    """MCP serializes planner requests. Only the submitted action runs concurrently."""

    def __init__(self, bridge, selected_specs, mode):
        self.bridge = bridge
        self.tools = frozenset(s.tool_id for s in selected_specs)
        validate_robot_grant(self.tools)
        if mode not in {"background", "policy"}:
            raise ValueError("unknown robot planner experiment")
        self.mode = mode
        self.pool = ThreadPoolExecutor(max_workers=1) if mode == "background" else None
        self.pending = None
        self.pending_id = None
        if mode == "background":
            selected_specs = tuple(
                replace(
                    spec,
                    description=spec.description
                    + " Submitted in background. Call collect_action to get the receipt.",
                )
                if spec.tool_id in _MOTION
                else spec
                for spec in selected_specs
            )
        self.specs = (*selected_specs, _COLLECT if self.pool else _POLICY)

    def dispatch(self, action, context):
        fn = action["function"]
        name = fn["name"]
        args = fn.get("arguments", {})
        if name == "collect_action" and self.pool is not None:
            if args or self.pending is None:
                return PlannerReceipt(
                    {
                        "ok": False,
                        "planner_control": "rejected",
                        "error": "collect_action requires a pending action and no arguments",
                    }
                )
            pending, self.pending = self.pending, None
            last = pending.result()
            payload = last.observation_payload()
            payload["collected_action_id"], self.pending_id = self.pending_id, None
            return PlannerReceipt(payload, last)
        if self.pending is not None:
            return PlannerReceipt(
                {
                    "ok": False,
                    "planner_control": "rejected",
                    "error": "collect the outstanding action first",
                }
            )
        if name == "run_policy" and self.mode == "policy":
            return self._policy(args, context)
        if name not in self.tools:
            return PlannerReceipt({"ok": False, "error": "tool is outside the episode grant"})
        if self.pool is not None and name in _MOTION:
            self.pending_id = action["id"]
            self.pending = self.pool.submit(self.bridge.dispatch, action, context)
            return PlannerReceipt(
                {
                    "ok": True,
                    "status": "submitted",
                    "action_id": action["id"],
                    "next": "Call collect_action for the actual result and images.",
                }
            )
        return self.bridge.dispatch(action, context)

    def _policy(self, args, context):
        history = []
        last = None
        ok = True
        error = None

        def call(name, arguments):
            nonlocal last, ok
            action = {
                "id": f"policy-{uuid4().hex}",
                "function": {"name": name, "arguments": arguments},
            }
            last = self.bridge.dispatch(action, context)
            payload = last.observation_payload()
            public = (
                json.loads(payload["content"])
                if isinstance(payload.get("content"), str)
                else payload
            )
            if not isinstance(public, dict):
                raise ValueError("invalid episode receipt")
            tool = public.get("tool", {})
            result = tool.get("result") or {}
            ok = bool(payload.get("ok", True) and tool.get("ok", True))
            history.append(
                {
                    "tool": name,
                    "id": action["id"],
                    "ok": ok,
                    "episode_steps_used": public.get("episode_steps_used"),
                    "stop_reason": result.get("stop_reason"),
                }
            )
            if not ok or public.get("environment_terminated"):
                raise _StopProgram
            return result

        try:
            if set(args) != {"program"}:
                raise ValueError("run_policy requires a program")
            run_policy_program(args["program"], self.tools, call)
        except _StopProgram:
            pass
        except (
            ArithmeticError,
            IndexError,
            KeyError,
            SyntaxError,
            TypeError,
            ValueError,
            RecursionError,
        ) as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            ok = False
        return PlannerReceipt(
            {
                "ok": ok,
                "calls": history,
                "last": last.observation_payload() if last else None,
                **({"error": error} if error else {}),
            },
            last,
        )

    def close(self):
        try:
            self.bridge.close()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
