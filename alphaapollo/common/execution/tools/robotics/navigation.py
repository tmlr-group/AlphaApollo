"""Bounded world-XY servo for a holonomic mobile base."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

from alphaapollo.common.execution.robotics import RobotAction, RobotEpisode
from alphaapollo.common.execution.robotics.evidence import record_handler
from alphaapollo.common.execution.robotics.pose import quaternion
from alphaapollo.common.execution.robotics.protocol import require_action_capabilities
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolError,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.common.execution.tools.robotics._shared import (
    ToolArgumentError,
    last_gripper_command,
    object_schema,
    runtime_failure,
)
from alphaapollo.common.execution.tools.robotics.control_body import (
    CONTROL_BODY_ACTION_REQUIREMENTS,
)

NAVIGATE_TO_SPEC = ToolSpec(
    tool_id="navigate_to",
    description=(
        "Move the mobile base toward a world-frame floor position (x, y in meters) using measured "
        "base pose after each native step. Choose a nearby visible waypoint on a clear route. "
        "No obstacle avoidance. Yaw and torso commands are zero. The arm travels with the base. "
        "Use the latest episode_steps_used. Travel preserves the last gripper command "
        "unless overridden. "
        "Check reached, position_error_m and stop_reason before choosing another waypoint."
    ),
    parameters=object_schema(
        {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "gripper_closed": {
                "type": "boolean",
                "description": (
                    "Gripper command during travel. Required when prior intent is unknown. "
                    "At the waypoint no action is sent."
                ),
            },
            "episode_steps_used": {"type": "integer", "minimum": 0},
            "max_steps": {
                "type": "integer",
                "minimum": 1,
                "maximum": 200,
                "description": "Native step limit (default 60).",
            },
            "tolerance_m": {
                "type": "number",
                "minimum": 0.005,
                "maximum": 0.1,
                "description": "Planar arrival tolerance (default 0.03 m).",
            },
        },
        required=("x", "y", "episode_steps_used"),
    ),
    source="AlphaApollo mobile base navigation",
)
_monotonic = time.monotonic
_CATALOG = ToolCatalog((NAVIGATE_TO_SPEC,))


@dataclass
class NavigateToTool:
    episode: RobotEpisode

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        used = 0
        in_flight = False
        try:
            spec = _CATALOG.resolve(request)
            if isinstance(spec, ToolError):
                raise ToolArgumentError(spec.message)
            args = request.arguments
            initial = self.episode.status()
            if initial.done:
                raise ToolArgumentError("the episode is already terminal")
            if args["episode_steps_used"] != initial.episode_steps_used:
                raise ToolArgumentError("stale episode_steps_used; inspect the latest observation")
            require_action_capabilities(
                CONTROL_BODY_ACTION_REQUIREMENTS, self.episode.action_capabilities()
            )
            limit = context.effective_max_steps(int(args.get("max_steps", 60)))
            tolerance = args.get("tolerance_m", 0.03)
            timeout = context.effective_timeout_s()
            deadline = None if timeout is None else _monotonic() + timeout
            observation = self.episode.observe()
            closed = args.get("gripper_closed")
            terminal = False
            best = math.inf
            last_progress = 0
            while True:
                p = observation.proprioception
                if p is None or p.base_position_m is None or p.base_quaternion_xyzw is None:
                    raise ValueError(
                        "navigate_to requires measured world base position and orientation"
                    )
                x, y = p.base_position_m[:2]
                qx, qy, qz, qw = quaternion(p.base_quaternion_xyzw)
                yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                dx, dy = args["x"] - x, args["y"] - y
                error = math.hypot(dx, dy)
                if not math.isfinite(error):
                    raise ToolArgumentError(
                        "world XY target is outside the finite navigation range"
                    )
                reached = error <= tolerance
                if terminal:
                    reason = "episode_terminal"
                    break
                if reached:
                    reason = "target_reached"
                    break
                if used == limit:
                    reason = "step_limit"
                    break
                if deadline is not None and _monotonic() >= deadline:
                    if not used:
                        raise TimeoutError("navigate_to timed out before execution")
                    reason = "timeout"
                    break
                if best - error >= 0.002:
                    best, last_progress = error, used
                elif used - last_progress >= 20:
                    reason = "stalled"
                    break
                if closed is None:
                    closed = last_gripper_command(self.episode)
                    if type(closed) is not bool:
                        raise ToolArgumentError("unknown gripper command; specify gripper_closed")
                # The body controller accepts velocity inputs relative to the current base.
                # Below this command range the PandaOmron can stick near a waypoint.
                scale = min(0.6, max(0.4, 5 * error))
                ux, uy = dx / error, dy / error
                c, s = math.cos(yaw), math.sin(yaw)
                action = RobotAction(
                    kind="body_command",
                    arguments={
                        "base_command": {
                            "x": scale * (c * ux + s * uy),
                            "y": scale * (-s * ux + c * uy),
                            "yaw": 0.0,
                        },
                        "torso_command": 0.0,
                        "gripper_closed": closed,
                    },
                    provenance={"provider": "navigation", "tool": request.tool_id},
                )
                in_flight = True
                transition = self.episode.execute(action)
                if transition.simulator_steps_executed != 1:
                    raise RuntimeError("navigate_to requires one native step per body command")
                used += 1
                in_flight = False
                observation = transition.observation
                terminal = transition.done
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(
                    {
                        "reached": reached,
                        "stop_reason": reason,
                        "position_error_m": error,
                        "final_base_xy_m": [x, y],
                        "simulator_steps_executed": used,
                        "episode_steps_used": initial.episode_steps_used + used,
                    }
                ),
            )
        except Exception as exc:
            return runtime_failure(
                request,
                exc,
                executed={} if in_flight else {"simulator_steps_executed": used},
                progress_uncertain=in_flight,
            )
