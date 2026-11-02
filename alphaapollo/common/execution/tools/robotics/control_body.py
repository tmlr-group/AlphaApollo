"""Short mobile-base and torso commands through the existing public Episode."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from alphaapollo.common.execution.robotics import RobotAction, RobotEpisode, is_robot_episode
from alphaapollo.common.execution.robotics.body import (
    BODY_COMMAND_ACTION,
    BODY_COMMAND_FIELDS,
    body_command,
)
from alphaapollo.common.execution.robotics.evidence import record_handler
from alphaapollo.common.execution.robotics.protocol import require_action_capabilities
from alphaapollo.common.execution.robotics.schemas import RobotActionRequirements
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.robotics._shared import (
    ToolArgumentError,
    object_schema,
    runtime_failure,
)

CONTROL_BODY_ACTION_REQUIREMENTS = RobotActionRequirements(
    source="control_body", semantic_actions=frozenset({BODY_COMMAND_ACTION})
)
_COMMAND = {"type": "number", "minimum": -1, "maximum": 1}
CONTROL_BODY_SPEC = ToolSpec(
    tool_id="control_body",
    description=(
        "Move the mobile base and torso for 1–10 native steps. base_command contains "
        "normalized local-base x/y translation and yaw velocity commands; torso_command "
        "is a normalized joint-position increment applied EACH step. These are not "
        "meters or meters/second. Use small commands and short segments, then inspect "
        "fresh RGB, base pose and torso_joint_positions_m/torso_joint_limits_m. "
        "Zero commands request no base velocity or torso increment. The arm follows "
        "the native moving-base controller; its world pose is not held fixed. "
        "Explicitly retain the intended gripper_closed command. Copy episode_steps_used "
        "from the latest feedback; reacquire the EEF pose before using control_arm."
        " command_completed reports duration completion, not navigation success; "
        "stop_reason distinguishes completion, step limits, timeout and episode termination."
    ),
    parameters=object_schema(
        {
            "base_command": object_schema(
                {axis: dict(_COMMAND) for axis in ("x", "y", "yaw")},
                required=("x", "y", "yaw"),
            ),
            "torso_command": dict(_COMMAND),
            "gripper_closed": {"type": "boolean"},
            "steps": {"type": "integer", "minimum": 1, "maximum": 10},
            "episode_steps_used": {"type": "integer", "minimum": 0},
            "reason": {"type": "string"},
        },
        required=(*BODY_COMMAND_FIELDS, "steps", "episode_steps_used", "reason"),
    ),
    source="AlphaApollo robot body control",
)


@dataclass
class DirectBodyTool:
    episode: RobotEpisode

    def __post_init__(self) -> None:
        if not is_robot_episode(self.episode):
            raise TypeError("episode must implement RobotEpisode")

    @record_handler
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        used = 0
        in_flight = False
        try:
            if request.tool_id != "control_body":
                raise ToolArgumentError("DirectBodyTool only executes control_body")
            args = request.arguments
            initial = self.episode.status()
            try:
                if initial.done:
                    raise ValueError("the episode is already terminal")
                if set(args) != set(CONTROL_BODY_SPEC.parameters["required"]):
                    raise ValueError("control_body requires exactly its declared arguments")
                if type(args["steps"]) is not int or not 1 <= args["steps"] <= 10:
                    raise ValueError("steps must be an integer from 1 to 10")
                if (
                    type(args["episode_steps_used"]) is not int
                    or args["episode_steps_used"] != initial.episode_steps_used
                ):
                    raise ValueError("stale episode_steps_used; inspect the latest observation")
                if not isinstance(args["reason"], str) or not args["reason"].strip():
                    raise ValueError("reason must be non-empty")
                payload = {key: args[key] for key in BODY_COMMAND_FIELDS}
                body_command(payload)
            except (ValueError, TypeError, KeyError) as exc:
                raise ToolArgumentError(str(exc)) from exc
            require_action_capabilities(
                CONTROL_BODY_ACTION_REQUIREMENTS, self.episode.action_capabilities()
            )
            limit = context.effective_max_steps(args["steps"])
            if limit is None or limit < 1:
                raise TimeoutError("no native-step budget remains")
            timeout = context.effective_timeout_s()
            deadline = None if timeout is None else time.monotonic() + timeout
            stop_reason = "command_completed" if limit == args["steps"] else "step_limit"
            while used < limit:
                if deadline is not None and time.monotonic() >= deadline:
                    if used == 0:
                        raise TimeoutError("control_body timed out before execution")
                    stop_reason = "timeout"
                    break
                in_flight = True
                transition = self.episode.execute(
                    RobotAction(
                        kind="body_command",
                        arguments=payload,
                        provenance={
                            "provider": "direct_body",
                            "tool": "control_body",
                            "reason": args["reason"],
                        },
                    )
                )
                if transition.simulator_steps_executed != 1:
                    raise RuntimeError("control_body requires exactly one native step per execute")
                used += 1
                in_flight = False
                if transition.done:
                    stop_reason = "episode_terminal"
                    break
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=json.dumps(
                    {
                        "simulator_steps_executed": used,
                        "episode_steps_used": self.episode.status().episode_steps_used,
                        "stop_reason": stop_reason,
                        "command_completed": used == args["steps"],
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

    def close(self) -> None:
        """The environment owns the Episode."""
