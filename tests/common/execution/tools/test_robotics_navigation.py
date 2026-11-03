"""Navigation decisions use the latest public base pose and confirmed native steps."""

import json
import math
from types import SimpleNamespace

import pytest

from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload
from alphaapollo.common.execution.robotics.body import BODY_COMMAND_ACTION
from alphaapollo.common.execution.robotics.schemas import RobotActionCapabilities
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics import navigation


class MobileEpisode:
    def __init__(self, *, blocked=False, terminal=False):
        self.blocked = blocked
        self.terminal = terminal
        self.commands = []
        self.position = (0.0, 0.0, 0.7)
        self.yaw = math.pi / 2

    def status(self):
        return SimpleNamespace(done=False, episode_steps_used=len(self.commands))

    def gripper_command(self):
        return True

    def action_capabilities(self):
        return RobotActionCapabilities(semantic_actions=frozenset({BODY_COMMAND_ACTION}))

    def observe(self):
        return SimpleNamespace(
            proprioception=SimpleNamespace(
                base_position_m=self.position,
                base_quaternion_xyzw=(0.0, 0.0, math.sin(self.yaw / 2), math.cos(self.yaw / 2)),
            )
        )

    def execute(self, action):
        assert action.kind == "body_command"
        assert action.arguments["torso_command"] == 0
        assert action.arguments["gripper_closed"] is True
        self.commands.append(action.arguments["base_command"])
        if not self.blocked:
            # A disturbance changes the robot's heading after the first command.
            self.yaw = 0.0
            self.position = (0.08 * len(self.commands), 0, 0.7)
        return SimpleNamespace(
            simulator_steps_executed=1, done=self.terminal, observation=self.observe()
        )


def invoke(episode, context=None, **args):
    request = ToolRequest(
        call_id="nav",
        tool_id="navigate_to",
        arguments={"x": 0.16, "y": 0, "episode_steps_used": 0, **args},
    )
    response = navigation.NavigateToTool(episode).execute(
        request, context or ExecutionContext(session_id="test")
    )
    return response, json.loads(response.stdout)


def test_navigation_recomputes_local_velocity_and_projects_measured_arrival():
    episode = MobileEpisode()
    response, result = invoke(episode)
    assert response.exit_code == 0
    first, second = episode.commands
    assert first["x"] == pytest.approx(0, abs=1e-8) and first["y"] < 0
    assert second["x"] > 0 and second["y"] == pytest.approx(0)
    assert first["yaw"] == second["yaw"] == 0
    assert result == {
        "reached": True,
        "stop_reason": "target_reached",
        "position_error_m": 0,
        "final_base_xy_m": [0.16, 0],
        "simulator_steps_executed": 2,
        "episode_steps_used": 2,
    }
    assert agent_tool_response_payload(response)["result"] == result


@pytest.mark.parametrize(
    "budget,terminal,reason,steps",
    [(60, False, "stalled", 20), (2, False, "step_limit", 2), (60, True, "episode_terminal", 1)],
)
def test_navigation_stops_on_blockage_budget_or_termination(budget, terminal, reason, steps):
    episode = MobileEpisode(blocked=True, terminal=terminal)
    response, result = invoke(episode, ExecutionContext(session_id="test", max_steps=budget))
    assert response.exit_code == 0 and not result["reached"]
    assert result["stop_reason"] == reason
    assert result["simulator_steps_executed"] == len(episode.commands) == steps


def test_navigation_noop_stale_state_and_unknown_grip_do_not_dispatch():
    episode = MobileEpisode()
    episode.gripper_command = lambda: None
    response, result = invoke(episode, x=0)
    assert response.exit_code == 0 and result["reached"]
    for args, message in [
        ({}, "unknown gripper command"),
        ({"gripper_closed": True, "episode_steps_used": 1}, "stale"),
        ({"max_steps": 0}, "max_steps"),
    ]:
        response, result = invoke(episode, **args)
        assert response.exit_code and message in result["error"]
    assert not episode.commands


def test_navigation_timeout_and_lost_dispatch(monkeypatch):
    episode = MobileEpisode(blocked=True)
    ticks = iter([0, 0.5, 1.1])
    monkeypatch.setattr(navigation, "_monotonic", lambda: next(ticks))
    response, result = invoke(episode, ExecutionContext(session_id="test", timeout_s=1))
    assert response.exit_code == 0 and result["stop_reason"] == "timeout"
    assert result["simulator_steps_executed"] == 1

    def lose_reply(action):
        raise RuntimeError("lost response")

    episode.execute = lose_reply
    response, result = invoke(episode, episode_steps_used=1)
    assert response.exit_code and result["progress_uncertain"]
    assert "simulator_steps_executed" not in result
