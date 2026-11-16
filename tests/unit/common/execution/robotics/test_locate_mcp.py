"""Actual stdio MCP -> Environment auth/budget -> measured ref -> Act consumer.

Constructed public RGBD/servo backend, not physical robot or segmentation efficacy.
"""

import json
import os
import select
import subprocess
import sys
import time
from dataclasses import replace
from io import BytesIO

import pytest
from alphacore.environments.robotics.geometry import ground_metric_depth
from PIL import Image

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisodeSession
from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext, RobotTask
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor, build_robotics_tool_executors
from alphaapollo.domains.robotics.tools._shared import thaw_json
from alphaapollo.domains.robotics.tools.act import ACT_SPEC
from alphaapollo.domains.robotics.tools.locate_tool import LocatePolicy, locate_spec
from alphaapollo.reasoning.agents.external.bridge.environment_socket import RuntimeEnvironmentSocket
from alphaapollo.tool_execution.environments.base import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ToolCatalog
from tests.unit.common.execution.tools.test_motion_act_consumer import DeclaredServo


class CalibratedServo(DeclaredServo):
    def observe(self):
        o = super().observe()
        return replace(
            o,
            state=thaw_json(o.state),
            artifact_refs=({"id": "a" * 64, "type": "image/png"},),
            timestamp="public-rgbd-t1" if getattr(self, "changed", False) else "public-rgbd-t0",
            backend_metadata={
                "artifact_roles": {"fixed_camera": "a" * 64},
                "environment": {
                    "cameras": {
                        "fixed_camera": {
                            "width": 101,
                            "height": 81,
                            "intrinsics": [[100, 0, 50], [0, 100, 40], [0, 0, 1]],
                            "extrinsics": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                        }
                    }
                },
            },
        )

    def back_project(self, *, camera, pixel_x, pixel_y):
        return ground_metric_depth(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            image_width=101,
            image_height=81,
            depth_m=0.8,
            intrinsics=[[100, 0, 50], [0, 100, 40], [0, 0, 1]],
            camera_to_world=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            steps_used=len(self.calls),
            observation_timestamp="public-rgbd-t0",
        )


def policy():
    return LocatePolicy(
        frame="world",
        depth_uncertainty_m=0.001,
        max_reference_uncertainty_m=0.1,
        motion_model="step_locked",
        methods=("point",),
    )


def environment(tmp_path, *, max_turns=5, grants=("locate", "act"), motion_policies=False):
    backend = CalibratedServo()
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="component",
            benchmark="constructed",
            instruction="Measure",
            environment_version="test",
        ),
        reset_context=EpisodeResetContext(
            episode_id="component", initial_state_index=0, simulator_seed=0
        ),
    )
    deadline = time.monotonic() + 30
    handlers = build_robotics_tool_executors(
        episode=episode,
        tool_ids=grants,
        locate_policy=policy() if "locate" in grants else None,
        episode_deadline_monotonic=deadline,
        act_motion_policies=motion_policies,
    )
    specs = tuple(s for s in (locate_spec(policy()), ACT_SPEC) if s.tool_id in grants)
    png = BytesIO()
    Image.new("RGB", (101, 81), (100, 100, 100)).save(png, format="PNG")
    env = RobotEnvironment(
        episode=episode,
        instruction="Measure public surface",
        task_id="component",
        benchmark="constructed",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(handlers, enforce_action_capabilities=True),
            allowed_tool_ids=grants,
        ),
        catalog=ToolCatalog(specs),
        finish_tool_id=None,
        max_turns=max_turns,
        max_episode_steps=50,
        deadline_monotonic=deadline,
        act_motion_policies=motion_policies,
        load_artifact=lambda ref: png.getvalue(),
    )
    env.init(
        EnvironmentContext(
            session_id="locate-component",
            actor="solver",
            task_id="component",
            user_prompt="Measure public surface",
            task_payload={},
        )
    )
    return env, backend, handlers


def action(name, args):
    return {
        "id": "component",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def nested(value, key):
    if isinstance(value, dict):
        if key in value:
            yield value
        for v in value.values():
            yield from nested(v, key)
    elif isinstance(value, list):
        for v in value:
            yield from nested(v, key)
    elif isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            decoded = json.loads(value)
        except ValueError:
            return
        yield from nested(decoded, key)


def act_args(ref):
    return dict(
        frame="world",
        control_point="eef_link",
        max_steps=2,
        hold_gripper_closed=False,
        check_only=True,
        waypoints=[dict(mode="reference", ref_id=ref, offset_m=[0, 0, 0])],
    )


@pytest.mark.parametrize("motion_policies", [False, True])
def test_actual_stdio_mcp_locate_reference_act_and_stale_refusal(tmp_path, motion_policies):
    env, backend, handlers = environment(tmp_path, motion_policies=motion_policies)
    socket = RuntimeEnvironmentSocket(env, tmp_path / "endpoint.json")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "alphaapollo.reasoning.agents.external.bridge.mcp_server",
            "--environment-socket",
            str(tmp_path / "endpoint.json"),
            "--tools",
            "locate,act",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={
            **os.environ,
            "PYTHONPATH": str(__import__("pathlib").Path(__file__).resolve().parents[5]),
        },
    )

    def send(request):
        process.stdin.write(json.dumps(request).encode() + b"\n")
        process.stdin.flush()

    def response():
        assert select.select([process.stdout], [], [], 10)[0], "actual MCP response timed out"
        line = process.stdout.readline()
        assert line, "MCP process exited before result"
        return json.loads(line)

    def call(i, name, args):
        send(
            {
                "jsonrpc": "2.0",
                "id": i,
                "method": "tools/call",
                "params": {"name": name, "arguments": args},
            }
        )
        return response()

    try:
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "actual-locate-consumer", "version": "1"},
                },
            }
        )
        assert response()["id"] == 1
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listed = response()
        assert {t["name"] for t in listed["result"]["tools"]} == {"locate", "act"}
        result = call(3, "locate", dict(method="point", camera="fixed_camera", pixel=[50, 40]))
        matches = [d for d in nested(result, "reference") if d.get("status") == "measured"]
        assert matches, result
        measured = matches[0]
        assert "expires_at_monotonic" not in measured["reference"]
        ref = measured["reference"]["ref_id"]
        consumed = call(4, "act", act_args(ref))
        assert any(
            d["stop_reason"] == "check_only" and d["preconditions_valid"]
            for d in nested(consumed, "stop_reason")
        )
        backend.changed = True
        stale = call(5, "act", act_args(ref))
        assert any(d["code"] == "reference_rejected" for d in nested(stale, "code"))
        assert backend.calls == []
        assert len(socket.transitions) == 3 and socket.errors == ()
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        for stream in [process.stdout, process.stderr]:
            stream.close()
        socket.close()
        env.close()


def test_environment_authority_refuses_ungranted_locate(tmp_path):
    env, backend, _ = environment(tmp_path, grants=("act",))
    try:
        t = env.step(action("locate", dict(method="point", camera="fixed_camera", pixel=[50, 40])))
        assert backend.calls == []
        assert any(
            d.get("status") == "rejected" and d.get("tool_id") == "locate"
            for d in nested(json.loads(t.observation), "status")
        )
        assert "unknown robotics tool" in t.observation
    finally:
        env.close()


def test_default_agent_catalog_and_operator_policy_no_silent_grant():
    kwargs = dict(
        adapter=None,
        load_artifact=lambda ref: b"",
        system_prompt="component",
        prediction_horizon=1,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=2,
        runtime_max_turns=4,
        quarantine=None,
    )
    with pytest.raises(ValueError, match="policy"):
        AgentEpisodeSession(**kwargs, tool_ids=("locate",))
    with pytest.raises(ValueError, match="policy"):
        AgentEpisodeSession(**kwargs, tool_ids=("act",), locate_policy=policy())
    session = AgentEpisodeSession(**kwargs, tool_ids=("act", "locate"), locate_policy=policy())
    specs = {s.tool_id: s for s in session.tool_specs()}
    assert set(specs) == {"act", "locate"}
    assert tuple(specs["locate"].parameters["properties"]["method"]["enum"]) == ("point",)


def test_environment_tool_budget_stops_before_extra_consumer_motion(tmp_path):
    env, backend, _ = environment(tmp_path, max_turns=1)
    try:
        first = env.step(
            action("locate", dict(method="point", camera="fixed_camera", pixel=[50, 40]))
        )
        assert not first.done
        refused = env.step(action("act", act_args("unused")))
        assert refused.done and refused.metadata["termination_reason"] == "max_turns_exhausted"
        assert backend.calls == []
    finally:
        env.close()
