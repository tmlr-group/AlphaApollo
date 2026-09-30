"""MCP policy semantics through the dedicated Robotics composition and native episodes."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.execution.tools.robotics import mcp
from alphaapollo.common.generation.vla.adapters.libero_openpi import LIBERO_OPENPI_ACTION_LAYOUT
from alphaapollo.workflows._robotics import providers, resources
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from alphaapollo.workflows.config import ConfigError
from tests.workflows.test_robotics_resources import _agent_raw_config


def _options(tmp_path):
    return {
        "providers": {
            "vla": {
                "type": "mcp",
                "options": {
                    "endpoint": "http://fixture.invalid/mcp",
                    "provider": "scripted-mcp-fixture",
                    "action_layout": LIBERO_OPENPI_ACTION_LAYOUT.to_dict(),
                },
            }
        }
    }


def _config(tmp_path, options):
    raw = _agent_raw_config(tmp_path, ["vla_act"])
    raw["deployment"] = None
    raw["policy"] = options["providers"]["vla"]
    return parse_robotics_run_config(raw)


def _unexpected(*args, **kwargs):
    pytest.fail("configuration must fail before resource acquisition")


def _act(owned):
    return owned.step(
        {
            "tool_calls": [
                {
                    "id": "mcp-action",
                    "type": "function",
                    "function": {
                        "name": "vla_act",
                        "arguments": json.dumps({"instruction": "move slightly", "max_actions": 1}),
                    },
                }
            ]
        }
    )


@pytest.mark.parametrize(
    "change,message",
    [
        ({"dimensions": 8}, "dimensions"),
        ({"dimensions": True}, "dimensions"),
        ({"components": []}, "components"),
        ({"components": [{"name": "position"}]}, "required"),
        ({"robot_ids": []}, "robot_ids"),
        ({"unexpected": True}, "unexpected"),
    ],
)
def test_invalid_action_declaration_fails_before_transport(tmp_path, monkeypatch, change, message):
    options = _options(tmp_path)
    provider = options["providers"]["vla"]
    provider["options"]["action_layout"].update(change)
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", _unexpected)
    with pytest.raises(ConfigError, match=message):
        resources.compose_robotics_evaluation_resources(_config(tmp_path, options))
    with pytest.raises(ConfigError, match=message):
        providers._mcp_vla_provider(provider)


def _controlled_mcp_action(tmp_path, options):
    """Use the controller-owned episode required by the harness task stream."""
    from alphaapollo.common.execution.tools.robotics import VLARequest
    from alphaapollo.common.execution.workspace import ArtifactStore
    from alphaapollo.reasoning.robotics import EpisodeValidity, run_robot_episode
    from alphaapollo.reasoning.robotics.methods.agentic import (
        AgenticRunOutcome,
        WorkflowEpisodeSession,
    )
    from tests.workflows.test_robotics_workflow_libero import (
        _episode_spec,
        _ObservedLiberoBackend,
    )

    provider = providers._mcp_vla_provider(options["providers"]["vla"])
    store = ArtifactStore(tmp_path / "artifacts")
    backend = _ObservedLiberoBackend(artifact_store=store, camera_height=256, camera_width=256)
    transitions = []

    class Adapter:
        action_layout = provider.action_layout

        def infer(self, *, observation, prompt):
            return provider.predict(VLARequest(prompt, observation, max_actions=1))

    session = WorkflowEpisodeSession(
        adapter=Adapter(),
        load_artifact=store.get,
        system_prompt="Run one MCP action.",
        prediction_horizon=1,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=None,
        tool_ids=("vla_act",),
    )

    class Method:
        def run_episode(self, interaction):
            with session.episode(interaction) as episode:
                task = episode.task
                owned = episode.environment_factory(task)
                try:
                    owned.init(
                        EnvironmentContext(
                            session_id="mcp-action-contract",
                            actor="solver",
                            task_id=task.task_id,
                            user_prompt=task.prompt,
                            task_payload=task.task_payload,
                        )
                    )
                    transitions.append(_act(owned))
                    return AgenticRunOutcome("completed", evidence=episode.completed_evidence())
                finally:
                    owned.close()

    try:
        result = run_robot_episode(_episode_spec(4), Method(), backend)
        assert result.validity is EpisodeValidity.VALID, result.error
        assert backend.reset_calls == 1
        return transitions[0], result.policy_steps
    finally:
        backend.close()
        provider.close()
        assert backend.close_calls == 1


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE") != "1",
    reason="requires explicitly enabled native LIBERO and MCP SDK",
)
@pytest.mark.parametrize("compatible", [True, False])
def test_real_libero_with_local_mcp_action_service(tmp_path, compatible):
    # Bind only loopback. The short-lived child owns its transport independently
    # of the synchronous client and is retired even when simulator reset fails.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    calls_path = tmp_path / "service-calls.txt"
    server_source = """
import sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP
server = FastMCP("scripted-action-fixture", host="127.0.0.1", port=int(sys.argv[1]))
@server.tool()
def vla_act(instruction: str, observation: dict, max_actions: int) -> dict:
    with Path(sys.argv[2]).open("a") as calls:
        calls.write("called\\n")
    return {"actions": [{"kind": "continuous", "arguments": {"values": [0.05, 0, 0, 0, 0, 0, -1]}}]}
server.run(transport="streamable-http")
"""
    with (tmp_path / "mcp-server.log").open("w+") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", server_source, str(port), str(calls_path)],
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    if process.poll() is not None or time.monotonic() >= deadline:
                        log.seek(0)
                        pytest.fail(f"fixture MCP service failed to start: {log.read()}")
                    time.sleep(0.05)
            options = _options(tmp_path)
            provider = options["providers"]["vla"]["options"]
            provider["endpoint"] = f"http://127.0.0.1:{port}/mcp"
            if not compatible:
                provider["action_layout"]["components"][0]["frame"] = "robot_base"
            transition, policy_steps = _controlled_mcp_action(tmp_path, options)
            payload = json.loads(transition.observation)
            assert payload["tool"]["ok"] is compatible, payload
            assert policy_steps == int(compatible)
            if not compatible:
                assert "robot_action_capability_mismatch" in payload["tool"]["error"]
            calls = calls_path.read_text().splitlines() if calls_path.exists() else []
            assert len(calls) == int(compatible)
            print(
                json.dumps(
                    {
                        "native_libero": True,
                        "real_mcp": True,
                        "scripted_policy": True,
                        "compatible": compatible,
                        "service_calls": len(calls),
                        "episode_steps_used": transition.metadata["episode_steps_used"],
                    }
                )
            )
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
