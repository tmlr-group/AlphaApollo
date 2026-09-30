"""MCP action declarations through ordinary Workflow resource composition.

The default tests use constructed backends and MCP clients. Set
ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1 in the robotics environment to additionally
exercise a controller-owned native LIBERO episode and a real local MCP session. Its policy
returns scripted actions; it does not test model inference or task success.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.execution.robotics import RobotActionCapabilities
from alphaapollo.common.execution.tools.robotics import mcp
from alphaapollo.common.generation.vla.adapters.libero_openpi import LIBERO_OPENPI_ACTION_LAYOUT
from alphaapollo.workflows import resources
from alphaapollo.workflows._robotics import backends, environment, providers
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.workflows.test_robotics import _robot_task, _robotics_options, _run_mapping


def _options(tmp_path):
    options = _robotics_options()
    options["backend"] = {"type": "libero", "options": {}}
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["providers"] = {
        "vla": {
            "type": "mcp",
            "options": {
                "endpoint": "http://fixture.invalid/mcp",
                "provider": "scripted-mcp-fixture",
                "action_layout": LIBERO_OPENPI_ACTION_LAYOUT.to_dict(),
            },
        }
    }
    return options


def _config(tmp_path, options, *, tools=("vla_act",)):
    raw = _run_mapping(tmp_path)
    raw["workflow"]["roles"][0]["tools"] = list(tools)
    raw["environment"] = {"type": "robotics", "options": options}
    return parse_run_config(raw, base_dir=tmp_path)


@contextmanager
def _composed_environment(tmp_path, options, task):
    composition = resources.compose_resources(_config(tmp_path, options, tools=task.tools))
    try:
        owned = composition.environment_factory(task)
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
            yield owned
        finally:
            owned.close()
    finally:
        composition.close()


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


def _unexpected(*args, **kwargs):
    raise AssertionError("invalid composition acquired a resource")


def test_missing_action_declaration_fails_before_acquisition(tmp_path, monkeypatch):
    options = _options(tmp_path)
    del options["providers"]["vla"]["options"]["action_layout"]
    monkeypatch.setattr(backends, "_libero_robot_backend", _unexpected)
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", _unexpected)
    with pytest.raises(ConfigError, match=r"requires .*vla.options.action_layout"):
        resources.compose_resources(_config(tmp_path, options))
    with pytest.raises(ConfigError, match=r"requires .*vla.options.action_layout"):
        environment._robotics_environment(_robot_task(tools=("vla_act",)), options)
    # A configured but unused provider needs no action declaration or transport.
    resources.validate_composition_config(_config(tmp_path, options, tools=("finish",)))


@pytest.mark.parametrize("tools", [("finish",), ("vla_act",)])
def test_ordinary_robocasa_requires_evaluation_before_any_acquisition(tmp_path, monkeypatch, tools):
    from alphaapollo.workflows._resources import runtime as runtime_resources

    options = _options(tmp_path)
    options["backend"]["type"] = "robocasa"
    del options["providers"]["vla"]["options"]["action_layout"]
    monkeypatch.setattr(backends, "_robocasa_robot_backend", _unexpected)
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", _unexpected)
    monkeypatch.setattr(runtime_resources, "_build_runtime", _unexpected)
    message = "RoboCasa backend requires execution.mode='robotics_evaluation'"
    with pytest.raises(ConfigError, match=message):
        resources.compose_resources(_config(tmp_path, options, tools=tools))
    task = _robot_task(tools=tools)
    with pytest.raises(ConfigError, match=message):
        environment._robotics_environment(task, options)
    assert not (tmp_path / "artifacts").exists()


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
        resources.compose_resources(_config(tmp_path, options))
    with pytest.raises(ConfigError, match=message):
        providers._mcp_vla_provider(provider)


@pytest.mark.parametrize("compatible", [True, False])
def test_mcp_semantics_checked_before_prediction_in_ordinary_workflow(
    tmp_path, monkeypatch, compatible
):
    options = _options(tmp_path)
    if not compatible:
        # The same vector width still cannot substitute a different frame.
        options["providers"]["vla"]["options"]["action_layout"]["components"][0]["frame"] = (
            "robot_base"
        )
    options["providers"]["perception"] = {
        "type": "fake",
        "options": {"capabilities": {"point_prompts": False, "cameras": ["fixed_camera"]}},
    }
    backend = backends._fake_robot_backend(_robotics_options()["backend"])

    def capabilities():
        assert backend.task is not None, "native capabilities must be read after reset"
        return RobotActionCapabilities(native_layout=LIBERO_OPENPI_ACTION_LAYOUT)

    backend.action_capabilities = capabilities
    monkeypatch.setattr(backends, "_libero_robot_backend", lambda *args, **kwargs: backend)
    clients = []

    class Client:
        def __init__(self, endpoint, *, default_timeout_s):
            self.calls = 0
            self.closed = False
            clients.append(self)

        def call_tool(self, name, arguments, *, timeout_s=None):
            self.calls += 1
            assert name == "vla_act"
            assert arguments["max_actions"] == 1
            return {"actions": [{"kind": "continuous", "arguments": {"values": [0] * 7}}]}

        def close(self):
            self.closed = True

    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", Client)
    task = _robot_task(tools=("vla_act", "segment"))
    with _composed_environment(tmp_path, options, task) as owned:
        # The owned wrapper must expose the same capability-shaped catalog
        # consumed by external runtimes, not substitute the static defaults.
        segment = next(spec for spec in owned.tool_specs() if spec.tool_id == "segment")
        assert tuple(segment.parameters["properties"]["camera"]["enum"]) == ("fixed_camera",)
        assert "point" not in segment.parameters["properties"]
        transition = _act(owned)
        payload = json.loads(transition.observation)
        assert payload["tool"]["ok"] is compatible
        assert len(backend.actions) == int(compatible)
        assert clients[0].calls == int(compatible)
        if not compatible:
            assert "robot_action_capability_mismatch" in payload["tool"]["error"]
            assert transition.metadata["episode_steps_used"] == 0
    assert clients[0].closed


def test_harness_task_stream_rejects_task_owned_reset_before_acquisition(tmp_path, monkeypatch):
    from tests.workflows.test_robotics_workflow_libero import _episode_spec

    task = _robot_task(tools=("vla_act",))
    spec = _episode_spec(4)
    task.task_payload = {
        "benchmark": spec.task.benchmark,
        "environment_version": spec.task.environment_version,
        "backend_metadata": dict(spec.task.backend_metadata),
    }
    monkeypatch.setattr(backends, "_libero_robot_backend", _unexpected)
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", _unexpected)
    with pytest.raises(ConfigError, match="schedule contiguous resets"):
        with _composed_environment(tmp_path, _options(tmp_path), task):
            pytest.fail("a task-owned Environment must not reset a harness task stream")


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
