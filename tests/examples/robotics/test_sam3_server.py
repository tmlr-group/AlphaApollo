"""SAM3 example entry points and their MCP perception response contract."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from alphaapollo.common.execution.robotics.schemas import (
    ArtifactRef,
    PublicRobotObservation,
    PublicRobotRGBView,
    RobotCameraRole,
)
from alphaapollo.common.execution.tools.robotics.mcp import MCPPerceptionProvider
from alphaapollo.common.execution.tools.robotics.perception import PerceptionRequest
from alphaapollo.common.execution.tools.robotics.serving import sam3
from examples.robotics.services import sam3_hf_server, sam3_server


class _FakeFastMCP:
    def __init__(self, _name, *, host, port) -> None:
        self.host = host
        self.port = port
        self.tools = {}

    def tool(self):
        def register(function):
            self.tools[function.__name__] = function
            return function

        return register


class _FixturePayloadClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def call_tool(self, _name, _arguments, *, timeout_s=None):
        del timeout_s
        return self.payload


def _install_fake_mcp(monkeypatch) -> None:
    fastmcp_module = ModuleType("mcp.server.fastmcp")
    fastmcp_module.FastMCP = _FakeFastMCP
    server_module = ModuleType("mcp.server")
    server_module.fastmcp = fastmcp_module
    mcp_module = ModuleType("mcp")
    mcp_module.server = server_module
    monkeypatch.setitem(sys.modules, "mcp", mcp_module)
    monkeypatch.setitem(sys.modules, "mcp.server", server_module)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fastmcp_module)


def test_fixture_payload_is_accepted_for_a_raw_libero_frame(monkeypatch) -> None:
    """The always-empty fixture stays usable with the frame handshake enabled."""

    _install_fake_mcp(monkeypatch)
    server = sam3_server.build_server()
    payload = server.tools["segment"](
        query="cup",
        observation={"ignored": "the fixture never reads pixels"},
    )
    provider = MCPPerceptionProvider(
        client=_FixturePayloadClient(payload),
        provider="demo-perception",
    )
    observation = PublicRobotObservation(
        rgb_views=(
            PublicRobotRGBView(
                name="fixed_camera",
                role=RobotCameraRole.FIXED,
                artifact_ref=ArtifactRef(
                    id="e" * 64,
                    type="image/png",
                    created_by="test",
                ),
                orientation="raw",
            ),
        )
    )

    result = provider.inspect(
        PerceptionRequest(
            operation="segment",
            observation=observation,
            query="cup",
        )
    )

    assert result.items == ()
    assert result.metadata["pixel_frame"] == "planner_visible"


def test_public_functions_delegate_to_the_packaged_service() -> None:
    assert sam3_hf_server.build_server is sam3.build_server
    assert sam3_hf_server.main is sam3.main


def test_original_script_help_outside_repository(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(root / "examples/robotics/services/sam3_hf_server.py"), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--model-path" in result.stdout
    assert "--artifact-root" in result.stdout
