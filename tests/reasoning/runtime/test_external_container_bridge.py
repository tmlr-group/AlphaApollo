# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Container projections for external-agent workspace and tool bridges."""

from __future__ import annotations

import json
import socket
import sys
import tempfile
from pathlib import Path

import pytest

from alphaapollo.common.environment.base import EnvironmentTransition
from alphaapollo.reasoning.runtime.external.agents.pi import EXTENSION_PATH
from alphaapollo.reasoning.runtime.external.bridge import (
    environment_socket as environment_socket_module,
)
from alphaapollo.reasoning.runtime.external.bridge.container import (
    CONTAINER_ENVIRONMENT_SOCKET,
    CONTAINER_HOST,
    CONTAINER_PI_EXTENSION,
    project_container_invocation,
    validate_container_environment_endpoint,
)
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
    RuntimeEnvironmentSocket,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_MODULE,
    alphaapollo_bridge,
)


def test_invocation_projects_workspace_and_alphaapollo_mcp_python(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    inside = workspace / "bridge" / "endpoint.json"
    outside = tmp_path / "operator-private.json"
    servers = {
        "alphaapollo": alphaapollo_bridge(
            tool_ids=("bash",),
            environment_socket=str(inside),
        ),
    }
    source = {
        "AGENT_TOKEN": "container-secret",
        "DO_NOT_FORWARD": "host-only",
        "ALPHAAPOLLO_MCP_SERVERS": json.dumps(servers),
    }
    invocation = project_container_invocation(
        [
            "codex",
            str(inside),
            str(outside),
            f"mcp_servers.alphaapollo.command={json.dumps(sys.executable)}",
            "mcp_servers.alphaapollo.args="
            + json.dumps(["-m", BRIDGE_MODULE, "--environment-socket", str(inside)]),
        ],
        source,
        workspace=workspace,
        pass_env=("AGENT_TOKEN",),
    )

    assert invocation.argv == (
        "codex",
        "/workspace/bridge/endpoint.json",
        str(outside),
        'mcp_servers.alphaapollo.command="python3"',
        'mcp_servers.alphaapollo.args=["-m",'
        f'"{BRIDGE_MODULE}","--environment-socket","/workspace/bridge/endpoint.json"]',
    )
    assert invocation.forwarded_env == (
        "AGENT_TOKEN",
        "ALPHAAPOLLO_MCP_SERVERS",
    )
    assert invocation.environment["AGENT_TOKEN"] == "container-secret"
    assert "DO_NOT_FORWARD" not in invocation.environment
    projected_servers = json.loads(invocation.environment["ALPHAAPOLLO_MCP_SERVERS"])
    assert projected_servers == {
        "alphaapollo": {
            "args": [
                "-m",
                BRIDGE_MODULE,
                "--tools",
                "bash",
                "--environment-socket",
                "/workspace/bridge/endpoint.json",
            ],
            "command": "python3",
        },
    }


def test_invocation_projects_only_the_bundled_pi_extension_to_its_image_contract(
    tmp_path: Path,
) -> None:
    unrelated = tmp_path.parent / "other-extension.ts"
    invocation = project_container_invocation(
        ["pi", "--no-extensions", "-e", str(EXTENSION_PATH), "-e", str(unrelated)],
        {},
        workspace=tmp_path,
        pass_env=(),
    )

    assert invocation.argv == (
        "pi",
        "--no-extensions",
        "-e",
        CONTAINER_PI_EXTENSION,
        "-e",
        str(unrelated),
    )


def test_invocation_projects_explicit_loopback_http_urls(tmp_path: Path) -> None:
    codex_override = 'model_providers.vllm.base_url="http://127.0.0.1:8000/v1"'
    with pytest.raises(ValueError, match="options.host_loopback=true"):
        project_container_invocation(
            ["agent", "http://localhost:9123/mcp?transport=stream", codex_override],
            {},
            workspace=tmp_path,
            pass_env=(),
        )

    invocation = project_container_invocation(
        ["agent", "http://localhost:9123/mcp?transport=stream", codex_override],
        {
            "LOOPBACK_URL": "https://127.0.0.1:9443/api?q=1#result",
            "PUBLIC_URL": "https://example.com/api",
        },
        workspace=tmp_path,
        pass_env=("LOOPBACK_URL", "PUBLIC_URL"),
        host_loopback=True,
    )

    assert invocation.argv == (
        "agent",
        f"http://{CONTAINER_HOST}:9123/mcp?transport=stream",
        f'model_providers.vllm.base_url="http://{CONTAINER_HOST}:8000/v1"',
    )
    assert invocation.environment == {
        "LOOPBACK_URL": f"https://{CONTAINER_HOST}:9443/api?q=1#result",
        "PUBLIC_URL": "https://example.com/api",
    }


def test_non_canonical_loopback_endpoints_fail_before_spawn(tmp_path: Path) -> None:
    # The launcher maps only the host's IPv4 127.0.0.1. Another address in
    # 127.0.0.0/8, IPv6 ::1, and IPv4-mapped IPv6 loopback are unreachable
    # through that mapping; enabling host_loopback must not turn them into a
    # silent late failure. The mapped form is explicit because Python 3.10 and
    # newer interpreters disagree about its ``is_loopback`` classification.
    endpoints = (
        "http://127.0.0.2:8000/v1",
        "http://[::1]:8000/v1",
        "http://[0:0:0:0:0:0:0:1]:8000/v1",
        "http://[::ffff:127.0.0.1]:8000/v1",
    )
    for endpoint in endpoints:
        for enabled in (False, True):
            with pytest.raises(ValueError, match="bind the service on 127.0.0.1"):
                project_container_invocation(
                    ["agent", endpoint],
                    {},
                    workspace=tmp_path,
                    pass_env=(),
                    host_loopback=enabled,
                )


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX is unavailable")
def test_environment_endpoint_accepts_the_declared_workspace_uds() -> None:
    # macOS limits AF_UNIX paths to 104 bytes; pytest's default nested temp
    # directory can exceed that before the fixed socket basename is appended.
    with tempfile.TemporaryDirectory(prefix="aa-endpoint-", dir="/tmp") as directory:
        workspace = Path(directory).resolve()
        endpoint_path = workspace / ".alphaapollo-environment.json"
        original = json.dumps(
            {
                "host": "127.0.0.1",
                "port": 43123,
                "token": "per-run-secret",
                "container_unix_path": CONTAINER_ENVIRONMENT_SOCKET,
                "version": 1,
            },
            sort_keys=True,
        ).encode()
        endpoint_path.write_bytes(original)
        unix_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        unix_path = workspace / ".alphaapollo-environment.sock"
        unix_socket.bind(str(unix_path))
        unix_path.chmod(0o600)

        try:
            validate_container_environment_endpoint(workspace)
        finally:
            unix_socket.close()
            unix_path.unlink()

        assert endpoint_path.read_bytes() == original


def test_environment_endpoint_without_a_workspace_uds_fails_loudly(
    tmp_path: Path,
) -> None:
    endpoint_path = tmp_path / ".alphaapollo-environment.json"
    original = json.dumps(
        {"host": "127.0.0.1", "port": 43123, "token": "per-run-secret"},
        sort_keys=True,
    ).encode()
    endpoint_path.write_bytes(original)

    with pytest.raises(RuntimeError, match="no container-visible Unix socket"):
        validate_container_environment_endpoint(tmp_path)

    assert endpoint_path.read_bytes() == original


def test_no_endpoint_needs_no_container_network(tmp_path: Path) -> None:
    validate_container_environment_endpoint(tmp_path)


def test_declared_environment_socket_must_exist_before_spawn(tmp_path: Path) -> None:
    endpoint = {
        "host": "127.0.0.1",
        "port": 43123,
        "token": "per-run-secret",
        "container_unix_path": CONTAINER_ENVIRONMENT_SOCKET,
    }
    (tmp_path / ENVIRONMENT_SOCKET_NAME).write_text(json.dumps(endpoint), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Unix socket is unavailable"):
        validate_container_environment_endpoint(tmp_path)


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not Path("/proc/self/fd").is_dir(),
    reason="short procfs dirfd paths are a native-Linux transport",
)
def test_long_workspace_still_declares_the_container_socket(tmp_path: Path) -> None:
    class _Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            raise AssertionError("the socket lifecycle test must not dispatch")

    workspace = tmp_path / ("robotics-agentic-eval-" + "x" * 120)
    workspace.mkdir()
    endpoint = workspace / ENVIRONMENT_SOCKET_NAME
    socket_path = workspace / ".alphaapollo-environment.sock"
    assert len(str(socket_path).encode()) > 108

    owner = RuntimeEnvironmentSocket(_Environment(), endpoint)
    try:
        descriptor = json.loads(endpoint.read_text(encoding="utf-8"))
        assert descriptor["container_unix_path"] == CONTAINER_ENVIRONMENT_SOCKET
        assert socket_path.exists()
        validate_container_environment_endpoint(workspace)
    finally:
        owner.close()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX is unavailable")
def test_container_mode_client_round_trips_over_the_real_workspace_uds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions: list[object] = []

        def step(self, action: object) -> EnvironmentTransition:
            self.actions.append(action)
            return EnvironmentTransition(
                observation='<tool_response>\n{"ok": true, "content": "uds ok"}\n</tool_response>',
                reward=0.0,
                done=False,
                metadata={"tool_request": {"tool_id": "bash"}},
            )

    with tempfile.TemporaryDirectory(prefix="aa-uds-", dir="/tmp") as directory:
        workspace = Path(directory).resolve()
        endpoint = workspace / ENVIRONMENT_SOCKET_NAME
        environment = _Environment()
        container_socket = str(workspace / ".alphaapollo-environment.sock")
        monkeypatch.setattr(
            environment_socket_module,
            "CONTAINER_ENVIRONMENT_SOCKET",
            container_socket,
        )
        owner = RuntimeEnvironmentSocket(environment, endpoint)
        original = endpoint.read_bytes()
        try:
            declared = json.loads(original)
            assert declared["container_unix_path"] == container_socket
            monkeypatch.setenv("ALPHAAPOLLO_EXTERNAL_CONTAINER", "podman")
            action = {
                "id": "uds-call",
                "function": {
                    "name": "bash",
                    "arguments": {"command": "echo uds"},
                },
            }

            result = EnvironmentSocketToolBridge(endpoint).dispatch(action, None)

            assert result.observation_payload() == {"ok": True, "content": "uds ok"}
            assert environment.actions == [action]
            assert len(owner.transitions) == 1
            assert endpoint.read_bytes() == original
        finally:
            owner.close()
