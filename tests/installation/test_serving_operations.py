"""Public operations retain resource admission and cleanup without parser ownership."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics import containers
from alphaapollo.common.execution.tools.bio import mcp as bio_mcp
from alphaapollo.common.generation.vla.serving import robodojo_server
from alphaapollo.common.generation.vla.serving.openpi import openpi_policy_server


@pytest.mark.parametrize("port", [True, 0, 65536, 1.5])
def test_openpi_public_operation_rejects_invalid_port_before_loading(monkeypatch, port):
    monkeypatch.setattr(
        openpi_policy_server, "_verify_openpi_source", lambda: pytest.fail("must not load")
    )
    with pytest.raises(ValueError, match="port must"):
        openpi_policy_server.serve(checkpoint="local", checkpoint_identity="fixture", port=port)


def test_robodojo_public_operation_preserves_loopback_restriction(monkeypatch, tmp_path):
    monkeypatch.setattr(
        robodojo_server, "checkpoint_identity", lambda _: pytest.fail("must not load")
    )
    with pytest.raises(ValueError, match="127.0.0.1"):
        robodojo_server.serve(
            checkpoint="local", identity_output=tmp_path / "identity", host="0.0.0.0"
        )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"command": "build", "gpu": "0"}, "does not accept --gpu"),
        ({"command": "exec", "runtime": "nvidia"}, "requires an explicit --gpu"),
        ({"command": "build", "remainder": ("echo",)}, "only exec"),
    ],
)
def test_container_public_operation_rejects_invalid_combinations(monkeypatch, kwargs, message):
    monkeypatch.setattr(containers, "build", lambda _: pytest.fail("must not build"))
    monkeypatch.setattr(containers, "run", lambda _: pytest.fail("must not run"))
    request = containers.ContainerInvocation(env="libero", root="/tmp/unused", **kwargs)
    with pytest.raises(ValueError, match=message):
        containers.execute_invocation(request)


def test_container_public_operation_calls_existing_owner_and_preserves_exit(monkeypatch):
    observed = []
    monkeypatch.setattr(containers, "run", lambda value: observed.append(value) or 23)
    request = containers.ContainerInvocation(
        "exec", "libero", "/tmp/unused", remainder=("python", "-V")
    )
    assert containers.execute_invocation(request) == 23
    assert observed == [request]


def test_bio_public_operation_closes_owned_bridge_on_server_failure(monkeypatch):
    import mcp.server.stdio

    calls = []

    @asynccontextmanager
    async def stdio():
        yield "read", "write"

    async def run(*args):
        calls.append(args)
        raise RuntimeError("server failure")

    server = SimpleNamespace(run=run, create_initialization_options=lambda: "options")
    bridge = SimpleNamespace(close=lambda: calls.append("closed"))
    monkeypatch.setattr(mcp.server.stdio, "stdio_server", stdio)
    monkeypatch.setattr(bio_mcp, "load_bio_executor", lambda *args: "executor")
    monkeypatch.setattr(bio_mcp, "build_bio_mcp_server", lambda *args, **kwargs: (server, bridge))
    with pytest.raises(RuntimeError, match="server failure"):
        bio_mcp.serve_bio_mcp(factory="fixture:create", config="fixture.json")
    assert calls == [("read", "write", "options"), "closed"]


def test_bio_public_operation_rejects_unknown_grants_before_resource_acquisition(monkeypatch):
    monkeypatch.setattr(bio_mcp, "load_bio_executor", lambda *args: pytest.fail("must not load"))
    with pytest.raises(ValueError, match="unknown Apollo-Bio"):
        bio_mcp.serve_bio_mcp(
            factory="fixture:create", config="fixture.json", tool_ids=("unknown",)
        )
