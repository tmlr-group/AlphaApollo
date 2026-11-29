"""Direct Math tools share exactly one explicit task workspace with the solver."""

import os

import pytest

from alphaapollo.reasoning.agents.external.bridge import workspace_tools
from alphaapollo.reasoning.agents.external.bridge.local_tools import build_tool_bridge
from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
    alphaapollo_bridge,
    resolve_bridge_tool_specs,
)
from alphaapollo.tool_execution.sandbox.base import PODMAN_DEFAULT
from alphaapollo.tool_execution.tools.base import ExecutionContext
from alphaapollo.workflows.config import ConfigError, ResourceConfig
from alphaapollo.workflows.setup.runtime import (
    _external_session_options,
    _validate_runtime_resource,
)

IMAGE = "sha256:" + "a" * 64


@pytest.fixture
def workspace(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("valid workspace grants require a non-root caller")
    return tmp_path.resolve()


def test_explicit_image_reaches_actual_scoped_backend_and_core_cleanup(workspace, monkeypatch):
    calls = []

    def runner(argv, *, timeout_seconds=None):
        calls.append((list(argv), timeout_seconds))
        return workspace_tools.PodmanResult(stdout=IMAGE, stderr="", exit_code=0)

    monkeypatch.setattr(workspace_tools, "default_runner", runner)
    owner = workspace_tools.WorkspaceToolSandbox(workspace, IMAGE)
    backend = owner.acquire("podman", profile=PODMAN_DEFAULT, network=False, tool_id="bash")
    backend.release()
    startup = next(args for args, _ in calls if args[:2] == ["podman", "run"])
    assert startup[startup.index("--volume") + 1] == f"{workspace}:/workspace:rw,nodev,nosuid,bind"
    assert startup.count("--volume") == 1
    assert "--pull=never" in startup and "--userns=keep-id" in startup
    assert "--read-only" in startup
    assert startup[startup.index("--cap-drop") + 1] == "all"
    assert startup[startup.index("--network") + 1] == "none"
    assert any(args[:2] == ["podman", "rm"] for args, _ in calls)
    assert PODMAN_DEFAULT.image == "python:3.11-slim"
    assert PODMAN_DEFAULT.allow_host_mounts is False


@pytest.mark.parametrize("image", [IMAGE, "localhost/compiler@sha256:" + "b" * 64])
@pytest.mark.parametrize("timed_out", [False, True])
def test_tool_record_identifies_the_actual_workspace_image(
    workspace, monkeypatch, image, timed_out
):
    calls = []

    def runner(argv, *, timeout_seconds=None):
        calls.append(list(argv))
        if list(argv[:2]) == ["podman", "exec"]:
            return workspace_tools.PodmanResult(
                stdout="", stderr="", exit_code=124 if timed_out else 0, timed_out=timed_out
            )
        return workspace_tools.PodmanResult(stdout=image, stderr="", exit_code=0)

    monkeypatch.setattr(workspace_tools, "default_runner", runner)
    bridge = build_tool_bridge(
        ("bash",),
        specs=resolve_bridge_tool_specs(("bash",)),
        max_tool_calls=1,
        workspace=workspace,
        workspace_tool_image=image,
    )
    try:
        result = bridge.dispatch(
            {
                "id": "workspace-command",
                "type": "function",
                "function": {"name": "bash", "arguments": {"command": "printf probe"}},
            },
            ExecutionContext(session_id="workspace-image-record"),
        )
        assert result.record is not None
        assert result.record.exit_code == (124 if timed_out else 0)
        startup = next(args for args in calls if args[:2] == ["podman", "run"])
        assert startup[-4] == image
        assert result.record.sandbox["image"] == image
    finally:
        bridge.close()
    assert any(args[:2] == ["podman", "rm"] for args in calls)
    assert PODMAN_DEFAULT.image == "python:3.11-slim"


def test_replaced_workspace_is_refused_before_start(workspace):
    owner = workspace_tools.WorkspaceToolSandbox(workspace, IMAGE)
    saved = workspace.with_name(workspace.name + "-saved")
    workspace.rename(saved)
    workspace.mkdir(mode=0o700)
    with pytest.raises(ValueError, match="identity changed"):
        owner.acquire("podman", profile=PODMAN_DEFAULT, network=False, tool_id="read")


@pytest.mark.parametrize("name", ["bad,path", "bad:path", "bad\npath"])
def test_mount_delimiters_are_rejected(tmp_path, name):
    path = tmp_path / name
    path.mkdir()
    with pytest.raises(ValueError, match="delimiter"):
        workspace_tools.WorkspaceToolSandbox(path, IMAGE)


def test_symlink_and_other_writable_workspace_are_rejected(workspace, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(workspace, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical"):
        workspace_tools.WorkspaceToolSandbox(alias, IMAGE)
    workspace.chmod(0o777)
    try:
        with pytest.raises(ValueError, match="owner-controlled"):
            workspace_tools.WorkspaceToolSandbox(workspace, IMAGE)
    finally:
        workspace.chmod(0o700)


@pytest.mark.parametrize(
    "overrides",
    [
        {"network": True},
        {"gpus": ("all",)},
        {"allow_host_mounts": True},
    ],
)
def test_extra_capabilities_are_refused(workspace, overrides):
    owner = workspace_tools.WorkspaceToolSandbox(workspace, IMAGE)
    with pytest.raises(ValueError, match="offline CPU-only"):
        owner.acquire(
            "podman",
            profile=PODMAN_DEFAULT.with_overrides(**overrides),
            network=False,
            tool_id="bash",
        )


def test_root_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_tools.os, "geteuid", lambda: 0)
    with pytest.raises(ValueError, match="rootless"):
        workspace_tools.WorkspaceToolSandbox(tmp_path, IMAGE)


def test_image_binding_is_serialized_and_runtime_owned_routes_refuse_it():
    bridge = alphaapollo_bridge(tool_ids=("read",), workspace_tool_image=IMAGE)
    assert bridge["args"][-2:] == ["--workspace-tool-image", IMAGE]
    with pytest.raises(ValueError, match="direct MCP"):
        alphaapollo_bridge(
            tool_ids=("read",), workspace_tool_image=IMAGE, tool_socket="socket.json"
        )
    resource = ResourceConfig(
        "external",
        {"agent": "pi", "model": "test", "tools": ["read"], "workspace_tool_image": IMAGE},
    )
    _validate_runtime_resource("solver", resource)
    options = _external_session_options(
        resource, ("read",), where="solver", environment_backed=False
    )
    assert options["mcp_servers"]["alphaapollo"]["args"][-2:] == ["--workspace-tool-image", IMAGE]
    with pytest.raises(ConfigError, match="direct workspace"):
        _external_session_options(resource, ("read",), where="solver", environment_backed=True)


@pytest.mark.parametrize("image", ["latest", "python:3.11-slim", "", 1])
def test_mutable_images_are_rejected_before_runtime_construction(image):
    resource = ResourceConfig(
        "external",
        {"agent": "pi", "model": "test", "tools": ["read"], "workspace_tool_image": image},
    )
    with pytest.raises(ConfigError, match="SHA-256"):
        _validate_runtime_resource("solver", resource)


def test_local_gateway_uses_the_declared_workspace_grant_without_acquisition(workspace):
    bridge = build_tool_bridge(
        ("read",),
        specs=resolve_bridge_tool_specs(("read",)),
        max_tool_calls=2,
        workspace=workspace,
        workspace_tool_image=IMAGE,
    )
    try:
        gateway = bridge._bridges_by_tool_id["read"].text_bridge._gateway
        assert gateway.runtime.sandbox_manager.workspace == workspace
        assert gateway.runtime.sandbox_manager.image == IMAGE
    finally:
        bridge.close()


def _ale_pi_solver(monkeypatch, image):
    from pathlib import Path

    from alphaapollo.workflows.config import load_run_config

    if image is None:
        monkeypatch.delenv("ALE_WORKSPACE_TOOL_IMAGE", raising=False)
    else:
        monkeypatch.setenv("ALE_WORKSPACE_TOOL_IMAGE", image)
    recipe = Path(__file__).resolve().parents[4] / "examples/math/ale_bench/config_apollo_pi.yaml"
    resource = load_run_config(recipe).runtimes["solver"]
    return resource, tuple(resource.options["tools"])


def test_ale_pi_file_submission_requires_a_workspace_tool_image(monkeypatch):
    """With no built-in tools, only the workspace image can produce solution.cpp."""

    resource, tools = _ale_pi_solver(monkeypatch, None)
    with pytest.raises(ConfigError, match="requires solver.options.workspace_tool_image") as error:
        _external_session_options(resource, tools, where="solver", environment_backed=False)
    assert "ALE_WORKSPACE_TOOL_IMAGE" in str(error.value)
    assert "re-run prepare_math" in str(error.value)

    resource, tools = _ale_pi_solver(monkeypatch, IMAGE)
    options = _external_session_options(resource, tools, where="solver", environment_backed=False)
    assert options["mcp_servers"]["alphaapollo"]["args"][-2:] == [
        "--workspace-tool-image",
        IMAGE,
    ]
