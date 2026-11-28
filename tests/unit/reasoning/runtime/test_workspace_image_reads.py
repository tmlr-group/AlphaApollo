"""Image transport respects the task grant and leaves text execution in Core."""

from __future__ import annotations

import base64
import json
import os

import pytest
from alphacore.execution.tools.mcp_content import mcp_content_blocks

from alphaapollo.reasoning.agents.external.bridge.workspace_images import WorkspaceImageReadBridge
from alphaapollo.reasoning.agents.external.bridge.workspace_tools import WorkspaceToolSandbox
from alphaapollo.tool_execution import ExecutionContext, ExecutionRuntime, ToolGateway
from alphaapollo.tool_execution.environments.default.bridge import (
    GatewayToolBridge,
    ToolBridgeResult,
)

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aV2kAAAAASUVORK5CYII="
)


class TextBridge(GatewayToolBridge):
    def __init__(self):
        super().__init__(ToolGateway(ExecutionRuntime()))
        self.calls = []

    def dispatch(self, action, context):
        self.calls.append((action, context))
        return ToolBridgeResult(model_output="delegated")


def image_bridge(workspace, text):
    return WorkspaceImageReadBridge(WorkspaceToolSandbox(workspace, "sha256:" + "a" * 64), text)


def read(bridge, path, **arguments):
    return bridge.dispatch(
        {
            "id": "read-image",
            "function": {"name": "read", "arguments": {"path": path, **arguments}},
        },
        ExecutionContext(session_id="test"),
    )


@pytest.mark.parametrize("path", ["image.png", "/workspace/image.png"])
def test_image_is_a_real_mcp_image_block_with_an_attributable_record(tmp_path, path):
    (tmp_path / "image.png").write_bytes(PNG)
    text = TextBridge()
    bridge = image_bridge(tmp_path, text)
    result = read(bridge, path)
    assert result.attempted and result.response.exit_code == 0
    blocks = mcp_content_blocks(result.content_blocks())
    assert json.loads(blocks[0]["text"])["ok"] is True
    assert blocks[1]["mimeType"] == "image/png"
    assert base64.b64decode(blocks[1]["data"]) == PNG
    assert result.record.sandbox == {
        "kind": "granted-task-image",
        "session_id": "test",
        "branch_id": "main",
        "actor": "solver",
        "mode": "default",
    }
    assert result.record.cost.tool_calls == 1
    assert not text.calls
    bridge.close()
    assert text.closed


@pytest.mark.parametrize("path", ["../outside.png", "/etc/outside.png", "link/image.png"])
def test_image_read_cannot_escape_through_traversal_or_symlink(tmp_path, path):
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    try:
        (outside / "image.png").write_bytes(PNG)
        (tmp_path / "link").symlink_to(outside, target_is_directory=True)
        result = read(image_bridge(tmp_path, TextBridge()), path)
        if path == "link/image.png":
            assert result.response.exit_code == 2
        else:
            assert result.error is not None and result.error.stage == "policy"
            assert not result.attempted
        assert not hasattr(result, "content_blocks")
    finally:
        (outside / "image.png").unlink()
        outside.rmdir()


def test_non_images_and_text_pagination_do_not_emit_media(tmp_path):
    (tmp_path / "bad.png").write_text("text")
    (tmp_path / "image.png").write_bytes(PNG)
    bridge = image_bridge(tmp_path, TextBridge())
    for path, arguments in (("bad.png", {}), ("image.png", {"offset": 1})):
        result = read(bridge, path, **arguments)
        assert result.response.exit_code == 2
        assert not hasattr(result, "content_blocks")


def test_large_files_and_fifos_are_rejected_without_unbounded_reads(tmp_path):
    with (tmp_path / "large.png").open("wb") as stream:
        stream.truncate(6 * 1024 * 1024 + 1)
    os.mkfifo(tmp_path / "pipe.png")
    bridge = image_bridge(tmp_path, TextBridge())
    for path in ("large.png", "pipe.png"):
        assert read(bridge, path).response.exit_code == 2


def test_text_reads_delegate_after_an_image_without_acquiring_a_second_executor(tmp_path):
    (tmp_path / "image.png").write_bytes(PNG)
    text = TextBridge()
    bridge = image_bridge(tmp_path, text)
    assert read(bridge, "image.png").response.exit_code == 0
    assert read(bridge, "solution.cpp").model_output == "delegated"
    assert len(text.calls) == 1
