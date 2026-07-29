from __future__ import annotations

import pytest

from alphaapollo.common.execution import ToolRequest
from alphaapollo.common.execution.sandbox.protocols import SandboxBackend
from alphaapollo.common.execution.tools import BashTool
from alphaapollo.schema.models import ToolCallRecord


class RecordingBackend:
    def __init__(self) -> None:
        self.commands: list[str] = []

    def exec(self, command: str) -> ToolCallRecord:
        self.commands.append(command)
        return ToolCallRecord(tool_id="backend", stdout="ok")

    def release(self) -> None:
        return None

    def copy_out(self, container_path: str, host_dest: str) -> None:
        return None


def test_bash_adapter_passes_model_command_only_to_isolated_backend() -> None:
    backend = RecordingBackend()
    request = ToolRequest(
        call_id="call-bash",
        tool_id="bash",
        arguments={"command": "python -c 'print(23 * 17)'"},
    )

    result = BashTool().execute(backend, request)

    assert isinstance(backend, SandboxBackend)
    assert backend.commands == ["python -c 'print(23 * 17)'"]
    assert result.stdout == "ok"


def test_bash_adapter_rejects_a_different_tool_id() -> None:
    with pytest.raises(ValueError, match="cannot execute"):
        BashTool().execute(
            RecordingBackend(),
            ToolRequest(call_id="call-read", tool_id="read", arguments={"path": "README.md"}),
        )


def test_bash_adapter_rejects_blank_command() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        BashTool().execute(
            RecordingBackend(),
            ToolRequest(call_id="call-empty", tool_id="bash", arguments={"command": "  "}),
        )
