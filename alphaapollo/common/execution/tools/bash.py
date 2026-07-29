"""Adapter for the M2 isolated bash execution slice."""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.common.execution.protocols import ToolRequest
from alphaapollo.common.execution.sandbox.protocols import SandboxBackend
from alphaapollo.schema.models import ToolCallRecord


@dataclass(frozen=True, slots=True)
class BashTool:
    """Execute a validated bash request through an already-isolated backend."""

    tool_id: str = "bash"

    def execute(self, backend: SandboxBackend, request: ToolRequest) -> ToolCallRecord:
        """Run the model command without interpreting it on the host."""
        if request.tool_id != self.tool_id:
            raise ValueError(f"BashTool cannot execute {request.tool_id!r}")
        command = request.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("bash command must be a non-empty string")
        return backend.exec(command)


__all__ = ["BashTool"]
